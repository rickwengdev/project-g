"""Train residual filters from anchor-local evidence without touching validation labels."""

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression, Ridge

from .cache import chunks
from .dataset import LOCAL, labels
from .head import LEVEL, STEP, XY, decode, features, identity, layout, load_graph


def matches(rows, gt):
    if not len(gt):
        return np.zeros(len(rows)), np.zeros((len(rows), 5))
    tl = np.maximum(rows[:, None, :2], gt[None, :, :2])
    br = np.minimum((rows[:, :2] + rows[:, 2:4])[:, None], (gt[:, :2] + gt[:, 2:4])[None])
    inter = np.maximum(0, br - tl + 1).prod(-1)
    union = (rows[:, 2:4] + 1).prod(1)[:, None] + (gt[:, 2:4] + 1).prod(1)[None] - inter
    iou = inter / np.maximum(1e-6, union)
    return iou.max(1), gt[iou.argmax(1)]


def collect_train(key, *, extended=False):
    _, scales = layout(load_graph(key))
    gt = labels()
    rng = np.random.default_rng(821)
    parts = []
    for names, frame, offset, all_z, indices in chunks(key, "fit"):
        for i, name in enumerate(names):
            sl = slice(offset[i], offset[i + 1])
            r = all_z[sl]
            pos = indices[sl].astype(int)
            if not len(r):
                continue
            _, selected = decode(r, pos, frame[i], True)
            # Regress boxes on all reasonably confident hypotheses. Score examples
            # are NMS survivors, including hard false positives. Bound crowd leverage.
            ids = np.union1d(selected, np.flatnonzero(r[:, :2].ravel() > 0.18)).astype(int)
            if not len(ids):
                continue
            if len(ids) > 800:
                ids = np.sort(rng.choice(ids, 800, replace=False))
            cells = pos[ids // 2]
            stride = STEP[cells, None]
            center = XY[cells]
            level = LEVEL[cells]
            dist = r[:, 2:10].reshape(-1, 4)[ids] * stride
            ratio, x, y = frame[i]
            corners = np.column_stack((center - dist[:, :2], center + dist[:, 2:])) - (x, y, x, y)
            box = corners / ratio
            box[:, 2:] -= box[:, :2]
            iou, matched = matches(box, gt[name])
            # Target is the correction to the existing four distances, in pre-scale units.
            left_top = matched[:, :2] * ratio + (x, y)
            bottom_right = left_top + matched[:, 2:4] * ratio
            err = (np.column_stack((center - left_top, bottom_right - center)) - dist) / (
                stride * scales[level, None]
            )
            valid = (iou < 0.4) | (matched[:, 4] == 0)
            cls = np.isin(ids, selected)
            feat = features(r[ids // 2], level, scales)
            fields = [feat, err, level, ids % 2, iou, valid, cls]
            if extended:
                fields.extend([ratio / (stride[:, 0] * scales[level]), matched[:, 3]])
            parts.append(np.column_stack(fields).astype("f"))
    samples = np.vstack(parts)
    np.save(LOCAL / (key + ("_extended.npy" if extended else "_fit.npy")), samples)
    return samples


def mirror(a):
    z = a.copy()
    for start in (2, 6, 31):
        z[:, start : start + 4] = a[:, start + np.array([2, 1, 0, 3])]
    for j in (10, 20):
        z[:, j : j + 10] = a[:, j + np.array([2, 3, 0, 1, 4, 5, 8, 9, 6, 7])]
        z[:, j : j + 10 : 2] *= -1
    return z


def channels(variant, anchor):
    own = [anchor, *range(2 + 4 * anchor, 6 + 4 * anchor), *range(10 + 10 * anchor, 20 + 10 * anchor)]
    if variant == "own":
        return own
    if variant == "without_landmarks":
        return list(range(10))
    if variant == "without_neighbor_logit":
        return [anchor, *range(2, 30)]
    if variant == "without_neighbor_geometry":
        return [1 - anchor, *own]
    if variant == "diagonal":
        return [anchor]
    return list(range(30))


def learn(rows, variant):
    correction = np.zeros((31, 10), "d")
    for a in (0, 1):
        data = rows[(rows[:, 36] == a) & (rows[:, 38] > 0)]
        use = channels(variant, a)
        # Reflection averaging constrains the projection without a test-time flip.
        if variant != "without_symmetry":
            data = np.concatenate((data, mirror(data)))
        hit = data[:, 37] > 0.4
        d = data[hit].astype("d")
        base = 2 + 4 * a
        if len(d) < 50:
            continue
        x = d[:, use]
        extent = d[:, base : base + 4].mean(1).clip(0.6)
        w = (d[:, 37] ** 2) / extent**2
        w = w / w.mean()
        robust = np.ones(len(w))
        for _ in range(3 if variant != "without_robust" else 1):
            reg = Ridge(alpha=0.002 * len(w)).fit(x, d[:, 31:35], sample_weight=w * robust)
            residual = np.linalg.norm(d[:, 31:35] - reg.predict(x), axis=1) / extent
            robust = np.minimum(1.0, 0.16 / np.maximum(residual, 0.0001))
        correction[use, base : base + 4] = reg.coef_.T
        correction[-1, base : base + 4] = reg.intercept_
        # Fix each anchor's own logit gain to 1. All changes in ranking must
        # come from the other channels or cross-anchor calibration.
        d = data[data[:, 39] > 0].astype("d")
        if len(d) < 100 or len(np.unique(d[:, 37] >= 0.5)) < 2:
            continue
        y = d[:, 37] >= 0.5
        clf = LogisticRegression(C=0.02, max_iter=250, tol=1e-8).fit(d[:, use], y)
        coef = clf.coef_[0]
        slope = coef[use.index(a)]
        if slope <= 0.1:
            continue
        correction[use, a] = coef / slope
        correction[a, a] -= 1.0
        # Align the learned zero log-odds point to a common score, damping
        # extrapolation to background locations absent from the sparse sample.
        correction[-1, a] = clf.intercept_[0] / slope + logit(0.32)
    return correction.astype("f")


def fit_maps(key, samples, variant="full"):
    heads, _scales = layout(load_graph(key))
    result = []
    for group in dict.fromkeys(heads):
        keep = np.isin(samples[:, 35], [j for j, t in enumerate(heads) if t == group])
        result.append(learn(samples[keep], variant))
    return np.stack([result[list(dict.fromkeys(heads)).index(t)] for t in heads])


def maps(residual, s, b):
    a = residual.copy()
    a[:, :, :2] *= s
    a[:, :, 2:] *= b
    return a + identity()


if __name__ == "__main__":
    import sys

    for model in sys.argv[1:]:
        samples = collect_train(model)
        learned = fit_maps(model, samples)
        print(
            model,
            samples.shape,
            "score ranges",
            learned[:, :, :2].min(),
            learned[:, :, :2].max(),
            flush=True,
        )
        np.save(LOCAL / f"{model}_residual.npy", learned)
