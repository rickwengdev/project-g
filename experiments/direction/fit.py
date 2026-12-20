"""Direction-aware, width/height preserving position regression. No validation labels."""

import json
from time import perf_counter

import numpy as np
from scipy.special import expit
from sklearn.linear_model import Ridge

from experiments.frontier.wider_ap import flags
from experiments.single.cache import chunks
from experiments.single.center import masks, project, proxy_ap, scale
from experiments.single.dataset import labels
from experiments.single.head import (
    LEVEL,
    decode,
    features,
    identity,
    layout,
    load_graph,
)

from .base import KEY, OUT, ROOT, export, initial, source


def regress(data, protect=0, odd=True, sibling=True, robust=True, isotropic=False):
    """Distinguish signed displacement within the cell from symmetric size evidence."""
    block = np.zeros((31, 10))
    for a in (0, 1):
        b = 2 + 4 * a
        d = data[
            (data[:, 36] == a) & (data[:, 37] >= 0.4) & (data[:, 38] > 0) & (data[:, 41] >= 10)
        ].astype("d")
        eye = np.eye(31)
        # Own confidence, other confidence, even and odd coordinates of our box.
        cols = [eye[a]]
        if sibling:
            cols.append(eye[1 - a])
        even = 0.5 * (eye[b : b + 2] + eye[b + 2 : b + 4])
        signed = 0.5 * (eye[b + 2 : b + 4] - eye[b : b + 2])
        cols.extend(even)
        if odd:
            cols.extend(signed)
        proj = np.stack(cols, axis=1)
        x = d[:, :31] @ proj
        half = (d[:, :31] @ even.T).clip(0.35)
        movement = 0.5 * (d[:, 33:35] - d[:, 31:33])
        if isotropic:
            half[:] = half.mean(axis=1, keepdims=True)
        # Prefer correct localization on reliable matches. Penalize motion
        # at coarser strides and high confidence, where small offsets in
        # pre-scale coordinates correspond to many input pixels.
        guard = protect * (d[:, 35] ** 2 + expit(d[:, a]) ** 4)
        for axis in range(2):
            width = half[:, axis]
            base = d[:, 37] ** 2 / (width**2)
            base /= base.mean()
            reweight = np.ones(len(d))
            y = movement[:, axis]
            for _ in range(3 if robust else 1):
                w = base * reweight
                anchor = w + base * guard
                model = Ridge(alpha=0.001 * len(w)).fit(x, y * w / anchor, sample_weight=anchor)
                coef = proj @ model.coef_
                coef[-1] += model.intercept_
                residual = np.abs(d[:, :31] @ coef - y) / width
                reweight = np.minimum(1.0, 0.10 / np.maximum(residual, 1e-8))
            block[:, b + axis] = -coef
            block[:, b + axis + 2] = coef
    return np.stack([block.astype("f")] * 3)


def axes(op, drift, x, y):
    # Separate the scale-dependent mean correction and the signed component.
    residual = op.copy()
    for a in (0, 1):
        b = 2 + 4 * a
        for j in (b, b + 1):
            plus = 0.5 * (op[:, j] + op[:, j + 2])
            residual[:, j] = drift * plus + (op[:, j] - plus)
            residual[:, j + 2] = drift * plus + (op[:, j + 2] - plus)
    residual[:, [0, 1, 30]] *= drift
    return scale(residual, x, y)


def dev_frames():
    truth = labels()
    _, scales = layout(load_graph(KEY))
    for keys, rois, offsets, cells, _ in chunks(KEY, "dev"):
        for i, name in enumerate(keys):
            gt = truth[name]
            if not len(gt):
                continue
            image = cells[offsets[i] : offsets[i + 1]]
            ids = np.flatnonzero(image[:, :2].max(1) > 0.05)
            level = LEVEL[ids]
            z = features(image[ids], level, scales)
            yield image[ids, :2], ids, z, scales[level, None], rois[i], gt


def tune(arms):
    # Vectorized channel projection; original scores fix the active set exactly.
    mat = np.stack(list(arms.values()), axis=2)
    if not np.all(mat == mat[:1]) or not np.all(mat[:, :, :, :2] == identity()[None, :, None, :2]):
        raise ValueError("Invalid shared or scoring channels")
    output = mat[0, :, :, 2:].reshape(31, -1)
    store = [[] for _ in arms]
    counts = np.zeros(3)
    for scores, idx, x, s, params, gt in dev_frames():
        valid = masks(gt)
        counts += valid.sum(0)
        r = np.empty((len(idx), 10), "f")
        r[:, :2] = scores
        adjusted = (x @ output * s).reshape(len(idx), len(arms), 8)
        for j, items in enumerate(store):
            r[:, 2:] = adjusted[:, j]
            pred = decode(r, idx, params)
            if not len(pred):
                continue
            keep, hits = flags(pred, gt[:, :4], valid)
            items.append(np.column_stack((pred[:, 4], keep, hits)))
    return {name: proxy_ap(v, counts) for name, v in zip(arms, store, strict=True)}


def objective(ap, ref):
    # Importance is given to the worst height group and average AP.
    diff = 100 * (np.array(ap) - ref)
    return float(diff.min() + 0.25 * diff.mean())


def run():
    data = source()
    seed = initial()
    old = seed - identity()
    arms = {"stock": np.stack([identity()] * 3), "start": seed}
    params = {}
    for p in (0.0, 0.3, 1.0):
        op = regress(data, p)
        for drift in (0.8, 1.0, 1.2):
            for x in (0.85, 1.0, 1.2):
                for y in (0.0, 0.5, 1.0):
                    k = f"{p}-{drift}-{x}-{y}"
                    params[k] = (p, drift, x, y)
                    arms[k] = axes(op, drift, x, y)
    start = perf_counter()
    scores = tune(arms)
    ref = np.maximum(scores["start"], scores["stock"])
    rank = {k: objective(v, ref) for k, v in scores.items()}
    chosen = max(params, key=rank.get)
    p, g, x, y = params[chosen]
    print(
        "selected",
        chosen,
        rank[chosen],
        scores[chosen],
        "start",
        scores["start"],
        "stock",
        scores["stock"],
        round(perf_counter() - start, 2),
        flush=True,
    )
    final = arms[chosen]
    cases = {
        "stock": arms["stock"],
        "start": seed,
        "selected": final,
        "x_only": axes(regress(data, p), g, x, 0),
        "y_only": axes(regress(data, p), g, 0, y),
        "start_retuned": axes(old, g, x, y),
        "no_drift": axes(regress(data, p), 0, x, y),
        "no_guard": axes(regress(data, 0), g, x, y),
        "unit": axes(regress(data, p), 1, 1, 1),
        "fixed": scale(project(KEY, data, "bias"), x, y),
    }
    for label, option in [
        ("no_direction", {"odd": False}),
        ("no_sibling_score", {"sibling": False}),
        ("no_robust", {"robust": False}),
        ("isotropic", {"isotropic": True}),
    ]:
        cases[label] = axes(regress(data, p, **option), g, x, y)
    np.savez(ROOT / "motion.npz", **cases)
    options = {
        "chosen": chosen,
        "rule": "min(delta)+0.25*mean(delta) against max(stock,start) in train-dev height groups 50,25,10; select only among new variants",
        "height_ap": scores,
        "objective": rank,
        "export": export("motion", final),
        "arms": list(cases),
    }
    (OUT / "motion.json").write_text(json.dumps(options, indent=2) + "\n")


if __name__ == "__main__":
    run()
