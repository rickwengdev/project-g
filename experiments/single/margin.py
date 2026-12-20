"""Exploratory. Fit the IoU boundary directly in the same shared filter subspace."""

import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from experiments.frontier.wider_ap import flags

from .cache import chunks
from .dataset import LOCAL, OUT, labels
from .head import fold, layout, load_graph
from .learn import channels, collect_train, fit_maps, maps, mirror
from .sweep import boxes, dev_ap, sparse


def crossing(delta, base, target, pixel):
    """Per-observation smooth hit probability and exact 4-vector derivative.

    Distances use left/top/right/bottom order, all measured from the same
    anchor. Pixel is one original image pixel in pre-scale units.
    """
    box = base + delta
    short = np.minimum(box, target)
    size = box[:, :2] + box[:, 2:] + pixel
    gt = target[:, :2] + target[:, 2:] + pixel
    shared = short[:, :2] + short[:, 2:] + pixel
    inter = shared.clip(0).prod(1, keepdims=True)
    area = size.clip(0).prod(1, keepdims=True)
    union = (area + gt.prod(1, keepdims=True) - inter).clip(1e-8)
    overlap = inter / union
    hit = expit((overlap - 0.5) / 0.055)
    d_inter = np.tile(shared[:, ::-1], (1, 2)) * (box < target) * (inter > 0)
    d_area = np.tile(size[:, ::-1], (1, 2)) * (area > 0)
    grad = ((1 + overlap) * d_inter - overlap * d_area) / union
    return hit, hit * (1 - hit) * grad / 0.055


def regress(d, use, anchor):
    start = 2 + 4 * anchor
    base = d[:, start : start + 4]
    target = base + d[:, 31:35]
    pixel = d[:, 40:41]
    extent = (base[:, :2] + base[:, 2:] + pixel).mean(1, keepdims=True).clip(0.5)
    w = (0.35 + expit(d[:, anchor : anchor + 1])) / len(d)
    # Use a constant plus the selected channels. Standardization is folded too.
    x = d[:, use]
    mean = x.mean(0)
    scale = x.std(0).clip(0.2)
    phi = np.column_stack(((x - mean) / scale, np.ones(len(d))))

    def objective(flat):
        theta = flat.reshape(-1, 4)
        delta = phi @ theta
        hit, grad = crossing(delta, base, target, pixel)
        loss = w * ((delta / extent) ** 2).sum(1, keepdims=True) * 2 - w * hit
        derivative = phi.T @ (w * (4 * delta / extent**2 - grad))
        return float(loss.sum() + 0.035 * flat @ flat), derivative.ravel() + 0.07 * flat

    res = minimize(
        objective,
        np.zeros(phi.shape[1] * 4),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 50, "ftol": 1e-10},
    )
    if not np.isfinite(res.fun) or res.fun > objective(np.zeros_like(res.x))[0]:
        raise ValueError(res.message)
    coef = res.x.reshape(-1, 4).copy()
    coef[:-1] /= scale[:, None]
    coef[-1] -= mean @ coef[:-1]
    return coef


def conditional(d, use, a):
    # Estimate an adjustment within narrow original-score bands. Removing the
    # affine conditional mean protects the old ranking and the low-score tail.
    x = d[:, use]
    target = d[:, 37] >= 0.5
    groups = np.minimum(19, (expit(d[:, a]) * 20).astype(int))
    y = d[:, a]
    evidence = np.column_stack([np.ones(len(d)), y])
    # Balance the score bands so the abundant background cannot set the slope.
    wt = 1.0 / np.bincount(groups)[groups]
    wt *= len(wt) / wt.sum()
    projection = np.linalg.solve((evidence.T * wt) @ evidence, (evidence.T * wt) @ x)
    centered = x - evidence @ projection
    design = np.column_stack([y, centered])
    clf = LogisticRegression(C=0.01, max_iter=200, tol=1e-8).fit(design, target)
    slope = clf.coef_[0, 0]
    result = np.zeros(31)
    if slope > 0.1:
        result[use] = clf.coef_[0, 1:] / slope
        result[[-1, a]] -= projection @ result[use]
    return result


def residuals(key, samples, variant="full"):
    heads, _ = layout(load_graph(key))
    blocks = {}
    for head in dict.fromkeys(heads):
        block = np.zeros((31, 10), "f")
        select = np.isin(samples[:, 35], [i for i, h in enumerate(heads) if h == head])
        for a in (0, 1):
            use = channels(variant, a)
            r = samples[select & (samples[:, 36] == a) & (samples[:, 38] > 0) & (samples[:, 39] > 0)]
            # Small annotated faces below the proxy threshold are ignored.
            r = r[(r[:, 37] < 0.5) | (r[:, 41] >= 10)]
            if len(r) < 250:
                continue
            r = np.concatenate([r, mirror(r)]).astype("d")
            d = r[(r[:, 37] > 0.25) & (r[:, 41] >= 10)]
            start = 2 + 4 * a
            if len(d) >= 120:
                block[[*use, 30], start : start + 4] = regress(d, use, a)
            if len(np.unique(r[:, 37] >= 0.5)) == 2:
                block[:, a] = conditional(r, use, a)
        blocks[head] = block
    return np.stack([blocks[h] for h in heads])


def proxy_tune(key, resid):
    gt = labels()
    _, scales = layout(load_graph(key))
    grid = [(s, b, offset) for s in (0, 0.5, 1) for b in (0, 0.5, 1) for offset in (0, 0.35)]
    counts = np.zeros(3)
    scores = {p: [] for p in grid}
    for keys, rois, offsets, cells, _ in chunks(key, "dev"):
        for i, name in enumerate(keys):
            truth = gt[name]
            if not len(truth):
                continue
            valid = (truth[:, 4:5] == 0) & (truth[:, 3:4] >= np.array([50, 25, 10]))
            counts += valid.sum(0)
            raw = cells[offsets[i] : offsets[i + 1]]
            # Upper bound includes both score endpoints plus the largest shift.
            upper = resid.copy()
            upper[:, -1, :2] += 0.35
            idx, x, logits, delta = sparse(raw, scales, upper)
            include = np.flatnonzero((raw[:, :2] > expit(logit(0.05) - 0.35 - 1e-5)).any(1))
            if not np.isin(include, idx).all():
                from .sweep import dense_adjust

                z, d = dense_adjust(raw, scales, upper)
                idx = np.union1d(idx, include)
                x, logits, delta = raw[idx, :10], z[idx], d[idx]
            delta[:, :2] -= 0.35
            for pair in grid:
                s, b, offset = pair
                op = delta.copy()
                op[:, :2] = s * op[:, :2] + offset
                pred = boxes((idx, x, logits, op), rois[i], 1 if s or offset else 0, b)
                if not len(pred):
                    continue
                keep, hits = flags(pred, truth[:, :4], valid)
                scores[pair].append(np.column_stack([pred[:, 4], keep, hits]))
    results = []
    for (s, b, offset), items in scores.items():
        v = np.vstack(items)
        ap = []
        for j in range(3):
            chosen = v[v[:, 1 + j] > 0]
            ap.append(float(dev_ap(chosen[:, 0], chosen[:, 4 + j], counts[j])))
        if not results:
            baseline = np.array(ap)
        dif = np.array(ap) - baseline
        results.append(
            {
                "score": s,
                "box": b,
                "offset": offset,
                "ap": ap,
                "objective": float(dif.min() + 0.25 * dif.mean()),
            }
        )
    return max(results, key=lambda r: r["objective"]), results


def run(key):
    samples = collect_train(key, extended=True)
    op = residuals(key, samples)
    print("fit", key, flush=True)
    best, grid = proxy_tune(key, op)
    print("chosen", key, best, "base", grid[0], flush=True)
    s, b, offset = [best[k] for k in ("score", "box", "offset")]

    def arm(op, s=s, b=b, offset=offset):
        out = maps(op, s, b)
        out[:, -1, :2] += offset
        return out

    variants = {
        "original": maps(op, 0, 0),
        "selected": arm(op),
        "box_only": arm(op, 0, b, 0),
        "score_only": arm(op, s, 0),
        "shift_only": arm(op, 0, 0),
        "without_shift": arm(op, offset=0),
        "full_box": arm(op, 0, 1, 0),
        "full_score": arm(op, 1, 0, 0),
        "full": arm(op, 1, 1, 0),
    }
    for variant in ("own", "without_landmarks"):
        alt = residuals(key, samples, variant)
        variants[variant] = arm(alt)
        variants["full_" + variant] = arm(alt, 1, 1, 0)
    ridge = fit_maps(key, samples[:, :40], "without_robust")
    ridge[:, :, :2] = op[:, :, :2]
    variants["squared"] = arm(ridge)
    simple = np.zeros_like(op)
    for j in range(2, 10):
        simple[:, j, j] = op[:, j, j]
    variants["diagonal"] = arm(simple)
    np.savez(LOCAL / f"{key}_margin_maps.npz", **variants)
    (LOCAL / f"{key}_margin.onnx").write_bytes(fold(key, variants["selected"]).SerializeToString())
    (OUT / f"{key}_margin_selection.json").write_text(
        json.dumps({"selection": best, "grid": grid}, indent=2) + "\n"
    )
    print("frozen margin", key, flush=True)


if __name__ == "__main__":
    import sys

    for key in sys.argv[1:]:
        run(key)
