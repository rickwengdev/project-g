"""Paired AP comparisons. Alternate height masks are never official WIDER difficulties."""

import numpy as np
from scipy.sparse import csr_matrix

from experiments.frontier.paired import sample
from experiments.frontier.wider_ap import GRID, LEVELS, evaluate, flags

PROXIES = ("overall", "height50", "height25", "height10")
REPS = 4000
SEED = 482817


def masks(boxes, valid):
    return valid[:, None] & (boxes[:, 3:4] >= np.array([0, 50, 25, 10]))


def bootstrap(n):
    return np.vstack((np.ones(n), np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), REPS)))


def external_sample(preds, gt, groups, weights):
    if set(preds) != set(gt):
        raise ValueError("Wrong image set")
    c = len(PROXIES)
    n = weights.shape[1]
    totals = np.zeros((n, c))
    low = min(float(p[:, 4].min()) for p in preds.values() if len(p))
    high = max(float(p[:, 4].max()) for p in preds.values() if len(p))
    hist = np.zeros((n, len(GRID), 2 * c), np.float64)
    for name, (truth, valid) in gt.items():
        m = masks(truth, valid)
        gid = groups[name]
        totals[gid] += m.sum(0)
        p = preds[name]
        if not len(p):
            continue
        if np.any(np.diff(p[:, 4]) > 0) or not np.isfinite(p).all():
            raise ValueError("Invalid predictions")
        if len(truth):
            keep, tp = flags(p, truth, m)
        else:
            keep = np.ones((len(p), c), bool)
            tp = np.zeros_like(keep)
        score = (p[:, 4].astype("d") - low) / (high - low) if high > low else np.ones(len(p))
        bins = np.searchsorted(-GRID, -score, side="left")
        np.add.at(hist[gid], bins, np.column_stack([keep, tp]))
    matrix = csr_matrix(hist.reshape(n, -1))
    rows = []
    for w in np.array_split(weights, 40):
        b = (matrix.T @ w.T).T.reshape(len(w), len(GRID), 2 * c)
        pr = b.cumsum(1)
        precision = pr[:, :, c:] / pr[:, :, :c].clip(1.0)
        envelope = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
        denom = w @ totals
        if np.any(denom == 0):
            raise ValueError("Insufficient labels per group")
        rows.append((b[:, :, c:] * envelope).sum(1) / denom)
    return np.vstack(rows)


def comparisons(values, levels, challengers):
    target = values["selected"]
    summary = {}
    count = len(levels) * len(challengers)
    for model, rows in values.items():
        diff = (target - rows) * 100
        a, b = np.percentile(diff[1:], [2.5, 97.5], axis=0)
        lower = np.quantile(diff[1:], 0.05 / count, axis=0)
        score = {
            name: {
                "ap": float(rows[0, i]),
                "selected_minus_pp": float(diff[0, i]),
                "ci95_pp": [float(a[i]), float(b[i])],
                "simultaneous_lower_pp": float(lower[i]) if model in challengers else None,
            }
            for i, name in enumerate(levels)
        }
        summary[model] = score
    return {
        "reps": REPS,
        "seed": SEED,
        "family": list(challengers),
        "comparisons": count,
        "all_positive": all(summary[k][l]["selected_minus_pp"] > 0 for k in challengers for l in levels),
        "all_simultaneous_lower_positive": all(
            summary[k][l]["simultaneous_lower_pp"] > 0 for k in challengers for l in levels
        ),
        "results": summary,
    }


def wider(stream, challengers):
    w = bootstrap(61)
    results = {}
    for k, pred in stream:
        rows = sample(pred, w)
        ap = evaluate(pred)
        np.testing.assert_allclose(rows[0], [ap[name] for name in LEVELS], atol=1e-9, rtol=0)
        results[k] = rows
    return comparisons(results, LEVELS, challengers)


def independent(stream, gt, external, *, normalized=True):
    if external and normalized:
        from .units import pixels

        gt = pixels(gt)
    names = sorted(gt)
    clusters = sorted({k if external else k.split("/")[0] for k in names})
    mapping = {k: clusters.index(k if external else k.split("/")[0]) for k in names}
    w = bootstrap(len(clusters))
    results = {k: external_sample(pred, gt, mapping, w) for k, pred in stream}
    summary = comparisons(results, PROXIES, tuple(k for k in results if k != "selected"))
    summary.update(
        images=len(gt),
        clusters=len(clusters),
        empty_images=sum(len(b) == 0 for b, _ in gt.values()),
        targets=np.sum([masks(t, v).sum(0) for t, v in gt.values()], axis=0).tolist(),
    )
    return summary
