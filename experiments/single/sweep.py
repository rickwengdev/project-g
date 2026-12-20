"""Fit, tune on train-dev only, and freeze the selection before reading validation responses."""

import itertools
import json

import numpy as np
from scipy.special import expit, logit

from experiments.frontier.wider_ap import flags, precision_integral

from .cache import chunks
from .dataset import LOCAL, OUT, labels
from .head import BREAKS, decode, fold, layout, load_graph
from .learn import collect_train, fit_maps, maps


def dense_adjust(raw, scales, residual):
    # raw is [cell, (probabilities, post-scale distances, point offsets)]
    z = raw.copy()
    z[:, :2] = logit(z[:, :2].clip(1.0e-12, 1.0 - 1.0e-7))
    deltas = np.empty((len(raw), 10), "f")
    for level, (start, end) in enumerate(itertools.pairwise(BREAKS)):
        src = z[start:end]
        src[:, 2:10] /= scales[level]
        d = deltas[start:end]
        np.matmul(src, residual[level, :30], out=d)
        d += residual[level, 30]
        d[:, 2:] *= scales[level]
    return z[:, :2], deltas


def sparse(image, scales, residual):
    logits, delta = dense_adjust(image, scales, residual)
    # Every intermediate logit is between its base and full-strength endpoints.
    active = np.flatnonzero((np.maximum(logits, logits + delta[:, :2]) > logit(0.05) - 1.0e-5).any(1))
    return active, image[active, :10].copy(), logits[active], delta[active]


def boxes(row, params, s, b):
    idx, x, logits, delta = row
    r = x.copy()
    if s:
        r[:, :2] = expit(logits + s * delta[:, :2])
    if b:
        r[:, 2:10] += b * delta[:, 2:]
    return decode(r, idx, params)


def dev_ap(p, tp, n):
    order = np.argsort(-p, kind="stable")
    t = tp[order].cumsum()
    return precision_integral(t / np.arange(1, len(t) + 1), t / n)


def tune(key, residual):
    _, scales = layout(load_graph(key))
    gt = labels()
    grid = [(s, b) for s in (0.0, 0.125, 0.25, 0.5, 0.75, 1.0) for b in (0.0, 0.25, 0.5, 0.75, 1.0)]
    scores = {pair: [] for pair in grid}
    count = 0
    for keys, rois, offsets, cells, _ in chunks(key, "dev"):
        for i, name in enumerate(keys):
            truth = gt[name]
            if not len(truth):
                continue
            valid = truth[:, 4:5] == 0
            count += int(valid.sum())
            sample = sparse(cells[offsets[i] : offsets[i + 1]], scales, residual)
            for pair in grid:
                pred = boxes(sample, rois[i], *pair)
                if not len(pred):
                    continue
                keep, hits = flags(pred, truth[:, :4], valid)
                good = keep[:, 0]
                scores[pair].append(np.column_stack([pred[good, 4], hits[good, 0]]))
    results = []
    for (s, b), items in scores.items():
        arr = np.vstack(items)
        results.append({"score": s, "box": b, "dev_ap": float(dev_ap(arr[:, 0], arr[:, 1], count))})
    best = max(results, key=lambda x: x["dev_ap"])
    return best, results


def freeze(key):
    samples = collect_train(key)
    residual = fit_maps(key, samples)
    best, runs = tune(key, residual)
    print(key, best, runs[0], flush=True)
    s, b = best["score"], best["box"]
    variations = {
        "original": maps(residual, 0, 0),
        "selected": maps(residual, s, b),
        "box_only": maps(residual, 0, b),
        "score_only": maps(residual, s, 0),
        "unshrunk": maps(residual, 1.0, 1.0),
    }
    for v in (
        "own",
        "without_landmarks",
        "without_neighbor_logit",
        "without_neighbor_geometry",
        "without_symmetry",
        "without_robust",
        "diagonal",
    ):
        variations[v] = maps(fit_maps(key, samples, v), s, b)
    np.savez(LOCAL / f"{key}_maps.npz", **variations)
    output = LOCAL / f"{key}_folded.onnx"
    output.write_bytes(fold(key, variations["selected"]).SerializeToString())
    info = {
        "selection": best,
        "grid": runs,
        "samples": len(samples),
        "model": key,
        "arms": list(variations),
    }
    (OUT / f"{key}_selection.json").write_text(json.dumps(info, indent=2) + "\n")
    print("frozen", key, len(samples), flush=True)


if __name__ == "__main__":
    import sys

    freeze(sys.argv[1])
