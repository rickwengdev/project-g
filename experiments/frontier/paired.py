"""Paired cluster bootstrap. Freeze normalization and resample the 61 WIDER event categories."""

import json

import numpy as np

from .assets import OUT
from .pyramid import MODES, vote
from .wider_ap import GRID, LEVELS, annotations, cached, flags


def histograms(preds):
    gt = annotations()
    if set(preds) != set(gt):
        raise ValueError("WIDER input mismatch")
    names = sorted({key.split("/")[0] for key in gt})
    if len(names) != 61:
        raise ValueError("Missing events")
    hist = np.zeros((61, len(GRID), 6))
    totals = np.zeros((61, 3))
    low = min(r[:, -1].min() for r in preds.values() if len(r))
    high = max(r[:, -1].max() for r in preds.values() if len(r))
    for key, (boxes, mask) in gt.items():
        group = names.index(key.split("/")[0])
        totals[group] += mask.sum(0)
        p = preds[key]
        if not len(p) or not len(boxes):
            continue
        kept, hits = flags(p, boxes, mask)
        scores = (p[:, 4].astype("d") - float(low)) / (float(high) - float(low))
        bins = np.searchsorted(-GRID, -scores, side="left")
        np.add.at(hist[group], bins, np.column_stack([kept, hits]))
    return hist, totals


def sample(preds, weights):
    bins, counts = histograms(preds)
    rows = []
    for w in np.array_split(weights, 20):
        totals = w @ counts
        data = (w @ bins.reshape(61, -1)).reshape(len(w), len(GRID), 6)
        pr = data.cumsum(1)
        precision = pr[:, :, 3:] / pr[:, :, :3].clip(1.0)
        envelope = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
        rows.append((data[:, :, 3:] * envelope).sum(1) / totals)
    return np.vstack(rows)


def run():
    draws = np.random.default_rng(7043).multinomial(61, np.ones(61) / 61, 2000)
    weights = np.vstack([np.ones((1, 61)), draws])
    case = "large_pair"
    entries = {key: cached(key) for key in MODES[case]}
    merged = {key: vote([s[key] for s in entries.values()]) for key in annotations()}
    measured = sample(merged, weights)
    report = {}
    for key in (*MODES[case], "retina50_640", "yolo"):
        ref = sample(entries[key] if key in entries else cached(key), weights)
        for name, z in ((case, measured), (key, ref)):
            original = json.loads((OUT / (name + ".json")).read_text())
            np.testing.assert_allclose(z[0], [original[k] for k in LEVELS], atol=1e-10)
        diff = (measured - ref) * 100
        ci = np.percentile(diff[1:], [2.5, 97.5], axis=0)
        report[key] = {
            k: {"delta_pp": float(diff[0, i]), "ci95_pp": ci[:, i].tolist()}
            for i, k in enumerate(LEVELS)
        }
    (OUT / "bootstrap.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    run()
