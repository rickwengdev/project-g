"""Post-hoc coordinate sensitivity on an immutable WIDER validation prediction bank.

Recompute both the fixed and frozen learned correction after removing the resize
approximation. Reuse the same scores, input IDs, ranking and threshold bins.
Never train or optimize offsets here.
"""

from __future__ import annotations

import json

import numpy as np

from experiments.frontier.wider_ap import GRID, LEVELS, annotations, evaluate

from ..common import BASE, digest, save
from . import compare, one, warm
from . import evaluate as study


def continuous(preds):
    gt = annotations()
    totals = sum(mask.sum(0) for _, mask in gt.values())
    scores = np.concatenate([r[:, 4] for r in preds.values()]).astype("d")
    low, high = scores.min(), scores.max()
    counts = np.zeros((1000, 3), np.int64)
    hits = np.zeros_like(counts)
    for key, (boxes, mask) in gt.items():
        p = preds[key].astype("d")
        if not len(p) or not len(boxes):
            continue
        lo = np.maximum(p[:, None, :2], boxes[None, :, :2])
        hi = np.minimum(
            (p[:, :2] + p[:, 2:4])[:, None], boxes[None, :, :2] + boxes[None, :, 2:4]
        )
        common = np.prod((hi - lo).clip(0), axis=2)
        iou = common / np.maximum(
            p[:, 2:4].prod(1)[:, None] + boxes[:, 2:4].prod(1)[None, :] - common,
            1.0e-12,
        )
        best = iou.argmax(1)
        ok = iou.max(1) >= 0.75
        counted = ~ok[:, None] | mask[best]
        tp = np.zeros_like(counted)
        ids = np.flatnonzero(ok)
        if len(ids):
            first = ids[np.unique(best[ids], return_index=True)[1]]
            tp[first] = mask[best[first]]
        indices = np.searchsorted(-GRID, -(p[:, 4] - low) / (high - low), side="left")
        np.add.at(counts, indices, counted)
        np.add.at(hits, indices, tp)
    envelope = np.maximum.accumulate(
        (hits.cumsum(0) / counts.cumsum(0).clip(1))[::-1], axis=0
    )[::-1]
    return dict(zip(LEVELS, (hits * envelope).sum(0) / totals, strict=True))


def run():
    path = study.REPORT / "single01_strict.json"
    prev = json.loads(path.read_text())
    shape = warm.shapes()
    src = warm.read("y7")
    rule = prev["fit"]
    about, model = study.params("single01")
    assert about["sha256"] == prev["operator"]
    arms = {"base": src}
    for a in ("fixed", "learned", "table"):
        arms[a] = compare.read(study.WORK / f"single01_strict_{a}.npz")
    arms.update(actual={}, actual_fixed={}, actual_learned={}, actual_table={})
    changed = 0
    for key, p in src.items():
        w, h = shape[key]
        r = 640 / max(w, h)
        correction = np.array(
            [r * w / max(1, round(r * w)), r * h / max(1, round(r * h))] * 2
        )
        q = p.copy()
        q[:, :4] = p[:, :4].astype("d") * correction
        changed += int(bool(np.any(abs(correction - 1.0) > 1.0e-12)))
        arms["actual"][key] = q
        corr = one.predict(q, w, h, model, rule, True)
        for a in ("fixed", "learned", "table"):
            arms["actual_" + a][key] = corr[a]
    results = {}
    draws = {}
    for a, rows in arms.items():
        assert set(rows) == set(src) and all(
            np.array_equal(p[:, 4], rows[k][:, 4]) for k, p in src.items()
        )
        ap50 = evaluate(rows)
        ap75 = evaluate(rows, min_iou=0.75)
        alt = continuous(rows)
        if a in ("base", "fixed", "learned", "table"):
            np.testing.assert_allclose(
                list(ap75.values()),
                list(prev["ap"]["original" if a == "base" else a]["75"].values()),
                atol=1.0e-10,
                rtol=0,
            )
        results[a] = {"ap50": ap50, "ap75": ap75, "continuous75": alt}
        print(a, [round(100 * x["hard"], 5) for x in [ap50, ap75, alt]], flush=True)
        if a != "actual":
            draws[a] = one.sample(rows)
    diffs = {}
    for l, r in (
        ("learned", "base"),
        ("fixed", "base"),
        ("learned", "fixed"),
        ("learned", "table"),
        ("actual_learned", "actual_fixed"),
        ("actual_learned", "actual_table"),
        ("actual_learned", "learned"),
    ):
        diffs[l + "_minus_" + r] = {
            key: compare.compare(v, draws[r][key]) for key, v in draws[l].items()
        }
    result = {
        "source_sha256": digest(BASE / "data/adapt/public_y7_base.npz"),
        "reference": digest(path),
        "code": digest(__file__),
        "frames": len(src),
        "changed_ratio_frames": changed,
        "rows": sum(map(len, src.values())),
        "fixed_xy": rule["absolute"],
        "same_ids_and_scores": True,
        "study": "Post-hoc WIDER validation. Re-evaluate the frozen operator and fixed controls on reprojected candidate boxes. No new NMS and no refit. Paired 4000 event resamples conditional on the fitted parameter values and fixed score bins.",
        "results": results,
        "paired_pp": diffs,
    }
    save(study.REPORT / "coordinate_audit.json", result)


if __name__ == "__main__":
    run()
