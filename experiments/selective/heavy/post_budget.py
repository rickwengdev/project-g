"""Secondary top-K ablation, no graph or score modification.

Only rerank by the same original score. Stable greedy suppression must keep the
old post-NMS detections as a prefix when later proposals are allowed through.
This is a within-image statement, not a guarantee on AP over multiple images.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from experiments.l4.common import finish
from experiments.selective.common import digest, save
from experiments.selective.public import pg_metrics
from silicon import indexed_nms

from . import challenge, view_scores, views

GROUPS = view_scores.GROUPS


def tail(raw):
    if len(raw) > 200000:
        raise ValueError("Over local NMS capacity")
    if len(raw) == 0:
        return raw
    a = np.zeros((len(raw), 15), "f")
    a[:, :4] = raw[:, :4]
    a[:, 4] = raw[:, 5]
    a[:, 14] = raw[:, 4]
    return indexed_nms(a, 1024)[:, [0, 1, 2, 3, 14, 4]].copy()


def stats(rows, gt, mass):
    marks = np.concatenate(
        [
            pg_metrics.marks(p[:, :5], entry)
            for p, entry in zip(rows, gt.values(), strict=True)
        ]
    )
    score = np.concatenate(rows)[:, 4]
    bins = pg_metrics.bins(score)
    values = pg_metrics.matrix(marks[:, 0])
    at_half = values[score >= 0.5].sum(0)
    hist = np.column_stack(
        [np.bincount(bins, weights=v, minlength=1000) for v in values.T]
    )
    ap = pg_metrics.integrate(hist, mass)
    return {
        "boxes": len(score),
        "tp50": at_half[3:].tolist(),
        "fp50": (at_half[:3] - at_half[3:]).tolist(),
        "hits": values[:, 3:].sum(0).tolist(),
        "ap50": ap.tolist(),
    }


def run(k, suite=views, partial=False):
    suite.plan()
    ids = suite.sample()
    gt = suite.truth(ids)
    mass = np.stack([m.sum(0) for _, m in gt.values()]).sum(0)
    data = {
        v: view_scores.load(k, v, ids, gt, suite)
        for v in sorted({p for group in views.CONTROL.values() for p in group})
    }
    result = {
        "scope": "Secondary diagnostic. Identical unmodified >0.05 proposals, score order, greedy 0.4 NMS and detectors. No external benchmark.",
        "model": k,
        "plan": digest(suite.PLAN),
        "script": digest(Path(__file__)),
        "targets": mass.tolist(),
        "columns": GROUPS,
        "arms": {},
    }
    for arm, group in views.CONTROL.items():
        if not all(data[v] is not None for v in group):
            if not partial:
                raise ValueError("Missing view " + arm)
            continue
        prior = []
        uncapped = []
        active = 0
        max_pre = 0
        for rows in zip(*(data[v]["raw"] for v in group), strict=True):
            raw = np.concatenate(rows)
            active += int(len(raw) > 5000)
            max_pre = max(max_pre, len(raw))
            a = finish(raw)
            b = tail(raw)
            np.testing.assert_array_equal(a, b[: len(a)])
            prior.append(a)
            uncapped.append(b)
        old = stats(prior, gt, mass)
        kept = stats([r[:750] for r in uncapped], gt, mass)
        final = stats(uncapped, gt, mass)
        extra = np.array(kept["hits"]) - np.array(old["hits"])
        if np.any(extra < 0):
            raise ValueError("A later candidate removed an earlier true positive")
        result["arms"][arm] = {
            "old_rows_exact_prefix": True,
            "max_pre": max_pre,
            "affected_images": active,
            "standard": old,
            "no_pre_cap": kept,
            "neither_cap": final,
            "recovered_hits": extra.tolist(),
            "recovered_recall_pp": (100 * extra / mass).tolist(),
            "ap50_delta_pp": (
                100 * (np.array(kept["ap50"]) - np.array(old["ap50"]))
            ).tolist(),
        }
        if active:
            print(
                k,
                arm,
                active,
                max_pre,
                extra,
                round(100 * (kept["ap50"][0] - old["ap50"][0]), 3),
                flush=True,
            )
    save(suite.OUT / (k + ("_partial" if partial else "") + "_caps.json"), result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("keys", nargs="+", choices=list(views.SOURCE))
    p.add_argument("--partial", action="store_true")
    p.add_argument("--challenge", action="store_true")
    o = p.parse_args()
    for key in o.keys:
        run(key, challenge if o.challenge else views, o.partial)
