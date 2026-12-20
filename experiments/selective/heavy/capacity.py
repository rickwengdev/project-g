"""Separate early truncation, greedy suppression, matching competition and post cap."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.l4.common import finish
from experiments.selective.common import digest, save
from experiments.selective.public import pg_metrics

from . import challenge, post_budget, view_scores, views

STAGES = (
    "coverage_005",
    "coverage_05",
    "assignable",
    "after_top5000",
    "after_nms",
    "after_750",
)
POLICIES = ("standard", "pre_only", "post_only", "neither")


def nearest(raw, boxes, mask):
    """Count distinct nearest eligible GTs at IoU .5 before NMS, in bounded memory."""
    if len(raw) == 0 or len(boxes) == 0:
        return np.zeros(3, dtype=int)
    # Only candidates within an area factor of two can reach IoU .5.
    p = raw[:, :2].astype("d")
    q = p + raw[:, 2:4] + 1
    area = (q - p).prod(1)
    weight = np.full(len(raw), -1.0, "d")
    best = np.full(len(raw), -1, dtype=int)
    for i, b in enumerate(boxes):
        x = b[:2]
        y = x + b[2:] + 1
        z = (y - x).prod()
        ids = np.flatnonzero(
            (area >= 0.5 * z)
            & (area <= 2 * z)
            & (q[:, 0] > x[0])
            & (p[:, 0] < y[0])
            & (q[:, 1] > x[1])
            & (p[:, 1] < y[1])
        )
        if not len(ids):
            continue
        inter = np.maximum(0, np.minimum(q[ids], y) - np.maximum(p[ids], x)).prod(1)
        iou = inter / np.maximum(area[ids] + z - inter, 1e-12)
        improve = (iou >= 0.5) & (iou > weight[ids])
        weight[ids[improve]] = iou[improve]
        best[ids[improve]] = i
    return mask[np.unique(best[best >= 0])].sum(0)


def hits(raw, gt):
    bits = pg_metrics.marks(raw[:, :5], gt)[:, 0]
    return pg_metrics.matrix(bits)[:, 3:].sum(0).astype("i8")


def cascade(raw, ceiling, target):
    b, mask = target
    top = raw if len(raw) <= 5000 else raw[np.argsort(-raw[:, 4], kind="stable")[:5000]]
    pre = post_budget.tail(top)
    full = post_budget.tail(raw) if len(raw) > 5000 else pre
    # Truncation removes only lower priority entries of a stable sorted stream.
    np.testing.assert_array_equal(full[: len(pre)], pre)
    np.testing.assert_array_equal(finish(raw), pre[:750])
    slots = {
        "standard": pre[:750],
        "pre_only": pre,
        "post_only": full[:750],
        "neither": full,
    }
    v = [
        (mask & (ceiling[:, None] > 0.005)).sum(0),
        (mask & (ceiling[:, None] > 0.05)).sum(0),
        nearest(raw, b, mask),
        nearest(top, b, mask),
        hits(pre, target),
        hits(pre[:750], target),
    ]
    if (np.diff(np.asarray(v), axis=0) > 0).any():
        raise ValueError("Invalid stage ordering")
    # Independent verification of geometry assignment vs exact evaluation.
    if not np.array_equal(nearest(full, b, mask), hits(full, target)):
        raise ValueError("Inconsistent nearest match")
    return np.stack(v), slots


def run(k, suite=views):
    suite.plan()
    keys = suite.sample()
    gt = suite.truth(keys)
    mass = np.stack([mask.sum(0) for b, mask in gt.values()]).sum(0)
    report = json.loads((suite.OUT / (k + ".json")).read_text())
    if report["missing"]:
        raise ValueError("Final scores required")
    primitives = {
        v: view_scores.load(k, v, keys, gt, suite)
        for v in {p for group in views.CONTROL.values() for p in group}
    }
    out = {
        "scope": "Post hoc decomposition. Nearest-match recall before greedy suppression. No parameter fitting or score changes.",
        "script": digest(Path(__file__)),
        "plan": digest(suite.PLAN),
        "columns": view_scores.GROUPS,
        "targets": mass.tolist(),
        "arms": {},
    }
    for a, group in views.CONTROL.items():
        by_policy = {tag: [] for tag in POLICIES}
        totals = np.zeros((len(STAGES), 3), dtype="i8")
        for i, t in enumerate(gt.values()):
            raw = np.concatenate([primitives[p]["raw"][i] for p in group])
            ceiling = np.maximum.reduce([primitives[p]["best"][i] for p in group])
            series, slots = cascade(raw, ceiling, t)
            totals += series
            for tag, rows in slots.items():
                by_policy[tag].append(rows)
        summaries = {
            tag: post_budget.stats(rows, gt, mass) for tag, rows in by_policy.items()
        }
        expected = [report["arms"][a][name]["ap50"] for name in view_scores.GROUPS]
        np.testing.assert_allclose(
            summaries["standard"]["ap50"], expected, atol=1e-10, rtol=0
        )
        losses = np.vstack([mass, totals[:-1]]) - totals
        out["arms"][a] = {
            "stages": dict(zip(STAGES, totals.tolist(), strict=True)),
            "losses": dict(
                zip(
                    (
                        "missed_005",
                        "admission",
                        "assignment",
                        "top5000",
                        "nms",
                        "cap750",
                    ),
                    losses.tolist(),
                    strict=True,
                )
            ),
            "policies": summaries,
        }
        if a in ("s640", "rect1280", "s1600", "tile3", "all_views"):
            print(
                k,
                a,
                totals[:, 2].tolist(),
                [v["hits"][2] for v in summaries.values()],
                flush=True,
            )
    save(suite.OUT / (k + "_capacity.json"), out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("keys", nargs="+", choices=list(views.SOURCE))
    p.add_argument("--challenge", action="store_true")
    args = p.parse_args()
    for k in args.keys:
        run(k, challenge if args.challenge else views)
