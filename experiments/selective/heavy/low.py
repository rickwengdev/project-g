"""Secondary, prespecified score-admission by global top-K ablation.

The original 18 controls remain unchanged. This diagnostic runs only on the
separate positive-frame sensitivity set and needs no further network calls.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from engine import nms
from experiments.l4.common import finish
from experiments.selective.common import digest, save
from experiments.selective.public import pg_metrics
from silicon import indexed_nms

from . import challenge as sample
from . import view_scores, views

PLAN = sample.PLAN.with_name("tail_design.json")
METHODS = ("capped_05", "capped_005", "open_05", "open_005")


def register():
    sample.plan()
    rec = {
        "scope": "Post hoc WIDER train-dev sensitivity only. No calibration, new data, selection or score adjustment.",
        "member_sha256": digest(sample.PLAN),
        "geometry_sha256": digest(views.PLAN),
        "admission_by_pre_nms_cap": list(METHODS),
        "controls": list(views.CONTROL),
        "score_thresholds": [0.05, 0.005],
        "pre_cap": [5000, None],
        "post_cap": 750,
        "iou": 0.4,
        "report": "1000-bin AP50 and unbinned score-tie AP50, post-NMS recall, display false positives at .5.",
        "tie_policy": "Stable descending admission. All previous rows must remain the exact initial prefix on lowering the threshold within each cap policy.",
    }
    if PLAN.exists():
        if json.loads(PLAN.read_text()) != rec:
            raise ValueError("Tail analysis changed")
    else:
        save(PLAN, rec)
    return rec


def lower(model, mode, n):
    result = [None] * n
    for view in ("landscape", "portrait") if mode == "rect1280" else (mode,):
        if not sample.verified(model, view):
            raise ValueError("Unverified response evidence")
        with np.load(sample.item(model, view), allow_pickle=False) as z:
            if not len(z["idx"]):
                continue
            rows = np.split(z["lower"], z["lower_counts"][:-1].cumsum())
            for i, r in zip(z["idx"], rows, strict=True):
                if (
                    r.ndim != 2
                    or r.shape[1] != 5
                    or np.any((r[:, 4] > 0.05) | (r[:, 4] <= 0.005))
                ):
                    raise ValueError("Expected the .005 to .05 tail")
                result[i] = r
    if any(x is None for x in result):
        raise ValueError("Incomplete lower-score coverage")
    return result


def suppress(raw, cut, limit):
    """Stop once 750 have survived a complete descending-score prefix."""
    if raw.shape[1] != 5 or raw.dtype != np.float32 or not np.isfinite(raw).all():
        raise ValueError("Invalid FP32 candidates")
    if not len(raw):
        return raw
    if len(raw) > 5000:
        raw = raw[np.argsort(-raw[:, 4], kind="stable")]
    bound = min(len(raw), 5000)
    while True:
        arr = np.zeros((bound, 15), "f")
        arr[:, :4] = raw[:bound, :4]
        arr[:, -1] = raw[:bound, 4]
        if bound < 48:
            kept = nms(arr, cut)
        else:
            kept = indexed_nms(arr, 1024)
        if limit or len(kept) >= 750 or bound == len(raw):
            return kept[:750, [0, 1, 2, 3, 14]].copy()
        if bound >= 200000:
            raise ValueError("Candidate count beyond current indexed kernel")
        bound = min(bound * 2, len(raw), 200000)


def exact_ap(scores, flags, denominator):
    order = np.argsort(-scores, kind="stable")
    v = scores[order]
    end = np.flatnonzero(np.r_[v[:-1] != v[1:], True])
    table = pg_metrics.matrix(flags[order]).cumsum(0)[end].astype("d")
    precision = table[:, 3:] / np.maximum(table[:, :3], 1)
    env = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
    return (np.diff(table[:, 3:], axis=0, prepend=np.zeros((1, 3))) * env).sum(
        0
    ) / denominator


def score(rows, targets, counts):
    z = np.concatenate(rows)
    mask = np.concatenate(
        [pg_metrics.marks(p, t) for p, t in zip(rows, targets, strict=True)]
    )
    bins = pg_metrics.bins(z[:, 4])
    bits = pg_metrics.matrix(mask[:, 0])
    hist = np.column_stack(
        [np.bincount(bins, weights=v, minlength=1000) for v in bits.T]
    )
    tp = bits[:, 3:].sum(0)
    shown = bits[z[:, 4] >= 0.5].sum(0)
    return {
        "boxes": len(z),
        "frames_at_750": sum(len(r) == 750 for r in rows),
        "hits": tp.tolist(),
        "recall": (tp / counts).tolist(),
        "fp": (bits[:, :3].sum(0) - tp).tolist(),
        "tp_at_0.5": shown[3:].tolist(),
        "fp_at_0.5": (shown[:3] - shown[3:]).tolist(),
        "ap50": pg_metrics.integrate(hist, counts).tolist(),
        "exact_ap50": exact_ap(z[:, 4], mask[:, 0], counts).tolist(),
    }


def run(k):
    register()
    keys = sample.sample()
    gt = sample.truth(keys)
    counts = np.stack([x[1].sum(0) for x in gt.values()]).sum(0)
    data = {}
    for mode in sorted({v for group in views.CONTROL.values() for v in group}):
        high = view_scores.load(k, mode, keys, gt, sample)["raw"]
        data[mode] = (high, lower(k, mode, len(keys)))
    results = {
        "key": k,
        "plan_sha256": digest(PLAN),
        "script_sha256": digest(Path(__file__)),
        "targets": counts.tolist(),
        "columns": view_scores.GROUPS,
        "arms": {},
    }
    for arm, parts in views.CONTROL.items():
        rows = {a: [] for a in METHODS}
        for i in range(len(keys)):
            main = np.concatenate([data[v][0][i] for v in parts])
            high = main[:, :5]
            tail = np.concatenate([data[v][1][i] for v in parts])
            all_rows = np.vstack([high, tail])
            for tag, inputs, cut, limit in (
                ("capped_05", high, 0.05, True),
                ("capped_005", all_rows, 0.005, True),
                ("open_05", high, 0.05, False),
                ("open_005", all_rows, 0.005, False),
            ):
                rows[tag].append(suppress(inputs, cut, limit))
            np.testing.assert_array_equal(rows["capped_05"][-1], finish(main)[:, :5])
            for small, big in (
                ("capped_05", "capped_005"),
                ("open_05", "open_005"),
                ("capped_05", "open_05"),
                ("capped_005", "open_005"),
            ):
                u, v = rows[small][-1], rows[big][-1]
                np.testing.assert_array_equal(u, v[: len(u)])
        result = {a: score(rows[a], list(gt.values()), counts) for a in METHODS}
        for old, new in (("capped_05", "capped_005"), ("open_05", "open_005")):
            if np.any(
                np.array(result[old]["exact_ap50"])
                > np.array(result[new]["exact_ap50"]) + 1e-12
            ):
                raise ValueError(
                    "A globally lower-score tail reduced tie-aware exact AP"
                )
            for stat in ("tp_at_0.5", "fp_at_0.5"):
                if result[old][stat] != result[new][stat]:
                    raise ValueError("Lower admission changed visible detections")
        results["arms"][arm] = result
        print(
            k,
            arm,
            [result[a]["hits"][2] for a in METHODS],
            [round(100 * result[a]["ap50"][0], 3) for a in METHODS],
            flush=True,
        )
    save(sample.OUT / (k + "_tail.json"), results)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("operation", choices=("register", "run"))
    p.add_argument(
        "--keys", nargs="+", choices=list(views.SOURCE), default=["y7", "m6l"]
    )
    args = p.parse_args()
    if args.operation == "register":
        print(register())
    else:
        for key in args.keys:
            run(key)
