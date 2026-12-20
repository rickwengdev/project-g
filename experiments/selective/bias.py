"""Predeclared forecast and refusal diagnostics for fixed original box matches.

Do not substitute this analysis for measured AP: the matches, selected IDs and
candidate ordering are fixed to the original model. No label feeds the compiler.
"""

import sys
from collections import defaultdict
from time import sleep

import numpy as np

from experiments.l4.common import finish

from . import capture
from .build import verify
from .cohorts import panels
from .common import OUT, ROOT, digest, save
from .decision import LOCK, METHODS
from .models import FILES, replay
from .score import CONTROL

MIN_N = 12
ARMS = [
    "base",
    "raw_cert",
    "cert",
    "field_raw",
    "field",
    "real_raw",
    "real",
    "both_agree",
    "flipped_field",
]


def rows_for_model(k, s, gt, state):
    raw, _, _ = capture.read(k, s)
    records = defaultdict(list)
    for name, x in raw.items():
        z = replay(k, x)
        if not len(z):
            continue
        marked = z.copy()
        marked[:, 5] = np.arange(len(marked))
        selected = finish(marked)
        ids = selected[selected[:, 4] >= 0.5, 5].astype(int)
        boxes, valid = gt[name]
        if not len(ids) or not len(boxes):
            continue
        p = z[ids].astype("d")
        valid_shape = (p[:, 2:4] >= 1).all(1)
        p = p[valid_shape]
        ids = ids[valid_shape]
        if not len(p):
            continue
        lo = np.maximum(p[:, None, :2], boxes[None, :, :2])
        hi = (
            np.minimum(
                (p[:, :2] + p[:, 2:4])[:, None, :],
                (boxes[:, :2] + boxes[:, 2:4])[None, :, :],
            )
            + 1
        )
        inter = (hi - lo).clip(0).prod(2)
        iou = inter / (
            (p[:, 2:4] + 1).prod(1)[:, None]
            + (boxes[:, 2:4] + 1).prod(1)[None, :]
            - inter
        ).clip(1.0e-8)
        j = iou.argmax(1)
        use = valid[j] & (iou.max(1) >= 0.4)
        if not use.any():
            continue
        p, ids, true = p[use], ids[use], boxes[j[use]]

        def motion(a, p=p):
            change = 0.5 * (a[:, 2:4] - p[:, 2:4])
            return np.column_stack(
                [((a[:, :2] - p[:, :2]) + change) / p[:, 2:4], change / p[:, 2:4]]
            )

        y = motion(true)
        records["level"].append(p[:, 5].astype(int))
        records["label"].append(y)
        for a in ARMS:
            t = np.asarray(state["theta"][a])
            moved = replay(k, x, t)
            if not np.array_equal(moved[:, 4:], z[:, 4:]):
                raise ValueError(f"Geometry correspondence changed for {k}/{a}")
            records[a].append(motion(moved[ids]))
    if not records:
        return []
    tab = {a: np.concatenate(rows) for a, rows in records.items()}
    out = []
    for level in range(3):
        keep = tab["level"] == level
        n = int(keep.sum())
        if not n:
            continue
        for axis in [0, 1]:
            observed = tab["label"][keep][:, [axis, 2 + axis]]
            item = {
                "key": k,
                "stride": 8 << level,
                "axis": "xy"[axis],
                "n": n,
                "truth": float(observed[:, 0].mean()),
                "reliable_count": n >= MIN_N,
            }
            for a in ARMS:
                imposed = tab[a][keep][:, [axis, 2 + axis]]
                net = 2 * observed * imposed - imposed**2
                item[a] = {
                    "proposal": float(imposed[:, 0].mean()),
                    "accepted": bool(
                        np.any(np.asarray(state["theta"][a])[level, [axis, 2 + axis]])
                    ),
                    "risk_reduction": float(net.sum(1).mean()),
                }
            out.append(item)
    return out


def summary(cells, arm):
    y = np.array([c["truth"] for c in cells])
    step = np.array([c[arm]["proposal"] for c in cells])
    take = np.array([c[arm]["accepted"] for c in cells], bool)
    gain = np.array([c[arm]["risk_reduction"] for c in cells])
    group = np.array([str(c["stride"]) + c["axis"] for c in cells])

    def residual(z):
        rm = z.copy()
        for g in sorted(set(group)):
            rm[group == g] -= np.mean(z[group == g])
        return rm

    def r2(a, b):
        return (
            float(1 - np.sum((a - b) ** 2) / np.sum(a**2))
            if np.sum(a**2) > 1.0e-15
            else None
        )

    r = {
        "cells": len(cells),
        "active": int(take.sum()),
        "correct_sign": int(((step * y > 0) & take).sum()),
        "smaller_reference_error": int(((gain > 0) & take).sum()),
        "rmse_pct": float(100 * np.sqrt(np.mean((step - y) ** 2))),
        "bias_r2_zero": r2(y, step),
        "relative_r2": r2(residual(y), residual(step)),
        "mean_fixed_pair_edge_gain": float(np.mean(gain)),
        "active_mean_edge_gain": float(gain[take].mean()) if take.any() else None,
    }
    if arm in METHODS:
        raw = CONTROL[arm]
        reject = np.array(
            [c[raw]["accepted"] and not c[arm]["accepted"] for c in cells]
        )
        original = np.array([c[raw]["risk_reduction"] for c in cells])
        r.update(
            rejected_nonzero=int(reject.sum()),
            avoided_harm=int(((original < 0) & reject).sum()),
            foregone_gain=int(((original > 0) & reject).sum()),
            risk_gain_vs_ungated=float(np.mean(gain - original)),
        )
    return r


def run(wait):
    state = verify()
    gt = {s: panels.ground_truth(s) for s in panels.SPLITS}
    todo = {(k, s) for k in FILES for s in gt}
    results = {s: [] for s in gt}
    while todo:
        ready = [
            (k, s)
            for k, s in sorted(todo)
            if capture.dest(k, s).with_suffix(".ok").exists()
        ]
        if not ready:
            if not wait:
                raise FileNotFoundError(todo)
            sleep(8)
            continue
        for k, s in ready:
            f = ROOT / "bias" / f"{k}_{s}.json"
            tag = digest(LOCK) + digest(capture.dest(k, s))
            if not f.exists():
                save(
                    f,
                    {
                        "source": tag,
                        "items": rows_for_model(k, s, gt[s], state["models"][k]),
                    },
                )
            import json

            item = json.loads(f.read_text())
            if item["source"] != tag:
                raise ValueError(f)
            results[s] += item["items"]
            todo.remove((k, s))
            print(k, s, len(todo), flush=True)
    report = {}
    for s, rows in results.items():
        cells = [
            r for r in rows if r["key"] in state["eligible"] and r["reliable_count"]
        ]
        report[s] = {
            "cells": sorted(rows, key=lambda r: (r["key"], r["stride"], r["axis"])),
            "eligible": {a: summary(cells, a) for a in ARMS},
        }
    save(
        OUT / "bias.json", {"lock": digest(LOCK), "min_pairs": MIN_N, "panels": report}
    )


if __name__ == "__main__":
    run("--wait" in sys.argv)
