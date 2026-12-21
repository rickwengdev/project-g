"""Supplement the DFL *ablation* cache. Primary candidates always use locked archive data."""

import json
import sys
from time import sleep

import numpy as np

from experiments.l4.common import finish

from ..common import digest, save
from ..transport import law, shift
from . import aligned, panels, run
from . import diagnostic as diag
from . import statistics as st


def attach(k, s, e):
    six, rates, physical = run.predictions(k, s, e)
    diag_rows = diag.read(k, s)
    # For YOLO12-L, the historical auxiliary implementation combines two
    # subtractions. Require a new single-forward reproduction of BOTH original
    # arrays before using any extra logits. Keep all six deployment columns.
    if k == aligned.K:
        if set(six) != set(diag_rows) or not aligned.checked(s):
            raise ValueError(("Missing joint replay evidence", k, s))
        if any(not np.array_equal(six[i][:, 2:], diag_rows[i][:, 2:6]) for i in six):
            raise ValueError("Auxiliary membership mismatch")
        diag_rows = {i: np.column_stack((six[i], diag_rows[i][:, 6:])) for i in six}
    # The merged pre-NMS p/score/level columns must be bit-identical.
    if set(six) != set(diag_rows) or any(
        not np.array_equal(six[i], diag_rows[i][:, :6]) for i in six
    ):
        raise ValueError(("Auxiliary logits not aligned bit-for-bit", k, s))
    return diag_rows, rates, physical


def evaluate(k, s, e, gt, w):
    f = run.WORK / "metric" / f"{k}_{s}.npz"
    h = digest(run.file(k, s))
    if run.complete(f, h):
        return run.evaluate(k, s, e, gt, w)
    raw, rates, pred = attach(k, s, e)
    refused = {a: e[a]["abstain"] for a in st.METHODS}
    memo = {}

    def replay(b, legacy=False):
        if not b.any():
            return pred["base"]
        key = legacy, b.tobytes()
        if key not in memo:
            memo[key] = {
                i: finish(
                    shift.replay(k, x, b) if legacy else law.replay(k, x, rates[i], b)
                )[:, :5]
                for i, x in raw.items()
            }
        return memo[key]

    for a, b in run.controls(k).items():
        pred[a] = replay(b)
    tab, samples = st.pair(pred, gt, w, refused)
    for a in run.ARMS:
        if a == "base":
            test = {i: finish(shift.replay(k, x))[:, :5] for i, x in raw.items()}
        else:
            legacy = a in run.decision.METHODS
            test = replay(np.asarray(e[a]["theta" if legacy else "coeff"], "d"), legacy)
        gap = float(100.0 * (st.measure(test, gt)[0] - tab[a]["ap50"]))
        tab[a]["replay_gap_pp"] = gap
        if (a == "base" or refused[a]) and abs(gap) > 1.0e-8:
            raise ValueError("Baseline mismatch")
    run.store(f, {"tab": json.dumps(tab, allow_nan=False), **samples}, h)
    print(
        "scored", k, s, [round(tab[a]["delta_pp"], 4) for a in st.METHODS], flush=True
    )
    return tab, samples


def main(wait):
    data = run.opened()
    todo = {(k, s) for k in data["models"] for s in st.SPLITS}
    gt = {s: panels.ground_truth(s) for s in st.SPLITS}
    draws = {s: st.weights(len(gt[s]), st.SEED + i) for i, s in enumerate(st.SPLITS)}
    records = {}
    while todo:
        ready = [
            (k, s)
            for k, s in sorted(todo)
            if run.complete(run.file(k, s))
            and (k not in diag.DFL or run.complete(diag.path(k, s), diag.token(k, s)))
        ]
        if not ready:
            if not wait:
                raise FileNotFoundError(sorted(todo))
            sleep(10)
            continue
        for k, s in ready:
            draws[s].flags.writeable = False
            if k in diag.DFL:
                table, _ = evaluate(k, s, data["models"][k], gt[s], draws[s])
                raw, _rates, physical = attach(k, s, data["models"][k])
                # Separately recompute primary point scores from the *unaugmented*
                # physical archive. No DFL logits enter this comparison.
                gaps = {
                    a: float(abs(st.measure(physical[a], gt[s])[0] - table[a]["ap50"]))
                    for a in run.ARMS
                }
                if max(gaps.values()) > 1.0e-10:
                    raise ArithmeticError("Primary score changed")
                records[f"{k}_{s}"] = {
                    "same_decoded_columns": True,
                    "frames": len(raw),
                    "coordinate_policy": "paired_exact_reconstruction"
                    if k == aligned.K
                    else "identical",
                    "proof": digest(aligned.ROOT / (s + ".json"))
                    if k == aligned.K
                    else None,
                    "rows": sum(map(len, raw.values())),
                    "primary_gap": max(gaps.values()),
                    "archive": digest(run.file(k, s)),
                    "diagnostic": digest(diag.path(k, s)),
                }
            else:
                run.evaluate(k, s, data["models"][k], gt[s], draws[s])
            todo.remove((k, s))
    save(
        run.REPORT / "diagnostic.json",
        {
            "lock": digest(panels.GATE),
            "code": digest(__file__),
            "probe_code": digest(diag.__file__),
            "reason": "Physical DFL output records have six columns. Supplemental 64 logits per row were needed only by secondary ablations and replay parity.",
            "expected": len(diag.DFL) * len(st.SPLITS),
            "records": records,
        },
    )
    run.score(data, False)


if __name__ == "__main__":
    main("--wait" in sys.argv)
