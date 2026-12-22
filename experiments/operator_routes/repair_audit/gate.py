"""First gate: retrain the 144 networks and reproduce the recorded arms on the clean view."""

import os
import sys
import time

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")

import numpy as np

from experiments.universal_delta import bench, robust
from experiments.universal_delta.common import read

from . import cells, score

ARMS = {"D1": "naive", "D3": "ols", "D6": "mean", "D7": "subset_joint"}


def run(task, seed, kind):
    name = cells.name(task, seed, kind)
    done = cells.CACHE / "gate" / f"{name}.json"
    if done.exists():
        return
    start = time.perf_counter()
    x, y, xt, yt = cells.arrays(task)
    net = cells.network(task, seed, kind, x, y)
    old = read(cells.RECORDED / f"{name}.json")["layers"]
    record, stored = {}, {}
    for layer in bench.LAYERS:
        keep, weights, _ = robust.weights(net, layer, cells.calibration(x, seed), seed)
        arms = {"D0": None, **{a: (weights[w], None) for a, w in ARMS.items()}}
        rows = score.compare(net, layer, score.features(net, layer, xt), yt, keep, arms)
        record[layer] = {"same_keep": keep.tolist() == old[layer]["fit"]["keep"], "arms": {}}
        for arm, recorded in {"D0": "original", **ARMS}.items():
            past = old[layer]["views"]["clean"][recorded]
            record[layer]["arms"][arm] = {
                "correct": int(rows[arm][:, 0].sum()),
                "recorded_correct": round(past["accuracy"] * len(yt) / 100),
                "logit_sse": float(rows[arm][:, 3].sum()),
                "recorded_logit_sse": past["logit_sse"],
            }
        stored[f"{layer}_keep"] = keep
        stored.update({f"{layer}_{a}": weights[w].numpy() for a, w in ARMS.items()})
    (cells.CACHE / "recorded_arms").mkdir(parents=True, exist_ok=True)
    np.savez(cells.CACHE / "recorded_arms" / f"{name}.npz", **stored)
    cells.write(done, record)
    print(name, round(time.perf_counter() - start, 1), flush=True)


def summary():
    keep, gaps, errors = [], [], []
    for cell in cells.confirm_cells():
        for layer in read(cells.CACHE / "gate" / f"{cells.name(*cell)}.json").values():
            keep.append(layer["same_keep"])
            for v in layer["arms"].values():
                gaps.append(abs(v["correct"] - v["recorded_correct"]))
                errors.append(abs(v["logit_sse"] - v["recorded_logit_sse"])
                              / max(v["recorded_logit_sse"], 1.0e-12))
    result = {"cuts": len(keep), "same_kept_channels": int(sum(keep)), "comparisons": len(gaps),
              "max_test_case_gap": max(gaps), "exact": int(sum(g == 0 for g in gaps)),
              "max_relative_logit_sse_gap": max(errors), "passed": max(gaps) <= 1 and all(keep)}
    cells.write(cells.OUT / "gate.json", result)
    print(result)


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary()
    else:
        part, parts = map(int, sys.argv[1:])
        for i, cell in enumerate(cells.confirm_cells()):
            if (i + i // 2) % parts == part:
                run(*cell)
