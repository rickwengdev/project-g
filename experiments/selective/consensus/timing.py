"""Alternating-order, output-checked timings on cached public candidates."""

import platform
from time import perf_counter_ns

import numpy as np

from .freeze import lock
from .improved import fuse, library
from .public import OUT, load_rows, warm, write
from .verification import predictions


def quantiles(x):
    return {str(q): float(np.percentile(x, q)) for q in (5, 25, 50, 75, 95, 99)}


def run():
    lock()
    library()
    data = list(load_rows().values())
    fns = {"dynamic": warm.pool.dynamic, "v2": fuse}
    refs = {method: predictions(method) for method in fns}
    rng = np.random.default_rng(4718)
    for fn in fns.values():
        for row in data[:48]:
            fn(*row)
    records = {k: [] for k in fns}
    for trial in range(6):
        order = rng.permutation(len(data))
        for name in tuple(fns) if trial % 2 == 0 else tuple(reversed(fns)):
            fn = fns[name]
            costs = np.empty(len(data), "d")
            for i in order:
                a, w, h = data[i]
                start = perf_counter_ns()
                out = fn(a, w, h)
                costs[i] = perf_counter_ns() - start
                if not np.array_equal(out, refs[name][i]):
                    raise ValueError("Timing output drift")
            row = {
                "total_seconds": float(costs.sum() / 1e9),
                "per_image_ms": quantiles(costs / 1e6),
            }
            print(trial, name, round(row["total_seconds"], 3), flush=True)
            records[name].append(row)
    medians = {
        k: float(np.median([r["total_seconds"] for r in rounds]))
        for k, rounds in records.items()
    }
    report = {
        "scope": "Fusion only, pre-existing public proposals. Excludes training, image decode, detector inference and first native build.",
        "images": len(data),
        "input_rows": sum(len(a) for a, w, h in data),
        "host": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "order": "Six shuffled passes (seed 4718), alternating which solver runs first. Warm each on first 48 images. Verify exact output after the timer for every invocation.",
        "median_seconds": medians,
        "speedup": medians["dynamic"] / medians["v2"],
        "runs": records,
    }
    write(OUT / "timing.json", report)
    print(medians, report["speedup"])


if __name__ == "__main__":
    run()
