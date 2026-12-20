"""Compare native ablations on the tuning partition of public validation."""

from time import perf_counter

import numpy as np

from .dev import Public, reserve
from .improved import DEFAULTS, library, solve, source_hash
from .public import OUT, WORK, load_rows, write


def evaluate(evaluator, arrays):
    p = np.concatenate(arrays)
    return evaluator.metrics(evaluator.closest(p[:, :4]), p[:, 4])


def compare():
    library()
    rows = load_rows()
    keys = [k for k in rows if not reserve(k)]
    compact = [rows[k] for k in keys]
    baseline = np.load(WORK / "dynamic.npz")
    ix = baseline["index"]
    p = baseline["pred"]
    ref = [p[ix[n] : ix[n + 1]] for n, k in enumerate(rows) if not reserve(k)]
    ap = evaluate(Public(keys, [len(x) for x in ref]), ref)
    print("reference", np.round(ap, 5), flush=True)
    report = {
        "scope": "Public development tuning subset",
        "n": len(keys),
        "dynamic": ap.tolist(),
        "source": source_hash(),
        "settings": DEFAULTS.tolist(),
        "ablations": {},
    }
    for disabled in [
        (),
        ("x",),
        ("y",),
        ("size",),
        ("x", "y", "size"),
        ("context",),
        ("extent_prior",),
        ("ranking",),
        ("precision",),
        ("resize",),
    ]:
        start = perf_counter()
        a = [solve(*x, disable=disabled) for x in compact]
        cost = perf_counter() - start
        current = evaluate(Public(keys, [len(x) for x in a]), a)
        label = "without_" + "_".join(disabled) if disabled else "all"
        print(
            label,
            np.round(current, 4),
            np.round(current - ap, 4),
            round(cost, 4),
            flush=True,
        )
        report["ablations"][label] = {
            "ap": current.tolist(),
            "delta_pp": (current - ap).tolist(),
            "seconds": cost,
        }
    write(OUT / "dev_ablations.json", report)


if __name__ == "__main__":
    compare()
