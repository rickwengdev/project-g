"""Score the already frozen v2 and perform paired resampling on public images."""

import itertools
import json
from time import perf_counter

import numpy as np

from .dev import Public, pointer, reserve
from .freeze import FREEZE, lock, sha
from .public import OUT, WORK, annotations, write


def predictions(name):
    with np.load(WORK / (name + ".npz"), allow_pickle=False) as z:
        index = z["index"]
        p = z["pred"]
    assert len(index) == len(annotations()) + 1
    return [p[a:b] for a, b in itertools.pairwise(index)]


def resample(keys, arrays, wts):
    p = np.concatenate(arrays)
    if not np.isfinite(p).all() or any((np.diff(r[:, 4]) > 0).any() for r in arrays):
        raise ValueError("Order")
    metric = Public(keys, [len(x) for x in arrays])
    matched = metric.closest(p[:, :4])
    s = np.ascontiguousarray(p[:, 4], dtype="f")
    direct = metric.metrics(matched, s)
    if wts is None:
        return direct, None
    wts = np.ascontiguousarray(wts, dtype=np.uint16)
    assert wts.shape[1] == len(keys)
    result = np.empty((len(wts), 6), "d")
    metric.lib.bootstrap.restype = None
    metric.lib.bootstrap(
        len(keys),
        len(wts),
        pointer(metric.begin),
        pointer(metric.offset),
        pointer(s),
        pointer(matched[0]),
        pointer(matched[1]),
        pointer(metric.mask),
        pointer(wts),
        pointer(result),
    )
    result *= 100
    np.testing.assert_allclose(result[0], direct, atol=1e-10, rtol=1e-10)
    return direct, result[1:]


def bootstrap_weights(keys, mode, n):
    rng = np.random.default_rng(67241)
    if mode == "image":
        idx = np.arange(len(keys))
    else:
        _, idx = np.unique([k.split("/")[0] for k in keys], return_inverse=True)
    m = int(idx.max() + 1)
    draws = rng.multinomial(m, np.ones(m) / m, n).astype(np.uint16)
    unit = np.ones(len(keys), dtype=np.uint16)
    return np.vstack([unit, draws[:, idx]])


def summarize(y):
    return {
        "low": np.quantile(y, 0.025, axis=0).tolist(),
        "high": np.quantile(y, 0.975, axis=0).tolist(),
        "median": np.median(y, axis=0).tolist(),
        "frac_nonpositive": np.mean(y <= 0, axis=0).tolist(),
    }


def run(n=2000):
    lock()
    names = list(annotations())
    banks = {name: predictions(name) for name in ("dynamic", "v1", "v2")}
    report = {
        "scope": "Public WIDER validation. Calibration and internal verification only, not independent blind data.",
        "protocol_sha256": sha(FREEZE),
        "columns": [
            "ap50_easy",
            "ap50_medium",
            "ap50_hard",
            "ap75_easy",
            "ap75_medium",
            "ap75_hard",
        ],
        "paired_replicates": n,
        "seed": 67241,
        "score_normalization": "Global min/max recomputed within each sample",
        "sets": {},
    }
    counts = np.array([reserve(k) for k in names])
    for k, choose in [
        ("tuning", ~counts),
        ("verification", counts),
        ("all", np.ones(len(names), bool)),
    ]:
        keys = [name for name, active in zip(names, choose, strict=True) if active]
        arrays = {
            arm: [rows[i] for i in np.flatnonzero(choose)]
            for arm, rows in banks.items()
        }
        gt = annotations()
        row = {
            "images": len(keys),
            "targets": sum(gt[key][1].sum(0) for key in keys).tolist(),
            "metrics": {},
        }
        report["sets"][k] = row
        for name, values in arrays.items():
            ap, _ = resample(keys, values, None)
            if k == "all":
                ref = json.loads((OUT / (name + "_public.json")).read_text())["metrics"]
                expect = (
                    np.r_[list(ref["ap50"].values()), list(ref["ap75"].values())] * 100
                )
                np.testing.assert_allclose(ap, expect, rtol=1.0e-10, atol=1.0e-10)
            row["metrics"][name] = ap.tolist()
            print(k, name, np.round(ap, 4), flush=True)
        delta = np.subtract(row["metrics"]["v2"], row["metrics"]["dynamic"])
        row["v2_minus_dynamic_pp"] = delta.tolist()
        print(k, "delta", np.round(delta, 4), flush=True)
    write(OUT / "verification.json", report)
    for k, choose in [("verification", counts), ("all", np.ones(len(names), bool))]:
        keys = [name for name, active in zip(names, choose, strict=True) if active]
        row = report["sets"][k]
        for mode in ("image", "event"):
            begin = perf_counter()
            wts = bootstrap_weights(keys, mode, n)
            paired = []
            for name in ("v2", "dynamic"):
                arr = [banks[name][i] for i in np.flatnonzero(choose)]
                _, values = resample(keys, arr, wts)
                paired.append(values)
            interval = summarize(paired[0] - paired[1])
            row[mode + "_bootstrap_delta_pp"] = interval
            write(OUT / "verification.json", report)
            print(
                k,
                mode,
                np.round(interval["low"], 3),
                np.round(interval["high"], 3),
                round(perf_counter() - begin, 1),
                flush=True,
            )


if __name__ == "__main__":
    run()
