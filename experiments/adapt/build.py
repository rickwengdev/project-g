"""Lock exact candidate graphs, folds, operations and label-free readouts before scoring."""

import json
import sys

import numpy as np
import onnx

from experiments.budget.study import inspect
from experiments.l4.build import audit
from experiments.l4.common import ZERO, development, save
from experiments.l4.registry import family
from experiments.robust.data import digest

from . import panels
from .core import (
    BASE,
    DIRECT,
    EXTRA,
    FILES,
    HERE,
    LOCK,
    ORIGINAL,
    OUT,
    ROOT,
    SHA,
    capture,
    compile_one,
    fold,
    library,
    replay,
    target,
    variants,
)


def check(k, bank, batch):
    src = FILES[k]
    m = onnx.load(src, load_external_data=False)
    ops, detail = variants(k, m, bank)
    old = inspect(src)
    if k == EXTRA and old["sha256"] != SHA:
        raise ValueError("Extra checkpoint changed")
    entry = {
        "family": family(k),
        "original": k in ORIGINAL,
        "before": old,
        "parameters": {n: x.tolist() for n, x in ops.items()},
        "sources": bank["keys"],
        "analysis": detail,
    }
    if any(family(name) == entry["family"] for name in bank["keys"]):
        raise ValueError("Cross-fold leakage")
    probe = capture(k, True)
    inputs = [probe(image) for image in batch]
    for label in DIRECT:
        t = ops[label]
        file = target(k, label)
        compile_one(k, t, file)
        modified = audit(src, file)
        new = inspect(file)
        for metric in [
            "total_mac",
            "conv_mac",
            "matmul_mac",
            "nodes",
            "conv",
            "matmul",
        ]:
            if new[metric] != old[metric]:
                raise ValueError((k, label, metric))
        net = capture(k, True, file)
        peak = np.zeros(2)
        count = unmatched = 0
        for x, im in zip(inputs, batch, strict=True):
            actual = replay(k, net(im), ZERO)
            expected = replay(k, x, t)
            if len(actual) != len(expected):
                unmatched += 1
            elif len(actual):
                gap = np.abs(actual - expected)
                peak = np.maximum(peak, [gap[:, :4].max(), gap[:, 4].max()])
                count += len(actual)
        if unmatched > 2 or count == 0 or peak[0] > 0.1 or peak[1] > 0.0005:
            raise ValueError((k, label, unmatched, count, peak))
        entry[label] = {
            "changed": modified,
            "cost": new,
            "checked": count,
            "different_counts": unmatched,
            "max_box_error": peak[0],
            "max_score_error": peak[1],
        }
        del net
    save(ROOT / "prep" / f"{k}.json", entry)
    print(k, old["total_mac"], count, peak, flush=True)


def sources():
    paths = [
        HERE / (n + ".py")
        for n in [
            "core",
            "rules",
            "learn",
            "prior",
            "project",
            "panels",
            "build",
            "capture",
            "evaluate",
        ]
    ]
    paths += [
        HERE / "protocol.json",
        OUT / "training.json",
        OUT / "source_stats.json",
        OUT / "bank.json",
        panels.LOCK,
    ]
    paths += [
        HERE.parent / "l4" / (f + ".py")
        for f in (
            "anchors",
            "distance",
            "distribution",
            "exponential",
            "common",
            "evaluate",
            "registry",
            "recipes",
            "convert",
        )
    ]
    paths += [
        HERE.parent / "direction/verify_results.py",
        HERE.parent / "frontier/wider_ap.py",
        BASE / "reports/l4/training.json",
        BASE / "engine.py",
        BASE / "silicon.py",
        BASE / "kernels.cpp",
    ]
    return {str(f.relative_to(BASE)): digest(f) for f in paths}


def seal():
    if LOCK.exists() or (OUT / "blind.json").exists():
        raise FileExistsError(LOCK)
    entries = {}
    for k, p in FILES.items():
        v = json.loads((ROOT / "prep" / f"{k}.json").read_text())
        if digest(p) != v["before"]["sha256"] or any(
            digest(target(k, a)) != v[a]["cost"]["sha256"] for a in DIRECT
        ):
            raise ValueError("Wrong model")
        entries[k] = v
    if any(len(panels.table(s)) != 256 for s in panels.SPLITS):
        raise ValueError("Incomplete panels")
    save(LOCK, {"version": 1, "models": entries, "files": sources()})
    print("Frozen", digest(LOCK), flush=True)


def verify():
    state = json.loads(LOCK.read_text())
    if state["files"] != sources() or set(state["models"]) != set(FILES):
        raise ValueError("Frozen study changed")
    return state


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal()
    else:
        if LOCK.exists():
            raise RuntimeError("Frozen")
        data = library()
        save(OUT / "bank.json", data)
        batch = [im for _, _, im, _ in development("dev", 4)]
        for k in sys.argv[2:] or [EXTRA, *sorted(set(FILES) - {EXTRA})]:
            check(k, fold(family(k), data), batch)
