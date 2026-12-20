"""Public WIDER validation development only. No test or blind cohorts."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from experiments.frontier.wider_ap import annotations, evaluate

from ..explore import warm

BASE = Path(__file__).resolve().parents[3]
OUT = BASE / "reports/selective/consensus"
WORK = BASE / "data/selective/consensus"
V1_HASH = "fc4a988abcd67529fe05f5c13573a4309587702bed887a777c3a36b1bce07ecd"
CACHE = WORK / "quartet.npz"


def write(path, row):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load_rows():
    WORK.mkdir(parents=True, exist_ok=True)
    keys = list(annotations())
    if not CACHE.exists():
        names = warm.VIEWS["quartet"]
        if names != ["y7", "high", "wide", "tiny"]:
            raise ValueError("Unexpected development views")
        shape = warm.shapes()
        src = {tag: warm.read(tag) for tag in names}
        arrays = [warm.bank(src, names, k, shape[k]) for k in keys]
        tmp = WORK / "quartet.tmp"
        with tmp.open("wb") as stream:
            np.savez(
                stream,
                keys=keys,
                wh=np.asarray([shape[k] for k in keys]),
                index=np.cumsum([0, *map(len, arrays)]),
                rows=np.concatenate(arrays),
            )
        tmp.replace(CACHE)
    with np.load(CACHE, allow_pickle=False) as file:
        if file["keys"].tolist() != keys:
            raise ValueError("Development index changed")
        rows = file["rows"]
        idx = file["index"]
        sizes = file["wh"]
    return {
        k: (rows[idx[i] : idx[i + 1]], int(w), int(h))
        for i, (k, (w, h)) in enumerate(zip(keys, sizes, strict=True))
    }


def metrics(results, elapsed):
    return {
        "ap50": evaluate(results),
        "ap75": evaluate(results, min_iou=0.75),
        "fusion_seconds": elapsed,
        "n": sum(map(len, results.values())),
        "n_above_cap": sum(len(r) > 750 for r in results.values()),
    }


def show(arm, entry):
    print(
        arm,
        *[
            "/".join(f"{100 * v:.4f}" for v in entry[k].values())
            for k in ("ap50", "ap75")
        ],
        entry["n"],
        round(entry["fusion_seconds"], 3),
        flush=True,
    )


def compare(arms):
    from . import fusion

    data = load_rows()
    raw = json.loads((warm.REPORT / "warm_dynamic.json").read_text())
    ref = raw["quartet_dynamic"]
    show("quartet_dynamic", ref)
    if hashlib.sha256(Path(fusion.__file__).read_bytes()).hexdigest() != V1_HASH:
        raise ValueError("Version one changed")
    for arm in arms:
        if arm == "v1":
            fn = fusion.fuse
        elif arm == "dynamic":
            fn = warm.pool.dynamic
        elif arm == "v2":
            from .improved import fuse

            fn = fuse
        else:
            raise KeyError(arm)
        start = time.perf_counter()
        arrays = {k: fn(*entry) for k, entry in data.items()}
        elapsed = time.perf_counter() - start
        result = metrics(arrays, elapsed)
        show(arm, result)
        row = {
            "scope": "Public WIDER validation development. Not a blind assessment.",
            "views": warm.VIEWS["quartet"],
            "images": len(data),
            "proposals": sum(len(q[0]) for q in data.values()),
            "source_sha256": hashlib.sha256(
                Path(fn.__code__.co_filename).read_bytes()
            ).hexdigest(),
            "v1_sha256": V1_HASH,
            "reference": ref,
            "metrics": result,
            "delta_pp": {
                task: {k: (v - ref[task][k]) * 100 for k, v in result[task].items()}
                for task in ("ap50", "ap75")
            },
        }
        if result["n_above_cap"]:
            row["capped"] = metrics({k: r[:750] for k, r in arrays.items()}, elapsed)
            show(arm + "_cap", row["capped"])
        write(OUT / (arm + "_public.json"), row)
        with (WORK / (arm + ".npz")).open("wb") as stream:
            np.savez(
                stream,
                index=np.cumsum([0, *map(len, arrays.values())]),
                pred=np.concatenate(list(arrays.values())),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arms", nargs="+")
    compare(p.parse_args().arms)
