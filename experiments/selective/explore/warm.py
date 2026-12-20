"""Warm-start exploration from archived public-development predictions only."""

import sys
from io import BytesIO
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image

from experiments.frontier.wider_ap import annotations, cached, evaluate
from experiments.single.dataset import VAL

from ..common import BASE, OUT, ROOT, save
from . import pool

WORK = ROOT / "explore"
REPORT = OUT / "explore"
SOURCES = {
    "y7": ("y7", 640),
    "prior": ("y7", 640),
    "high": ("scrfd10", 1280),
    "tiny": ("scrfd05", 1920),
    "wide": ("scrfd34", 640),
    "yv2": ("yv2", 640),
}
VIEWS = {
    "pair": ["y7", "high"],
    "triple": ["y7", "high", "tiny"],
    "quartet": ["y7", "high", "wide", "tiny"],
    "same": ["y7", "wide"],
    "prior": ["prior", "high"],
    "uncertain": ["yv2", "high"],
    "original": ["wide", "high"],
}


def shapes():
    with ZipFile(VAL) as z:
        return {
            k: Image.open(BytesIO(z.read("WIDER_val/images/" + k))).size
            for k in annotations()
        }


def read(a):
    if a in ("y7", "prior"):
        suffix = "adapt" if a == "prior" else "base"
        with np.load(BASE / f"data/adapt/public_y7_{suffix}.npz") as z:
            return dict(z)
    if a == "yv2":
        from ..external import load

        return load("yv2", "wider")["base"]
    k, n = SOURCES[a]
    return cached(f"{k}_{n}")


def bank(src, names, key, wh):
    w, h = wh
    return np.vstack(
        [
            pool.annotate(
                src[a][key],
                j,
                pool.MODEL_IDS[SOURCES[a][0]],
                0,
                SOURCES[a][1] / max(wh),
                [0, 0, w, h],
            )
            for j, a in enumerate(names)
        ]
    )


def run(groups, arms):
    shape = shapes()
    src = {k: read(k) for k in sorted({a for group in groups for a in VIEWS[group]})}
    output = {}
    for k, z in src.items():
        ap = evaluate(z)
        output[k] = {"ap50": ap, "ap75": evaluate(z, min_iou=0.75)}
        print("single", k, [round(v * 100, 3) for v in ap.values()], flush=True)
    for group in groups:
        names = VIEWS[group]
        arrays = {k: bank(src, names, k, wh) for k, wh in shape.items()}
        for arm in arms:
            t0 = perf_counter()
            results = {k: pool.predict(arrays[k], *wh, arm) for k, wh in shape.items()}
            secs = perf_counter() - t0
            ap = evaluate(results)
            strict = evaluate(results, min_iou=0.75)
            output[group + "_" + arm] = {
                "ap50": ap,
                "ap75": strict,
                "views": names,
                "fusion_seconds": secs,
                "n": sum(map(len, results.values())),
            }
            print(
                group,
                arm,
                [round(v * 100, 3) for v in ap.values()],
                [round(v * 100, 2) for v in strict.values()],
                round(secs, 1),
                flush=True,
            )
            file = WORK / f"warm_{group}_{arm}.npz"
            with file.open("wb") as stream:
                np.savez_compressed(
                    stream,
                    counts=list(map(len, results.values())),
                    pred=np.concatenate(list(results.values())),
                )
            save(REPORT / ("warm_" + arms[0] + ".json"), output)
            del results
    return output


if __name__ == "__main__":
    run(sys.argv[1].split(","), sys.argv[2:])
