"""The photo grid: one NPZ per network, size and draw, holding both cut layers.

usage: run {dev|confirm} {large|small}
"""

from . import threads  # noqa: F401

import sys
import time

import numpy as np

from . import files, freeze, photos

OUT = photos.CACHE / "cells"
DRAWS = {("dev", "large"): 4, ("confirm", "small"): 20, ("confirm", "large"): 10}
SIZES = (64, 16, 256)
SPLIT = {"dev": ("dev_pool", "dev_evaluation"), "confirm": ("pool", "evaluation")}


def grid(group, size):
    cells = [(n, s) for n in SIZES for s in range(DRAWS[group, size])]
    return cells + [(1000, 0)] if group == "confirm" else cells


def file(group, size, n, draw):
    return OUT / f"{group}_{size}_{n}_{draw}.npz"


def main(group, size):
    freeze.require(group)
    todo = [c for c in grid(group, size) if not file(group, size, *c).exists()]
    if not todo:
        return
    data = photos.Photos(size, *SPLIT[group])
    pooled = photos.Pooled(data)
    layers = {"pooled": pooled, "hidden": photos.Hidden(data, pooled)}
    for n, draw in todo:
        tick = time.perf_counter()
        rows = np.random.default_rng([n, draw]).permutation(len(data.X))[:n]
        pooled.prepare(rows)
        kept = {"rows": rows}
        for name, layer in layers.items():
            for key, v in zip(("metrics", "knobs", "keep"), photos.cell(layer, rows)):
                kept[f"{name}_{key}"] = v
        files.save_arrays(file(group, size, n, draw), **kept)
        print(group, size, n, draw, round(time.perf_counter() - tick, 1), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
