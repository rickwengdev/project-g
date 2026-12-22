"""Run every arm on development or confirmation cells.

dev I N       all arms on the 12 development tasks, with several teacher-matching optimisers
freeze        write freeze.json (plan hash, script hashes, choices) before any confirmation run
confirm I N   all arms on the 144 recorded networks, once per cell
"""

import os
import sys
import time

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")

import numpy as np
import torch

from experiments.universal_delta import bench, projection as proj, robust
from experiments.universal_delta.common import digest, read

from . import cells, fits, score, teacher

STRENGTHS = [10.0**k for k in range(-8, 2)]
FREEZE = cells.OUT / "freeze.json"
OPTIMISERS = {
    "lbfgs_white": {"method": "lbfgs", "rate": 1.0, "whiten": True, "rounds": 60, "inner": 5, "patience": 8},
    "lbfgs_raw": {"method": "lbfgs", "rate": 1.0, "whiten": False, "rounds": 60, "inner": 5, "patience": 8},
    "adam_white_003": {"method": "adam", "rate": 0.003, "whiten": True, "rounds": 100, "inner": 10, "patience": 10},
    "adam_white_01": {"method": "adam", "rate": 0.01, "whiten": True, "rounds": 100, "inner": 10, "patience": 10},
    "adam_white_03": {"method": "adam", "rate": 0.03, "whiten": True, "rounds": 100, "inner": 10, "patience": 10},
    "adam_raw_003": {"method": "adam", "rate": 0.003, "whiten": False, "rounds": 100, "inner": 10, "patience": 10},
}


def recorded(net, layer, inputs, task, seed, kind):
    """Kept channels and the arms D1, D3, D6, D7, from the gate or recomputed on development tasks."""
    path = cells.CACHE / "recorded_arms" / f"{cells.name(task, seed, kind)}.npz"
    names = {"D1": "naive", "D3": "ols", "D6": "mean", "D7": "subset_joint"}
    if path.exists():
        with np.load(path) as z:
            keep, arms = z[f"{layer}_keep"], {a: torch.from_numpy(z[f"{layer}_{a}"]) for a in names}
    else:
        keep, weights, _ = robust.weights(net, layer, inputs, seed)
        arms = {a: weights[w] for a, w in names.items()}
    return keep, {a: (w, None) for a, w in arms.items()}


def closed_form(c):
    """D2, D4, D5, D8 to D12 in float32, with the chosen ridge strength and steps."""
    base, shift = fits.ols(c)
    moved, steps = fits.guarded(c, base, shift)
    s = fits.sensitivity(c)
    half = 0.5 + 0.5 * s
    ridge, log = fits.ridge(c, STRENGTHS)
    arms = {"D2": fits.bias_only(c), "D4": (base, shift), "D5": ridge,
            "D8": moved["mean"], "D9": moved["subset_joint"],
            "D10": fits.ols(c, True, half), "D11": fits.ols(c, False, half),
            "D12": fits.ols(c, True, fits.shuffled(c, half))}
    return ({a: fits.single(*r) for a, r in arms.items()},
            {"ridge": log, "steps": steps, "sensitivity_cv": float(s.std())})


def ceilings(c, view, start, halves, optimisers):
    """E1 on the clean test inputs, E2 on the calibration inputs, E3 on each half of the clean test inputs."""
    gone = np.setdiff1d(np.arange(len(c.weight)), c.keep)
    arms = {"E1": fits.single(*fits.test_regression((c.keep, c.kept), (gone, c.weight[gone]), view))}
    n = c.thin.shape[1]
    fit, stop = ((i[None] + n * np.arange(3)[:, None]).ravel() for i in teacher.thirds(n, c.seed + 1926))
    skip, feats = torch.cat(c.skip), torch.cat(c.feats)
    full = torch.from_numpy(c.weight.astype("f"))
    logs = {}
    with torch.no_grad():
        gold = proj.suffix(c.net, c.layer, proj.middle(c.net, c.layer, skip, feats, full))
        test_gold = torch.cat([proj.suffix(c.net, c.layer, b) for b in view[2].split(score.BATCH)])
    for tag, options in optimisers.items():
        options = teacher.Options(**options)
        arms[f"E2{tag}"], logs[f"E2{tag}"] = teacher.match(
            c.net, c.layer, skip, feats[:, :, c.keep], gold, start, fit, stop, options)
        for arm, half in zip(("E3", "E3swap"), halves, strict=True):
            inner, held = (half[i] for i in teacher.thirds(len(half), c.seed + 3307))
            arms[f"{arm}{tag}"], logs[f"{arm}{tag}"] = teacher.match(
                c.net, c.layer, view[0], view[1][:, :, c.keep], test_gold, start, inner, held, options)
    return arms, logs


def run(folder, task, seed, kind, optimisers):
    name = cells.name(task, seed, kind)
    done = cells.CACHE / folder / f"{name}.json"
    if done.exists():
        return
    begin = time.perf_counter()
    x, y, xt, yt = cells.arrays(task)
    net = cells.network(task, seed, kind, x, y)
    inputs, tests = cells.calibration(x, seed), cells.views(xt, seed)
    order = np.random.default_rng(seed + 7717).permutation(len(xt))
    halves = [np.sort(h) for h in np.split(order, [len(xt) // 2])]
    record = {}
    for layer in bench.LAYERS:
        keep, arms = recorded(net, layer, inputs, task, seed, kind)
        c = fits.cut(net, layer, inputs, seed, keep)
        own, log = closed_form(c)
        clean = score.features(net, layer, tests["clean"])
        top, log["matching"] = ceilings(c, clean, own["D4"], halves, optimisers)
        arms = {"D0": None, **arms, **own, **top}
        record[layer] = {"views": {}, "log": log, "keep": keep.tolist()}
        for view, z in tests.items():
            data = clean if view == "clean" else score.features(net, layer, z)
            rows = score.compare(net, layer, data, yt, keep, arms)
            record[layer]["views"][view] = {a: score.total(r) for a, r in rows.items()}
            if view == "clean":
                for tag, half in zip(("half_a", "half_b"), halves, strict=True):
                    record[layer]["views"][tag] = {a: score.total(r, half) for a, r in rows.items()}
    seconds = time.perf_counter() - begin
    cells.write(done, {"task": task, "seed": seed, "network": kind, "columns": score.COLUMNS,
                       "seconds": seconds, "layers": record})
    print(name, round(seconds, 1), flush=True)


def scripts():
    own = {p.name: digest(p) for p in sorted(cells.HERE.glob("*.py"))}
    used = [f"universal_delta/{n}.py" for n in ("common", "bench", "projection", "robust", "subsets", "recover",
                                                "solver", "trust", "compress", "unseen")]
    used += ["cvrm/train.py", "cvrm/operator.py"]
    return own | {n: digest(cells.HERE.parents[1] / n) for n in used}


def freeze(choices):
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    pinned = (cells.OUT / "plan.sha256").read_text().split()[0]
    if digest(cells.HERE / "PLAN.md") != pinned:
        raise ValueError("Plan changed")
    cells.write(FREEZE, {"plan": pinned, "scripts": scripts(), "choices": choices,
                         "deviations": digest(cells.HERE / "DEVIATIONS.md"),
                         "confirmation_cells_before": len(list((cells.CACHE / "confirm").glob("*.json"))),
                         "torch": str(torch.__version__), "numpy": np.__version__,
                         "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")})


def main():
    action = sys.argv[1]
    if action == "freeze":
        tag = sys.argv[2]
        return freeze({"optimiser": tag, "options": OPTIMISERS[tag], "ridge_strengths": STRENGTHS})
    part, parts = map(int, sys.argv[2:4])
    if action == "dev":
        todo, optimisers = cells.dev_cells(), {f":{k}": v for k, v in OPTIMISERS.items()}
    else:
        frozen = read(FREEZE)
        if frozen["scripts"] != scripts():
            raise ValueError("Scripts changed after the freeze")
        if not read(cells.OUT / "gate.json")["passed"]:
            raise ValueError("The recorded arms were not reproduced")
        todo, optimisers = cells.confirm_cells(), {"": frozen["choices"]["options"]}
    for i, cell in enumerate(todo):
        if (i + i // 2) % parts == part:
            run(action, *cell, optimisers)


if __name__ == "__main__":
    main()
