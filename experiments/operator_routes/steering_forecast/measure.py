"""Steered and unsteered passes of one phase and layer, stored once: python -m ...measure dev|confirm LAYER"""

import sys
import time

import numpy as np
import torch

from experiments.operator_routes.common import gpt2

from . import forecast as fc
from . import freeze

DOSES, SMALL = (0.3, 0.6, 1.0), 0.05
KINDS = {"dev": ["isotropic"] * 3 + ["difference"] * 3 + ["unembedding"] * 2,
         "confirm": ["isotropic"] * 8 + ["difference"] * 8 + ["unembedding"] * 8}
SEED = {"dev": 100, "confirm": 200}


def run(phase, layer, device="mps"):
    target = fc.CACHE / f"{phase}_{layer}.npz"
    if target.exists():
        return
    clock = time.time()
    cpu = gpt2.load()
    population, test = fc.tokens(f"{phase}_population"), fc.tokens(f"{phase}_test")
    stats = {name: fc.sequence_statistics(cpu, ids) for name, ids in (("population", population), ("test", test))}
    states = fc.entry(cpu, population, layer)[:, 1:].flatten(0, 1)
    unit = float(fc.center(states).norm(dim=-1).median())
    push = fc.directions(cpu, states, unit, KINDS[phase], SEED[phase] + layer)
    final = fc.finish(cpu, fc.embed(cpu, test), 0)
    rng = np.random.default_rng(SEED[phase])
    rows = final[rng.integers(0, len(test), 64), rng.integers(1, fc.LENGTH, 64)]
    net = gpt2.load().to(device)
    doses = torch.tensor([*DOSES, SMALL, -SMALL])
    x_test, x_population = (fc.entry(net, ids.to(device), layer) for ids in (test, population))
    shift, small = [], []
    for j, d in enumerate(push):
        shift.append(fc.steer(net, x_test, doses[:, None] * d, layer))
        small.append(fc.steer(net, x_population, doses[3:, None] * d, layer).double().mean(1))
        print(phase, layer, j, round(time.time() - clock, 1), flush=True)
    np.savez(target, unit=unit, push=push, kinds=KINDS[phase], shift=torch.stack(shift), small=torch.stack(small),
             rows=rows, seconds=time.time() - clock,
             **{f"{part}/{k}": v for part, s in stats.items() for k, v in s.items()})


if __name__ == "__main__":
    fc.CACHE.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "confirm":
        freeze.require()
    for number in sys.argv[2:]:
        run(sys.argv[1], int(number))
