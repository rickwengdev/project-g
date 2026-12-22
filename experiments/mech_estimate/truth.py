"""Steered passes, stored once per phase and layer: python -B -m experiments.mech_estimate.truth dev|confirm LAYER...

shift[v, dose, sequence]  mean change of the final residual of every test sequence, positions >= 1
population[v]             mean change over the population sequences at dose 0.3 (for the one-sided linear baseline)
"""

import sys
import time

import numpy as np
import torch

from experiments.operator_routes.common import gpt2
from experiments.operator_routes.steering_forecast import forecast as fc

from . import data

PER_KIND = {"dev": 12, "confirm": data.PER_KIND}


def run(phase, layer):
    target = data.CACHE / f"truth_{phase}_{layer}.npz"
    if target.exists():
        return
    clock = time.time()
    cpu = gpt2.load()
    directions, unit = data.pushes(cpu, phase, layer)
    picks = data.subset(PER_KIND[phase])
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net = gpt2.load().to(device)
    x_test = fc.entry(net, data.tokens(f"{phase}_test").to(device), layer)
    x_population = fc.entry(net, data.tokens(f"{phase}_population").to(device), layer)
    doses = torch.tensor(data.DOSES)
    shift, population = [], []
    for n, j in enumerate(picks):
        push = directions[j] * unit
        shift.append(fc.steer(net, x_test, doses[:, None] * push, layer).half())
        population.append(fc.steer(net, x_population, 0.3 * push[None], layer)[0].double().mean(0))
        if n % 20 == 0:
            print(phase, layer, n, round(time.time() - clock, 1), flush=True)
    final = fc.finish(cpu, fc.entry(cpu, data.tokens(f"{phase}_test"), layer), layer)
    data.CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(target, picks=picks, unit=unit, shift=torch.stack(shift).numpy(), population=torch.stack(population).numpy(),
             final=final[:, 1:].half().numpy(), device=device, seconds=time.time() - clock)


if __name__ == "__main__":
    for number in sys.argv[2:]:
        run(sys.argv[1], int(number))
