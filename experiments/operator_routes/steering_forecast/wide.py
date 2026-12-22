"""Arms added after the review: population corrections with a step of .3, and plain steered population prompts at the same budget.

python -m ...wide dev|confirm LAYER...  measures the extra passes once, then writes one error and one KL value per cell.
"""

import sys
import time

import numpy as np
import torch

from experiments.operator_routes.common import gpt2

from . import arms, freeze
from . import forecast as fc
from .measure import DOSES

STEP, BUDGETS = 0.3, (43, 87)
ARMS = ("N1 one-sided CV, step .3", "N2 linear CV, step .3", "N3 second-order CV, step .3",
        "N4 43 plain population prompts", "N5 87 plain population prompts")


def measure(phase, layer):
    """Per-sequence shifts: population at the three doses and at -STEP, test prompts at -STEP."""
    target = fc.CACHE / f"{phase}_wide_{layer}.npz"
    if target.exists():
        return
    clock = time.time()
    push = torch.tensor(np.load(fc.CACHE / f"{phase}_{layer}.npz")["push"])
    net = gpt2.load().to("mps")
    population, test = (fc.entry(net, fc.tokens(f"{phase}_{part}").to("mps"), layer) for part in ("population", "test"))
    doses = torch.tensor([*DOSES, -STEP])[:, None]
    people, back = [], []
    for j, d in enumerate(push):
        people.append(fc.steer(net, population, doses * d, layer))
        back.append(fc.steer(net, test, -STEP * d[None], layer)[0])
        print(phase, layer, j, round(time.time() - clock, 1), flush=True)
    np.savez(target, population=torch.stack(people), test_minus=torch.stack(back), seconds=time.time() - clock)


def expand(plus, minus, dose):
    """One-sided line, central line and central parabola at a dose, from the responses at +STEP and -STEP."""
    a = dose / STEP
    line = a * (plus - minus) / 2
    return a * plus, line, line + a**2 * (plus + minus) / 2


class Wide:
    def __init__(self, phase, layer, cells):
        data = np.load(fc.CACHE / f"{phase}_wide_{layer}.npz")
        self.cells = cells
        self.population = torch.tensor(data["population"]).double()
        self.minus = torch.tensor(data["test_minus"]).double()

    def estimates(self, dose, k, g):
        """arms x directions x 768 in the order of ARMS."""
        rows, whole = self.cells.rows(k, g), self.population.mean(2)
        raw = self.cells.shift[:, dose, rows].mean(1)
        outside = expand(whole[:, DOSES.index(STEP)], whole[:, -1], DOSES[dose])
        inside = expand(self.cells.shift[:, DOSES.index(STEP), rows].mean(1), self.minus[:, rows].mean(1), DOSES[dose])
        return torch.stack([raw + p - q for p, q in zip(outside, inside)]
                           + [self.population[:, dose, :n].mean(1) for n in BUDGETS])


def evaluate(wide, judge):
    """Relative error and KL, each (S1, S3, *ARMS) x doses x sizes x directions x groups; S1 and S3 tie the file to the planned cells."""
    cells = wide.cells
    size = (2 + len(ARMS), len(DOSES), len(arms.SIZES), len(cells.push), arms.GROUPS)
    relative, divergence = torch.zeros(size).double(), torch.zeros(size).double()
    for i in range(len(DOSES)):
        for j, k in enumerate(arms.SIZES):
            for g in range(arms.GROUPS):
                raw = cells.shift[:, i, cells.rows(k, g)].mean(1)
                forecast = raw + cells.population[i] - cells.local[k, g][i]
                made, truth = torch.cat([torch.stack([raw, forecast]), wide.estimates(i, k, g)]), cells.truth(i, k, g)
                relative[:, i, j, :, g] = arms.error(made, truth)
                for d in range(len(cells.push)):
                    divergence[:, i, j, d, g] = judge(truth[d].float(), made[:, d].float())
    return relative.numpy(), divergence.numpy()


def main(phase, layers):
    if phase == "confirm":
        freeze.require()
    cpu = gpt2.load()
    for layer in layers:
        measure(phase, layer)
        cells = arms.Cells(phase, layer, cpu)
        judge = fc.NextToken(gpt2.load().to("mps"), torch.tensor(cells.data["rows"]))
        relative, divergence = evaluate(Wide(phase, layer, cells), judge)
        np.savez_compressed(fc.REPORT / f"{phase}_wide_cells_{layer}.npz", error=relative, kl=divergence,
                            arms=("S1", "S3", *ARMS), doses=DOSES, sizes=arms.SIZES, kinds=cells.data["kinds"],
                            axes="arm, dose, k, direction, prompt group")
        means = np.exp(np.log(relative).mean((3, 4)))
        for i, dose in enumerate(DOSES):
            for j, k in enumerate(arms.SIZES):
                print(phase, layer, dose, k, means[:, i, j].round(4).tolist(), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2:]])
