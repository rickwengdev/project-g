"""The twelve planned estimators and two fitted extras from the stored passes; one error and one KL value per arm, dose, k, direction and group."""

import json
import sys
import time

import numpy as np
import torch

from experiments.operator_routes.common import gpt2

from . import forecast as fc
from . import freeze
from .measure import DOSES, SMALL

SIZES, GROUPS = (1, 4, 8), 8
ARMS = ("S1 raw k", "S2 raw 2k", "S3 CV", "S4 forecast", "S5 average", "S6 linear CV", "S7 second-order CV",
        "S8 population linear", "S9 population second order", "S10 CV fitted", "S11 forecast gain", "S12 CV wrong direction",
        "X1 linear CV fitted", "X2 second-order CV fitted")


class Cells:
    """Stored passes and forecasts of one phase and layer."""

    def __init__(self, phase, layer, net):
        self.layer = layer
        self.data = data = np.load(fc.CACHE / f"{phase}_{layer}.npz")
        self.shift = torch.tensor(data["shift"]).double()
        self.small = torch.tensor(data["small"])
        self.push = torch.tensor(data["push"]).double()
        self.total = self.shift.sum(2)
        self.sequences = self.shift.shape[2]
        prop = fc.Forecast(net)
        stats = {p: {k[len(p) + 1 :]: torch.tensor(data[k]) for k in data.files if k.startswith(p + "/")}
                 for p in ("population", "test")}
        batch = torch.cat([dose * self.push for dose in DOSES])
        clock = time.time()
        shape = (len(DOSES), len(self.push), fc.WIDTH)
        self.population = prop(fc.pool(stats["population"]), batch, layer).view(shape)
        self.seconds = (time.time() - clock) / len(batch)
        self.local = {(k, g): prop(fc.pool(stats["test"], self.rows(k, g)), batch, layer).view(shape)
                      for k in SIZES for g in range(GROUPS)}

    @staticmethod
    def rows(k, g):
        """The first k prompts of disjoint group g of 2k prompts."""
        return slice(2 * k * g, 2 * k * g + k)

    def truth(self, dose, k, g, double=False):
        rows = slice(2 * k * g, 2 * k * (g + 1)) if double else self.rows(k, g)
        inside = self.shift[:, dose, rows]
        return (self.total[:, dose] - inside.sum(1)) / (self.sequences - inside.shape[1])

    def curves(self, plus, minus, dose):
        """First- and second-order terms of the response at a dose, from passes at +-SMALL."""
        a = DOSES[dose]
        return a * (plus - minus) / (2 * SMALL), a**2 * (plus + minus) / (2 * SMALL**2)

    def corrections(self, dose, k, g):
        """Population minus prompt value of the forecast, the linear and the second-order surrogate."""
        inside = self.shift[:, 3:, self.rows(k, g)].mean(2)
        first, second = self.curves(self.small[:, 0], self.small[:, 1], dose)
        first_in, second_in = self.curves(inside[:, 0], inside[:, 1], dose)
        linear = first - first_in
        return self.population[dose] - self.local[k, g][dose], linear, linear + second - second_in

    def estimates(self, dose, k, g, fitted):
        """arms x directions x 768 in the order of ARMS."""
        raw = self.shift[:, dose, self.rows(k, g)].mean(1)
        double = self.shift[:, dose, 2 * k * g : 2 * k * (g + 1)].mean(1)
        whole = self.population[dose]
        first, second = self.curves(self.small[:, 0], self.small[:, 1], dose)
        gap, linear, bent = self.corrections(dose, k, g)
        return torch.stack([raw, double, raw + gap, whole, (raw + whole) / 2, raw + linear, raw + bent,
                            first, first + second, raw + fitted["forecast"] * gap, fitted["gain"] * whole,
                            raw + gap.roll(-1, 0), raw + fitted["linear"] * linear, raw + fitted["second"] * bent])


def error(estimate, truth):
    truth = fc.center(truth)
    return (fc.center(estimate) - truth).norm(dim=-1) / truth.norm(dim=-1)


def fit(cells):
    """One scalar per dose for each fitted arm: least mean log error over development directions, groups and k."""
    grid = torch.arange(-0.5, 2.001, 0.01).double()
    out = {}
    for dose, value in enumerate(DOSES):
        score = dict.fromkeys(("forecast", "linear", "second", "gain"), 0)
        for k in SIZES:
            for g in range(GROUPS):
                truth = cells.truth(dose, k, g)
                raw = cells.shift[:, dose, cells.rows(k, g)].mean(1)
                pairs = [(raw, gap) for gap in cells.corrections(dose, k, g)] + [(0, cells.population[dose])]
                for name, (start, step) in zip(score, pairs):
                    score[name] = score[name] + error(start + grid[:, None, None] * step, truth).log().mean(1)
        out[str(value)] = {name: round(float(grid[s.argmin()]), 2) for name, s in score.items()}
    return out


def evaluate(cells, fitted, judge):
    """Relative error and KL, each arms x doses x sizes x directions x groups."""
    size = (len(ARMS), len(DOSES), len(SIZES), len(cells.push), GROUPS)
    relative, divergence = torch.zeros(size).double(), torch.zeros(size).double()
    for i, value in enumerate(DOSES):
        for j, k in enumerate(SIZES):
            for g in range(GROUPS):
                made = cells.estimates(i, k, g, fitted[str(value)])
                truth, truth_double = cells.truth(i, k, g), cells.truth(i, k, g, double=True)
                relative[:, i, j, :, g] = error(made, truth)
                relative[1, i, j, :, g] = error(made[1], truth_double)
                for d in range(len(cells.push)):
                    divergence[:, i, j, d, g] = judge(truth[d].float(), made[:, d].float())
                    divergence[1, i, j, d, g] = judge(truth_double[d].float(), made[1, d][None].float())[0]
    return relative.numpy(), divergence.numpy()


def main(phase, layers):
    if phase == "confirm":
        freeze.require()
    cpu, device = gpt2.load(), gpt2.load().to("mps")
    book = fc.REPORT / "coefficients.json"
    fitted = json.loads(book.read_text()) if book.exists() else {}
    for layer in layers:
        clock = time.time()
        cells = Cells(phase, layer, cpu)
        if phase == "dev":
            fitted[str(layer)] = fit(cells)
            book.write_text(json.dumps(fitted, indent=1))
            print("layer", layer, fitted[str(layer)], flush=True)
            if layer != 6:
                continue
        judge = fc.NextToken(device, torch.tensor(cells.data["rows"]))
        relative, divergence = evaluate(cells, fitted[str(layer)], judge)
        np.savez_compressed(fc.REPORT / f"{phase}_cells_{layer}.npz", error=relative, kl=divergence, arms=ARMS, doses=DOSES,
                            sizes=SIZES, kinds=cells.data["kinds"], unit=cells.data["unit"], forecast_seconds=cells.seconds,
                            axes="arm, dose, k, direction, prompt group")
        print(phase, "layer", layer, "seconds", round(time.time() - clock, 1), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2:]])
