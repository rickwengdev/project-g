"""Intervals, decision rules, cost and tables from the stored cells: python -m ...report dev 6 | confirm 3 6 9"""

import json
import sys

import numpy as np

from . import forecast as fc
from . import freeze, wide
from .arms import ARMS, GROUPS, SIZES
from .measure import DOSES

DRAWS, SEED, POPULATION = 5000, 0, 128
JUDGED = (1, 4)
OPPOSITE = {"met": "not_met", "not_met": "met", "undecided": "undecided"}
SHORT = [a.split()[0] for a in ARMS + wide.ARMS]
REVIEW = ("X2", "N1", "N2", "N3")


def interval(difference):
    """Geometric-mean ratio with a 95 percent interval; directions and prompt groups are resampled crossed."""
    rng = np.random.default_rng(SEED)
    n, g = difference.shape
    a = rng.multinomial(n, np.full(n, 1 / n), DRAWS) / n
    b = rng.multinomial(g, np.full(g, 1 / g), DRAWS) / g
    draws = np.einsum("rd,dg,rg->r", a, difference, b, optimize=True)
    low, high = np.quantile(draws, (0.025, 0.975))
    return [float(np.exp(v)) for v in (difference.mean(), low, high)]


class Layer:
    def __init__(self, phase, layer):
        data = np.load(fc.REPORT / f"{phase}_cells_{layer}.npz")
        added = np.load(fc.REPORT / f"{phase}_wide_cells_{layer}.npz")
        for anchor, arm in enumerate(("S1", "S3")):
            assert np.allclose(added["error"][anchor], data["error"][SHORT.index(arm)], rtol=1e-9), "other cells"
        self.log = {m: np.log(np.concatenate([data[m], added[m][2:]])) for m in ("error", "kl")}
        self.seconds = float(data["forecast_seconds"])
        self.kinds = data["kinds"]

    def mean(self, arm, dose, k, metric="error"):
        return float(np.exp(self.log[metric][SHORT.index(arm), DOSES.index(dose), SIZES.index(k)].mean()))

    def ratio(self, arm, base, dose, k, metric="error"):
        x = self.log[metric][:, DOSES.index(dose), SIZES.index(k)]
        return interval(x[SHORT.index(arm)] - x[SHORT.index(base)])

    def better(self, dose, k):
        return min(("S6", "S7"), key=lambda a: self.mean(a, dose, k))


def verdict(triple, limit):
    point, _, high = triple
    return "not_met" if point > limit else "met" if high < 1 else "undecided"


def decide(layers):
    """Every sentence of the decision section. Where the plan names no k, k = 1 and 4 are judged and k = 8 is only shown."""
    rows = []
    for name, x in layers.items():
        for k, limit in ((1, 0.85), (4, 0.90)):
            r = x.ratio("S3", "S1", 0.6, k)
            rows.append(dict(rule="P1", layer=name, contrast="S3/S1", dose=0.6, k=k, limit=limit, ratio=r, outcome=verdict(r, limit)))
        for dose in DOSES:
            for k in SIZES:
                for base in ("S6", "S7"):
                    r = x.ratio("S3", base, dose, k)
                    beats = verdict(r, 0.95)
                    beats = OPPOSITE[beats] if dose == 0.3 else beats
                    rows.append(dict(rule="P2 no gain at .3" if dose == 0.3 else "P2", layer=name, contrast=f"S3/{base}",
                                     dose=dose, k=k, limit=0.95, ratio=r, outcome=beats))
    stops = {}
    for k in SIZES:
        linear = {n: (x.better(0.6, k), x.ratio("S3", x.better(0.6, k), 0.6, k)) for n, x in layers.items()}
        raw = {n: x.ratio("S3", "S1", 0.6, k) for n, x in layers.items()}
        stops[k] = dict(
            better_linear={n: dict(arm=a, ratio=r, reaches_one=r[2] >= 1) for n, (a, r) in linear.items()},
            stop_linear=sum(r[2] >= 1 for _, r in linear.values()) >= 2,
            raw={n: dict(ratio=r, reaches_one=r[2] >= 1) for n, r in raw.items()},
            stop_raw=sum(r[2] >= 1 for r in raw.values()) >= 2)
    whole = lambda rule: all(r["outcome"] == "met" for r in rows if r["rule"] == rule and r["k"] in JUDGED)
    return dict(rows=rows, stops=stops, prediction_raw=whole("P1"), prediction_linear=whole("P2"),
                prediction_no_gain_at_low_dose=whole("P2 no gain at .3"),
                stop=any(s["stop_linear"] or s["stop_raw"] for s in (stops[k] for k in JUDGED)))


def review(layers):
    """Not in the plan: stop rule A at dose .6 as if one of the added corrections had been its baseline."""
    out = {}
    for base in REVIEW:
        for k in SIZES:
            ratios = {n: x.ratio("S3", base, 0.6, k) for n, x in layers.items()}
            reached = sum(r[2] >= 1 for r in ratios.values())
            out[f"S3/{base}, k={k}"] = dict(ratio=ratios, layers_reaching_one=reached, would_stop=reached >= 2)
    return out


def cost():
    """GPT-2 sequence passes for a screen of V vectors at three doses in one layer."""
    out = {}
    for vectors in (40, 200, 1000):
        for k in SIZES:
            main, small, inside = 3 * vectors * k, 2 * vectors * POPULATION, 2 * vectors * k
            table = {"S1": main + k, "S2": 2 * (main + k), "S3": main + k + POPULATION, "S4": POPULATION,
                     "S6": main + small + inside + k, "S7": main + small + inside + k + POPULATION,
                     "S8": small, "S9": small + POPULATION,
                     "N1": main + k + vectors * POPULATION + POPULATION, "N2": main + small + vectors * k + k,
                     "N3": main + small + vectors * k + k + POPULATION,
                     **{f"N{4 + i}": (3 * vectors + 1) * n for i, n in enumerate(wide.BUDGETS)}}
            for same, arm in (("S5", "S3"), ("S10", "S3"), ("S12", "S3"), ("S11", "S4"), ("X1", "S6"), ("X2", "S7")):
                table[same] = table[arm]
            out[f"{vectors} vectors, k={k}"] = {a: table[a] for a in SHORT}
    return out


def tables(layers):
    text = []
    for metric, title in (("error", "relative error"), ("kl", "next-token KL")):
        text.append(f"\nGeometric mean {title}\n\n| layer | dose | k | " + " | ".join(SHORT) + " |\n" + "|---" * (3 + len(SHORT)) + "|")
        for n, x in layers.items():
            for dose in DOSES:
                for k in SIZES:
                    text.append(f"| {n} | {dose} | {k} | " + " | ".join(f"{x.mean(a, dose, k, metric):.4f}" for a in SHORT) + " |")
        text.append(f"\nRatio to S3 CV of the geometric mean {title}, arm/S3 with 95 percent interval; below 1 beats the proposal\n\n"
                    "| layer | dose | k | " + " | ".join(a for a in SHORT if a != "S3") + " |\n" + "|---" * (2 + len(SHORT)) + "|")
        for n, x in layers.items():
            for dose in DOSES:
                for k in SIZES:
                    cells = ("{:.3f} [{:.3f}, {:.3f}]".format(*x.ratio(a, "S3", dose, k, metric)) for a in SHORT if a != "S3")
                    text.append(f"| {n} | {dose} | {k} | " + " | ".join(cells) + " |")
    return "\n".join(text)


def by_kind(layers):
    out = {}
    for n, x in layers.items():
        for kind in dict.fromkeys(x.kinds):
            rows = x.kinds == kind
            log = x.log["error"][:, DOSES.index(0.6), :, rows].mean((0, 3))
            out[f"layer {n}, {kind}, dose 0.6"] = {a: dict(zip(map(str, SIZES), np.exp(log[i]).round(4).tolist())) for i, a in enumerate(SHORT)}
    return out


def main(phase, numbers):
    if phase == "confirm":
        freeze.require()
    layers = {n: Layer(phase, n) for n in numbers}
    decision = decide(layers)
    ratios = {f"layer {n}, dose {d}, k={k}, {m}": {f"{a}/{b}": x.ratio(a, b, d, k, m) for a in SHORT for b in ("S1", "S2", "S3", "S6", "S7") if a != b}
              for n, x in layers.items() for d in DOSES for k in SIZES for m in ("error", "kl")}
    means = {f"layer {n}, dose {d}, k={k}, {m}": {a: x.mean(a, d, k, m) for a in SHORT}
             for n, x in layers.items() for d in DOSES for k in SIZES for m in ("error", "kl")}
    result = dict(phase=phase, arms=ARMS + wide.ARMS, draws=DRAWS, groups=GROUPS, decision=decision, review_after_confirmation=review(layers), geometric_means=means, ratios=ratios,
                  by_kind=by_kind(layers), cost_sequence_passes=cost(), forecast_seconds_per_push={n: x.seconds for n, x in layers.items()})
    name = "result.json" if phase == "confirm" else "dev_result.json"
    (fc.REPORT / name).write_text(json.dumps(result, indent=1))
    print(tables(layers))
    for row in decision["rows"]:
        print(row)
    print(json.dumps({k: v for k, v in decision.items() if k != "rows"}, indent=1))
    for name, row in result["review_after_confirmation"].items():
        print(name, row)
    print(json.dumps(result["cost_sequence_passes"]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
