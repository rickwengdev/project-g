"""Gate B: forecast alone, from population statistics, with and without the refinements.

python -B -m experiments.mech_estimate.gate_b dev|confirm
Relative error = |forecast - truth| / |truth| on the centred mean shift of the 128 test sequences, dose 0.6.
"""

import json
import sys

import numpy as np
import torch

from experiments.operator_routes.common import gpt2
from experiments.operator_routes.steering_forecast import forecast as fc

from . import data, refine

torch.set_num_threads(4)
ARMS = {"base": "", "R1": "1", "R2": "2", "R4": "4", "R1+R2": "12", "R1+R4": "14"}
DOSE = data.DOSES.index(data.MAIN)


def statistics(net, phase):
    ids = data.tokens(f"{phase}_population")
    plain = fc.pool(fc.sequence_statistics(net, ids))
    return plain, {**refine.attention_statistics(net, ids), **refine.unit_statistics(net, ids)}


def errors(phase, net=None, plain=None, extra=None):
    net = net or gpt2.load()
    if plain is None:
        plain, extra = statistics(net, phase)
    model = refine.Refined(net)
    out = {}
    for layer in data.LAYERS:
        z = np.load(data.CACHE / f"truth_{phase}_{layer}.npz")
        directions, unit = data.pushes(net, phase, layer)
        assert abs(unit - float(z["unit"])) < 1e-4 * unit
        truth = fc.center(torch.tensor(z["shift"][:, DOSE].astype("f8")).mean(1))
        rows = {name: [] for name in ARMS}
        for n, j in enumerate(z["picks"]):
            push = directions[int(j)] * unit * data.MAIN
            for name, on in ARMS.items():
                guess = fc.center(model(plain, extra, push, layer, on))
                rows[name].append(float((guess - truth[n]).norm() / truth[n].norm()))
        out[layer] = {k: np.array(v) for k, v in rows.items()}
    return out


def summary(table, rng):
    out = {}
    for layer, rows in table.items():
        n = len(rows["base"])
        draws = rng.integers(n, size=(5000, n))
        line = {"vectors": n, "base_relative_error": float(np.exp(np.log(rows["base"]).mean()))}
        for name, v in rows.items():
            if name == "base":
                continue
            d = np.log(v / rows["base"])
            low, high = np.exp(np.quantile(d[draws].mean(1), [0.025, 0.975]))
            line[name] = dict(ratio=float(np.exp(d.mean())), low=float(low), high=float(high), better_share=float((d < 0).mean()))
        out[str(layer)] = line
    return out


def main(phase):
    rng = np.random.default_rng(20261224)
    table = summary(errors(phase), rng)
    doc = dict(phase=phase, measure="relative error of the forecast alone, arm over base, geometric mean over vectors, dose 0.6", layers=table)
    if phase == "confirm":
        chosen = json.loads((data.REPORT / "freeze_b.json").read_text())["chosen"]
        passing = [L for L, v in table.items() if v[chosen]["ratio"] <= 0.7 and v[chosen]["high"] < 1]
        doc.update(chosen=chosen, layers_passing=passing, decision="pass" if len(passing) >= 2 else "stop")
    else:
        mean = {name: float(np.exp(np.mean([np.log(v[name]["ratio"]) for v in table.values()]))) for name in ARMS if name != "base"}
        doc.update(mean_ratio_over_layers=mean, best=min(mean, key=mean.get))
    data.REPORT.mkdir(parents=True, exist_ok=True)
    (data.REPORT / f"gate_b_{phase}.json").write_text(json.dumps(doc, indent=1) + "\n")
    for layer, v in table.items():
        print("layer", layer, "base relative error", round(v["base_relative_error"], 3), "|",
              "  ".join(f"{k} {r['ratio']:.3f} [{r['low']:.3f}, {r['high']:.3f}]" for k, r in v.items() if isinstance(r, dict)))
    print({k: v for k, v in doc.items() if k not in ("layers", "measure")})


if __name__ == "__main__":
    main(sys.argv[1])
