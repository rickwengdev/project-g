"""Gate A statistics and decision: python -B -m experiments.mech_estimate.ledger_report dev|confirm"""

import json
import sys

import numpy as np

from . import data

SINGLES = ("O1", "O2", "O3", "O4")
SHOWN = (*SINGLES, "O12", "O13", "O34", "all")
PASS_ALL, PASS_SINGLE, STOP_ALL = 0.5, 0.7, 0.7


def layer_table(rows, rng):
    logs = {k: np.array([np.log(r[k] / r["base"]) for r in rows]) for k in SHOWN}
    draws = rng.integers(len(rows), size=(5000, len(rows)))
    out = {}
    for k, v in logs.items():
        low, high = np.exp(np.quantile(v[draws].mean(1), [0.025, 0.975]))
        out[k] = dict(ratio=float(np.exp(v.mean())), low=float(low), high=float(high),
                      share_of_vectors_below_1=float((v < 0).mean()))
    best = min(SINGLES, key=lambda k: out[k]["ratio"])
    verdict = dict(
        passes=bool(out["all"]["ratio"] <= PASS_ALL and out[best]["ratio"] <= PASS_SINGLE),
        stops=bool(out["all"]["ratio"] > STOP_ALL),
        best_single=best,
        interval_crosses_threshold=bool(out["all"]["low"] <= PASS_ALL <= out["all"]["high"]
                                        or out[best]["low"] <= PASS_SINGLE <= out[best]["high"]),
        prediction_O1_and_O3_remove_half=bool(out["O13"]["ratio"] <= 0.5),
        prediction_O4_removes_under_15_percent=bool(out["O4"]["ratio"] >= 0.85),
    )
    relative = float(np.exp(np.mean([0.5 * np.log(r["base"] / r["truth"]) for r in rows])))
    kinds = {kind: {k: float(np.exp(np.mean([np.log(r[k] / r["base"]) for r in rows if r["kind"] == kind]))) for k in SHOWN}
             for kind in data.KINDS}
    return dict(vectors=len(rows), base_relative_error=relative, ratios=out, verdict=verdict, by_kind=kinds)


def main(phase):
    rng = np.random.default_rng(20261223)
    layers = {}
    for layer in data.LAYERS:
        doc = json.loads((data.CACHE / f"ledger_{phase}_{layer}.json").read_text())
        layers[str(layer)] = layer_table(doc["rows"], rng)
    passed = sum(v["verdict"]["passes"] for v in layers.values())
    stopped = sum(v["verdict"]["stops"] for v in layers.values())
    decision = "pass" if passed >= 2 else "stop" if stopped >= 2 else "undecided"
    out = dict(phase=phase, measure="squared error of the forecast alone, configuration over base, geometric mean over vectors",
               layers=layers, layers_passing=passed, layers_stopping=stopped, decision=decision)
    data.REPORT.mkdir(parents=True, exist_ok=True)
    (data.REPORT / f"gate_a_{phase}.json").write_text(json.dumps(out, indent=1) + "\n")
    for layer, v in layers.items():
        print("layer", layer, "| base relative error", round(v["base_relative_error"], 3), "|", v["verdict"])
        for k, r in v["ratios"].items():
            print(f"   {k:4s} {r['ratio']:.3f} [{r['low']:.3f}, {r['high']:.3f}]  better in {100 * r['share_of_vectors_below_1']:.0f}% of vectors")
    print("decision:", decision)


if __name__ == "__main__":
    main(sys.argv[1])
