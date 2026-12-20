"""Secondary sensitivity analysis, never used for selecting any operator.

For each destination, replace the expert pool with one source at a time. Retain
the destination's analytic trust factor and apply the same scale guard. Include
matched-family/diagonal cells for diagnosis only.
"""

import json
import sys
from time import sleep

import numpy as np

from experiments.l4.common import finish, save
from experiments.l4.evaluate import measure
from experiments.l4.registry import family
from experiments.robust.data import digest

from .build import verify
from .capture import dest, load
from .core import FAMILIES, FILES, LOCK, ORIGINAL, OUT, PLAN, ROOT, fold, replay
from .evaluate import average
from .panels import SPLITS, ground_truth
from .rules import mix

N_SHUFFLE = 12


def rules(k, bank, entry):
    x = np.asarray(entry["analysis"]["descriptor"])
    result = {}
    for key in ORIGINAL:
        data = bank[key]
        one = {
            "group": [family(key)],
            "features": [data["x"]],
            "theta": [data["theta"]],
            "intervals": [data["interval"]],
        }
        result[key] = mix(x, one)[0]
    f = fold(family(k), bank)
    for i in range(N_SHUFFLE):
        rng = np.random.default_rng(PLAN["seed"] + i)
        index = rng.permutation(len(f["keys"]))
        result["perm_" + str(i)] = mix(
            x, dict(f, features=np.array(f["features"])[index])
        )[0]
    np.testing.assert_allclose(
        result["perm_0"], entry["parameters"]["shuffle"], atol=1.0e-12, rtol=0
    )
    return result


def trial(k, s, gt, parameters):
    data, _, _ = load(k, s)

    def metric(theta):
        pred = {i: finish(replay(k, a, theta))[:, :5] for i, a in data.items()}
        return float(measure(pred, gt)[0])

    initial = metric(np.zeros((3, 5), "d"))
    return {n: (metric(t) - initial) * 100 for n, t in parameters.items()}


def summarize(values):
    groups = {g: [k for k in ORIGINAL if family(k) == g] for g in FAMILIES}
    table = {
        a: {
            b: float(np.mean([values[j][i] for i in groups[a] for j in groups[b]]))
            for b in groups
        }
        for a in groups
    }
    off = [v for src, row in table.items() for dst, v in row.items() if src != dst]
    same = [
        values[j][i]
        for i in ORIGINAL
        for j in ORIGINAL
        if family(i) == family(j) and i != j
    ]
    permutations = average(
        {k: [v["perm_" + str(i)] for i in range(N_SHUFFLE)] for k, v in values.items()}
    )
    return {
        "destination_rows": values,
        "family_source_rows": table,
        "between_family_mean": float(np.mean(off)),
        "between_positive": int(np.sum(np.array(off) > 0)),
        "between_n": len(off),
        "within_family_other": float(np.mean(same)),
        "within_pairs": len(same),
        "diagonal": float(np.mean([values[k][k] for k in ORIGINAL])),
        "shuffle_macro_pp": permutations.tolist(),
    }


def run(wait):
    state = verify()
    bank = json.loads((OUT / "bank.json").read_text())
    gt = {s: ground_truth(s) for s in SPLITS}
    theta = {k: rules(k, bank, state["models"][k]) for k in FILES}
    pending = {(k, s) for k in FILES for s in SPLITS}
    results = {s: {} for s in SPLITS}
    while pending:
        ready = [
            (k, s)
            for k, s in sorted(pending)
            if dest(k, s).with_suffix(".ok").is_file()
        ]
        if not ready:
            if not wait:
                raise RuntimeError("Incomplete inputs")
            sleep(6)
            continue
        for k, s in ready:
            cache = ROOT / "rotation" / f"{k}_{s}.json"
            tag = digest(LOCK) + digest(dest(k, s))
            if not cache.exists():
                save(cache, {"source": tag, "arms": trial(k, s, gt[s], theta[k])})
            item = json.loads(cache.read_text())
            if item["source"] != tag:
                raise RuntimeError("Changed experiment")
            results[s][k] = item["arms"]
            pending.remove((k, s))
            print(k, s, len(pending), flush=True)
    save(
        OUT / "rotation.json",
        {
            "freeze": digest(LOCK),
            "n_permutation": N_SHUFFLE,
            "panels": {s: summarize(r) for s, r in results.items()},
        },
    )


if __name__ == "__main__":
    run("--wait" in sys.argv)
