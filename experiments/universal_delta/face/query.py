"""Can a single model request a small number of labels for all other families?"""

from __future__ import annotations

import hashlib
import sys

import numpy as np

from experiments.selective.reserve import statistics as st

from .. import median
from ..common import digest, read, save
from . import external as ext
from . import fewshot, score
from . import repeats as rep

DONOR = "y7"
BUDGETS = (1, 2, 4, 8, 16)
PLAN = rep.CPP.parent / "query_plan.json"
LOCK = ext.REPORT / "query_lock.json"
OUT = ext.REPORT / "query.json"
MODES = ("zero", "direct", "direct_one", "uniform", "confident", "presence")


def ask(p, target):
    rows = p[(p[:, 4] >= 0.4) & (p[:, 2:4] >= 1.0).all(1)]
    if not len(rows):
        return None
    i = int(np.argmax(rows[:, 4]))
    observation = fewshot.offset(rows[i : i + 1], target)
    assert len(observation) <= 1
    return float(rows[i, 4]), observation[0] if len(observation) else None


def estimate(order, p, labels):
    bank = {name: ask(v, labels[name]) for name, v in p.items()}
    a = np.zeros((len(order), len(BUDGETS), 3, 4))
    count = np.zeros((len(order), len(BUDGETS), 5))
    for i, names in enumerate(order):
        available = [bank[k] for k in names if bank[k] is not None]
        ranked = sorted(available, key=lambda v: -v[0])
        for j, b in enumerate(BUDGETS):
            count[i, j, :3] = (
                len(available),
                min(b, len(available)),
                sum(int(labels[k][1].sum()) for k in names[:b]),
            )
            for k, query in enumerate((available[:b], ranked[:b])):
                confirmed = [v for _, v in query if v is not None]
                count[i, j, 3 + k] = len(confirmed)
                if confirmed:
                    a[i, j, k] = np.median(confirmed, axis=0)
                    if not k and np.any(median.solve(confirmed)["projection"]):
                        a[i, j, 2] = a[i, j, 0]
    return a, count


def cohort(first, last, entries, s, i, cpp):
    cfg = read(rep.RESULT)["details"][s]
    rng = np.random.default_rng(rep.SEED + i)
    order = rep.subsets(first, s, rng)
    w = rep.fresh_trials(last, s, rng)
    if (
        cfg["order"] != hashlib.sha256(str(order).encode()).hexdigest()
        or cfg["test"] != hashlib.sha256(w.tobytes()).hexdigest()
    ):
        raise ValueError("Changed sampling")
    labels = first.ground_truth(s)
    gt = last.ground_truth(s)
    decisions, cost = estimate(order, ext.load(first, DONOR, s), labels)
    family = {
        k: p["family"]
        for k, p in entries.items()
        if p["family"] != entries[DONOR]["family"]
    }
    if len(family) != 24 or len(set(family.values())) != 8 or DONOR in family:
        raise ValueError("Excluded target mismatch")
    outcomes = {}
    for k in family:
        held = ext.load(last, k, s)
        # Only the explicit fully labeled controls access target predictions.
        z = ext.load(first, k, s)
        table = {m: fewshot.offset(v, labels[m]) for m, v in z.items()}
        d, n = rep.estimate(table, order)
        a = d[:, : len(BUDGETS)]
        matches = n[:, : len(BUDGETS), None]
        direct = np.where(matches >= 4, a, 0.0)
        weak = np.where(matches > 0, a, 0.0)
        steps = np.concatenate(
            [
                np.zeros((*a.shape[:2], 1, 4)),
                direct[:, :, None],
                weak[:, :, None],
                decisions,
            ],
            axis=2,
        )
        raw = rep.compute(cpp, held, gt, w, steps.reshape(len(order), -1, 4))
        outcomes[k] = raw.reshape(len(order), len(BUDGETS), len(MODES), rep.BOOT + 1, 2)
        print(s, k, flush=True)
    values = st.balanced(outcomes, sorted(family), family)
    all_rows = {name: values[:, :, j] for j, name in enumerate(MODES)}
    return all_rows, cost


def table(results, counts):
    stats = {}
    pairs = {}
    for name, v in results.items():
        stats[name] = [rep.summaries(v[:, i]) for i in range(len(BUDGETS))]
        if name != "zero":
            pairs[name + "-zero"] = [
                rep.summaries((v - results["zero"])[:, i]) for i in range(len(BUDGETS))
            ]
            if name != "direct":
                pairs[name + "-direct16"] = [
                    rep.summaries(v[:, i] - results["direct"][:, -1])
                    for i in range(len(BUDGETS))
                ]
    return {
        "scores": stats,
        "comparisons": pairs,
        "cost": np.mean(counts[1:], axis=0).tolist(),
        "fulfillment": (counts[1:, :, 3] > 0.0).mean(0).tolist(),
    }


def pin():
    return {
        "policy": read(PLAN),
        "code": digest(__file__),
        "study": digest(rep.RESULT),
        "original": digest(rep.__file__),
        "kernel": digest(rep.CPP),
        "decision": digest(median.__file__),
    }


def run():
    if pin() != read(LOCK):
        raise ValueError("Policy changed")
    first, entries = ext.state("primary")
    last, _ = ext.state("confirm")
    cpp = rep.kernel()
    rows = {}
    costs = []
    data = []
    for i, s in enumerate(ext.SPLITS):
        values, cost = cohort(first, last, entries, s, i, cpp)
        rows[s] = table(values, cost)
        data.append(values)
        costs.append(cost)
        np.savez_compressed(rep.STORE / ("single_" + s + ".npz"), cost=cost, **values)
    result = table(score.cross(data), np.mean(costs, axis=0))
    result["fulfillment"] = np.mean(
        [v["fulfillment"] for v in rows.values()], axis=0
    ).tolist()
    save(
        OUT,
        {
            "study": digest(LOCK),
            "n": 24,
            "families": 8,
            "budgets": BUDGETS,
            "calibrations": rep.COUNT,
            "domains": rows,
            "mean": result,
            "donor": DONOR,
            "unit": "Averages per domain. Total charged requests are four times per-domain values.",
            "cost_columns": [
                "eligible",
                "requests",
                "full_labels",
                "success_uniform",
                "success_confident",
            ],
        },
        once=True,
    )
    for a, v in result["scores"].items():
        print(a, np.round([t["average"][1] for t in v], 3))


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        if LOCK.exists() or OUT.exists():
            raise ValueError("Repeated study")
        save(LOCK, pin(), once=True)
    elif sys.argv[1] == "run":
        run()
    else:
        raise ValueError("Expected seal or run")
