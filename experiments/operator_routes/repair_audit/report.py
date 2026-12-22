"""Statistics and decision rules of the plan from the saved confirmation cells.

report confirm   raw.csv (data folder), per_task.csv and result.json (reports folder)
report dev       optimiser choice and arm means on the development tasks (development.json)
"""

import csv
import sys

import numpy as np

from experiments.universal_delta import bench, unseen
from experiments.universal_delta.common import digest, read

from . import cells, score

SEED, DRAWS = 414821, 10000
MAIN = ("clean", "affine", "noise")
ARMS = ("D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8", "D9", "D10", "D11", "D12", "E1", "E2", "E3",
        "E3swap")
CONTRASTS = (("D7", "D4"), ("D7", "D3"), ("D4", "D3"), ("D6", "D4"), ("D8", "D4"), ("D9", "D4"),
             ("D10", "D4"), ("D5", "D4"), ("D2", "D4"), ("D11", "D3"), ("D12", "D4"), ("D10", "D12"),
             ("D9", "D7"), ("D8", "D6"), ("D6", "D3"), ("E1", "D4"), ("E2", "D4"), ("E2", "D7"), ("D0", "D4"), ("D0", "D1"))
VALUES = ("accuracy", "agreement", "kl", "log_logit_vs_D3", "log_logit_vs_D4", "log_layer_vs_D3",
          "log_layer_vs_D4", "over_budget_D3", "over_budget_D4", "accuracy_half_a", "accuracy_half_b")


def load(folder, todo):
    return [read(cells.CACHE / folder / f"{cells.name(*c)}.json") for c in todo]


def measures(views, arm):
    """All metrics of one arm in one cut."""
    get = {v: dict(zip(score.COLUMNS, views[v][arm], strict=True)) for v in views}
    clean = get["clean"]
    row = {"accuracy": 100 * clean["correct"] / clean["count"],
           "agreement": 100 * clean["agree"] / clean["count"], "kl": clean["kl"] / clean["count"]}
    for ref in ("D3", "D4"):
        base = dict(zip(score.COLUMNS, views["clean"][ref], strict=True))
        row[f"log_logit_vs_{ref}"] = score.ratio(clean["logit_sse"], base["logit_sse"])
        row[f"log_layer_vs_{ref}"] = score.ratio(clean["layer_sse"], base["layer_sse"])
        worst = max(get[v]["layer_sse"] / views[v][ref][2] for v in MAIN)
        row[f"over_budget_{ref}"] = 100.0 * (worst > 1.05 + 1.0e-6)
    for half in ("half_a", "half_b"):
        row[f"accuracy_{half}"] = 100 * get[half]["correct"] / get[half]["count"]
    return row


def table(records):
    """One row per arm and cut."""
    return [{"task": r["task"], "network": r["network"], "seed": r["seed"], "layer": layer, "arm": arm,
             **measures(data["views"], arm)}
            for r in records for layer, data in r["layers"].items() for arm in data["views"]["clean"]]


def task_means(rows, tasks, arm, value, where=lambda r: True):
    chosen = [r for r in rows if r["arm"] == arm and where(r)]
    return np.array([np.mean([r[value] for r in chosen if r["task"] == t]) for t in tasks])


def resamples():
    rng = np.random.default_rng(SEED)
    return np.hstack([rng.multinomial(12, np.full(12, 1 / 12), DRAWS) for _ in range(2)])


def interval(difference, draws):
    low, high = np.quantile(draws @ difference / draws.sum(1), [0.025, 0.975])
    return {"mean": float(difference.mean()), "low": float(low), "high": float(high),
            "higher": int((difference > 1e-9).sum()), "lower": int((difference < -1e-9).sum())}


def analyse(records):
    tasks = list(cells.CONFIRM_TASKS)
    assert tasks == [*unseen.UCR, *unseen.UEA] and len(records) == 144
    rows, draws = table(records), resamples()
    arms = {a: {v: float(task_means(rows, tasks, a, v).mean()) for v in VALUES} for a in ARMS}

    def contrast(a, b, value="accuracy", where=lambda r: True, base=None):
        return interval(task_means(rows, tasks, a, value, where)
                        - task_means(rows, tasks, b, base or value, where), draws)

    contrasts = {f"{a}-{b}": contrast(a, b) for a, b in CONTRASTS}
    logits = {f"{a}-{b}": contrast(a, b, "log_logit_vs_D3") for a, b in CONTRASTS if "D0" not in (a, b)}
    kls = {f"{a}-{b}": contrast(a, b, "kl") for a, b in CONTRASTS}

    # Ceilings on halves of the clean test view, always against D4 on the same half.
    held = contrast("E3", "D4", "accuracy_half_b")
    halves = {"E3_seen": contrast("E3", "D4", "accuracy_half_a"), "E3_held": held,
              "swap_seen": contrast("E3swap", "D4", "accuracy_half_b"),
              "swap_held": contrast("E3swap", "D4", "accuracy_half_a"),
              "D0_half_b": contrast("D0", "D4", "accuracy_half_b")}
    both = [0.5 * (task_means(rows, tasks, "E3", f"accuracy_half_{p}")
                   + task_means(rows, tasks, "E3swap", f"accuracy_half_{q}")
                   - task_means(rows, tasks, "D4", "accuracy_half_a")
                   - task_means(rows, tasks, "D4", "accuracy_half_b")) for p, q in ("ba", "ab")]
    halves["held_both_directions"], halves["seen_both_directions"] = (interval(d, draws) for d in both)

    gain = {a: task_means(rows, tasks, a, "log_logit_vs_D3") for a in ("D4", "D6")}
    share = (draws @ gain["D4"]) / (draws @ gain["D6"])
    share = {"estimate": float(gain["D4"].mean() / gain["D6"].mean()),
             "low": float(np.quantile(share, 0.025)), "high": float(np.quantile(share, 0.975)),
             "D4_log_ratio": float(gain["D4"].mean()), "D6_log_ratio": float(gain["D6"].mean())}

    groups = {}
    for family, index in (("UCR", slice(0, 12)), ("UEA", slice(12, 24))):
        for a, b in (("D7", "D4"), ("D7", "D3"), ("D4", "D3")):
            d = (task_means(rows, tasks, a, "accuracy") - task_means(rows, tasks, b, "accuracy"))[index]
            groups[f"{family}:{a}-{b}"] = interval(d, draws[:, index])
    for kind in bench.NETWORKS:
        for layer in bench.LAYERS:
            for a, b in (("D7", "D4"), ("D7", "D3"), ("D4", "D3")):
                groups[f"{kind}_{layer}:{a}-{b}"] = contrast(
                    a, b, where=lambda r, k=kind, n=layer: r["network"] == k and r["layer"] == n)

    cut_cost = contrasts["D0-D1"]["mean"]
    primary = contrasts["D7-D4"]
    decision = {
        "uninformative": cut_cost < 2,
        "cut_cost": cut_cost,
        "recorded_advantage_survives_intercept": primary["low"] > 0,
        "ceiling": ("stop_linear_repair" if held["mean"] <= 0.3 else
                    "room_left" if held["low"] > 1.0 else "between_the_two_rules"),
    }
    return rows, {"arms": arms, "accuracy": contrasts, "log_logit_error": logits, "kl": kls,
                  "halves": halves, "log_gain_share_of_D6_in_D4": share, "groups": groups,
                  "matching": matching(records, ("E2", "E3", "E3swap")), "decision": decision}


def matching(records, arms):
    """Losses of the teacher matching, so that a failed optimisation is visible."""
    result = {}
    for arm in arms:
        logs = [d["log"]["matching"][arm] for r in records for d in r["layers"].values()]
        result[arm] = {k: float(np.mean([g[k] for g in logs if g[k] is not None])) for k in logs[0]}
        for part in ("fit", "stop"):
            change = [score.ratio(g[f"{part}_end"], g[f"{part}_start"]) for g in logs]
            result[arm][f"{part}_median_ratio"] = float(np.exp(np.median(change)))
            result[arm][f"{part}_mean_log_ratio"] = float(np.mean(change))
        result[arm]["kept_the_start"] = int(sum(g["stop_end"] == g["stop_start"] for g in logs))
        result[arm]["diverged"] = int(sum(g["fit_last"] is None for g in logs))
    return result


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def confirm():
    records = load("confirm", cells.confirm_cells())
    rows, result = analyse(records)
    raw = [{"task": r["task"], "network": r["network"], "seed": r["seed"], "layer": layer, "view": view,
            "arm": arm, **dict(zip(score.COLUMNS, v, strict=True))}
           for r in records for layer, d in r["layers"].items()
           for view, arms in d["views"].items() for arm, v in arms.items()]
    write_csv(cells.CACHE / "raw.csv", raw)
    write_csv(cells.OUT / "per_task.csv",
              [{"task": t, "arm": a, **{v: task_means(rows, [t], a, v)[0] for v in VALUES}}
               for t in cells.CONFIRM_TASKS for a in ARMS])
    strengths = [d["log"]["ridge"]["strength"] for r in records for d in r["layers"].values()]
    result |= {"plan": digest(cells.HERE / "PLAN.md"), "freeze": digest(cells.OUT / "freeze.json"),
               "raw": {"path": "data/operator_routes/repair_audit/raw.csv",
                       "sha256": digest(cells.CACHE / "raw.csv"), "rows": len(raw)},
               "gate": read(cells.OUT / "gate.json"),
               "ridge_strengths": {str(s): strengths.count(s) for s in sorted(set(strengths))},
               "cell_seconds": sum(r["seconds"] for r in records),
               "note": "The mixer projection has no bias, so an intercept there adds 24 numbers to the network. "
                       "The feedforward projection already has a bias, which only changes its values."}
    cells.write(cells.OUT / "result.json", result)
    show(result["arms"])
    for part in ("accuracy", "log_logit_error", "kl", "halves", "groups"):
        print(part)
        for k, v in result[part].items():
            print(f"  {k:28s} {v['mean']:+.4f} [{v['low']:+.4f}, {v['high']:+.4f}]  {v['higher']}/{v['lower']}")
    for part in ("log_gain_share_of_D6_in_D4", "matching", "ridge_strengths", "decision", "cell_seconds"):
        print(part, result[part])


def show(arms):
    print("arm | " + " | ".join(VALUES))
    for a, m in arms.items():
        print(a, "|", " | ".join(f"{m[v]:.4f}" for v in VALUES))


def dev():
    records = load("dev", cells.dev_cells())
    rows, tasks = table(records), list(cells.DEV_TASKS)
    names = list(records[0]["layers"]["ff"]["views"]["clean"])
    arms = {a: {v: float(task_means(rows, tasks, a, v).mean()) for v in VALUES} for a in names}
    show(arms)
    logs = matching(records, [a for a in names if a.startswith(("E2", "E3"))])
    for arm, log in logs.items():
        print(arm, {k: round(v, 6) for k, v in log.items()})
    tags = sorted({a.split(":")[1] for a in logs})
    held = {t: np.mean([logs[f"{e}:{t}"]["stop_mean_log_ratio"] for e in ("E2", "E3", "E3swap")]) for t in tags}
    print("held-out KL, mean log ratio to the start:", {t: round(float(v), 4) for t, v in held.items()})
    best = min(held, key=held.get)
    print("chosen optimiser:", best)
    chosen = [d["log"]["ridge"]["strength"] for r in records for d in r["layers"].values()]
    strengths = {str(s): chosen.count(s) for s in sorted(set(chosen))}
    print("ridge", strengths)
    cells.write(cells.OUT / "development.json",
                {"tasks": tasks, "arms": arms, "matching": logs, "optimiser_score": held, "chosen": best,
                 "ridge_strengths": strengths, "cell_seconds": sum(r["seconds"] for r in records)})


if __name__ == "__main__":
    {"confirm": confirm, "dev": dev}[sys.argv[1]]()
