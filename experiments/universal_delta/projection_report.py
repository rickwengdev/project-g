"""Paired dataset-level analysis of the 20 additional tasks."""

import csv
from pathlib import Path

import numpy as np

from .common import DATA, HERE, OUT, digest, read, save

STORE = DATA / "projection"
LOCK = OUT / "projection_lock.json"
PRIMARY = (
    ("worst_layer", "joint_light", "ols"),
    ("avg_logit", "gated", "ols"),
    ("accuracy", "gated", "ols"),
)
EXTRA = (
    ("worst_layer", "joint_light", "mean_light"),
    ("worst_layer", "joint", "mean"),
    ("avg_logit", "task_joint", "task_mean"),
    ("avg_logit", "gated", "task_joint"),
    ("avg_logit", "task_joint", "ols"),
    ("accuracy", "task_joint", "ols"),
    ("accuracy", "joint_light", "ols"),
    ("accuracy", "gated", "naive"),
    ("accuracy", "gated", "original"),
    ("worst_layer", "gated", "ols"),
)


def interval(z, w):
    draws = w @ z / len(z)
    return {
        "mean": float(z.mean()),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "lower3": float(np.quantile(draws, 0.05 / 3)),
        "wins": int(sum(z > 1.0e-9)),
        "losses": int(sum(z < -1.0e-9)),
        "ties": int(sum(np.abs(z) <= 1.0e-9)),
    }


def read_all(c):
    filehash = digest(LOCK)
    data = []
    for k in c["keys"]:
        for b in c["networks"]:
            for seed in c["seeds"]:
                p = STORE / f"{k}_{b}_{seed}.json"
                d = read(p)
                if (
                    d["lock"] != filehash
                    or d["dataset"] != k
                    or d["seed"] != seed
                    or d["network"] != b
                    or set(d["layers"]) != set(c["layers"])
                ):
                    raise ValueError("Source mismatch")
                for layer, r in d["layers"].items():
                    if set(r["measurements"]) != set(c["conditions"]):
                        raise ValueError("Bad conditions")
                    if not (
                        r["params"][0] > r["params"][1] and r["mac"][0] > r["mac"][1]
                    ):
                        raise ValueError("Unexpected physical cost")
                    row = {
                        "dataset": k,
                        "backbone": b,
                        "seed": seed,
                        "layer": layer,
                        "step": r["calibration"]["step"],
                        "max_physical_gap": r["max_physical_gap"],
                        "mac_saving_pct": 100 * (1 - r["mac"][1] / r["mac"][0]),
                        "methods": {},
                    }
                    for arm in c["arms"]:
                        vals = r["measurements"]
                        score = [vals[g][arm] for g in c["conditions"]]
                        row["methods"][arm] = {
                            "worst_layer": max(q["layer_ratio"] for q in score),
                            "avg_logit": float(
                                np.mean([q["logit_fraction"] for q in score])
                            ),
                            "accuracy": vals["clean"][arm]["accuracy_pct"],
                            "mean_accuracy": float(
                                np.mean([q["accuracy_pct"] for q in score])
                            ),
                        }
                    data.append(row)
    return data


def summarize(c, rows, w):
    methods = c["arms"]
    keys = c["keys"]
    grouped = {k: [r for r in rows if r["dataset"] == k] for k in keys}
    if len({len(v) for v in grouped.values()}) != 1:
        raise ValueError("Unbalanced experiment")
    columns = ("worst_layer", "avg_logit", "accuracy", "mean_accuracy")
    scores = {
        field: {
            a: np.asarray(
                [np.mean([r["methods"][a][field] for r in grouped[k]]) for k in keys]
            )
            for a in methods
        }
        for field in columns
    }
    d = {
        "accepted": sum(r["step"] > 0 for r in rows),
        "n": len(rows),
        "max_physical_difference": max(r["max_physical_gap"] for r in rows),
        "median_mac_saved_pct": float(np.median([r["mac_saving_pct"] for r in rows])),
        "means": {
            m: {a: float(v.mean()) for a, v in y.items()} for m, y in scores.items()
        },
    }
    if not np.allclose(scores["avg_logit"]["ols"], 1.0):
        raise ValueError("Degenerate OLS denominator")
    for field, a, b in (*PRIMARY, *EXTRA):
        s = scores[field]
        effect = (s[a] - s[b]) * (1 if field == "accuracy" else -1)
        d[f"{field} {a} vs {b}"] = interval(effect, w)
    d["decision"] = {
        f"{field} {a} vs {b}": d[f"{field} {a} vs {b}"]["lower3"] > 0
        for field, a, b in PRIMARY
    }
    return d


def main():
    c = read(LOCK)
    if digest(Path(__file__)) != c["files"]["projection_report.py"]:
        raise ValueError("Changed analysis")
    rows = read_all(c)
    n = len(c["keys"])
    w = np.random.default_rng(read(HERE / "projection.json")["seed"]).multinomial(
        n, np.full(n, 1.0 / n), 10000
    )
    p = OUT / "projection.csv"
    with p.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "dataset",
                "network",
                "seed",
                "layer",
                "accepted_step",
                "method",
                "worst_relative_error",
                "mean_output_drift_relative_to_ols",
                "raw_accuracy_pct",
                "mean_accuracy_pct",
            ]
        )
        for r in rows:
            for arm, m in r["methods"].items():
                writer.writerow(
                    [
                        r["dataset"],
                        r["backbone"],
                        r["seed"],
                        r["layer"],
                        r["step"],
                        arm,
                        *m.values(),
                    ]
                )
    result = {
        "lock": digest(LOCK),
        "csv": digest(p),
        "scope": "20 public archives, fixed-split audit. Primary decisions apply only to the overall row. Positive contrast favors first method. Summary units are datasets, not individual predictions. Other subgroups and comparisons descriptive.",
        "all": summarize(c, rows, w),
        "groups": {},
    }
    for b in c["networks"]:
        for l in c["layers"]:
            result["groups"][b + "_" + l] = summarize(
                c, [r for r in rows if r["backbone"] == b and r["layer"] == l], w
            )
    save(OUT / "projection.json", result)
    print(result["all"]["decision"], flush=True)


if __name__ == "__main__":
    main()
