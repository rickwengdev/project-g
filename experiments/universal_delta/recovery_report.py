"""Audit the post-hoc safety controls. Resample tasks, never individual rows."""

import csv
from collections import Counter

import numpy as np

from .common import DATA, HERE, OUT, digest, read, save

LOCK = OUT / "recovery_lock.json"
FOLDER = DATA / "recovery"
COLUMNS = (
    "max_layer",
    "mean_logit",
    "max_logit",
    "accuracy",
    "agreement",
    "shift_agreement",
    "budget_violated",
    "output_regression",
    "all_conditions_improved",
)


def summarize(row, arm):
    stats = row["stats"]
    vals = {s: y[arm] for s, y in stats.items()}
    layer = np.array(
        [
            d["layer_sse"] / max(1.0e-16, stats[s]["ols"]["layer_sse"])
            for s, d in vals.items()
        ]
    )
    task = np.array(
        [
            d["logit_sse"] / max(1.0e-16, stats[s]["ols"]["logit_sse"])
            for s, d in vals.items()
        ]
    )
    result = dict(
        zip(
            COLUMNS,
            (
                float(layer.max()),
                float(task.mean()),
                float(task.max()),
                vals["clean"]["accuracy"],
                vals["clean"]["agreement"],
                float(np.mean([d["agreement"] for d in vals.values()])),
                100.0 * float(layer.max() > 1.05 + 1.0e-6),
                100.0 * float(task.mean() > 1.0 + 1.0e-6),
                100.0 * float(task.max() < 1.0 - 1.0e-6),
            ),
            strict=True,
        )
    )
    result["sse"] = float(sum(d["logit_sse"] for d in vals.values()))
    result["calib_step"] = row["fit"]["arms"].get(arm, {}).get("step")
    return result


def group(rows, arms, keys, w):
    pooled = {}
    sample = {}
    for a in arms:
        d = {}
        for name in COLUMNS:
            arr = np.array(
                [
                    np.mean([r["metrics"][a][name] for r in rows if r["name"] == k])
                    for k in keys
                ]
            )
            d[name] = arr
        sample[a] = d
        pooled[a] = {n: float(x.mean()) for n, x in d.items()}
        pooled[a]["pooled_sse_ratio"] = sum(r["metrics"][a]["sse"] for r in rows) / sum(
            r["metrics"]["ols"]["sse"] for r in rows
        )
        pooled[a]["positive_steps"] = sum(
            (r["metrics"][a]["calib_step"] or 0) > 0 for r in rows
        )
    contrasts = {}
    for a, b in [
        ("joint_gate", "mean_gate"),
        ("bounded", "radial"),
        ("bounded", "joint_gate"),
        ("bounded", "ols"),
        ("bounded", "mean_gate"),
    ]:
        summary = {}
        for name in COLUMNS:
            d = sample[a][name] - sample[b][name]
            q = np.quantile(w @ d / len(keys), [0.025, 0.975])
            summary[name] = {
                "difference": float(d.mean()),
                "ci95": q.tolist(),
                "higher": int((d > 1.0e-9).sum()),
                "lower": int((d < -1.0e-9).sum()),
            }
        contrasts[a + "-" + b] = summary
    return {
        "cases": len(rows),
        "arms": pooled,
        "contrasts": contrasts,
        "max_gap": max(r["gap"] for r in rows),
        "max_physical_error": max(r["physical"] for r in rows),
        "median_mac_saving_pct": float(np.median([r["saved"] for r in rows])),
        "status": dict(Counter(r["status"] for r in rows)),
        "max_training_ratio": max(r["max_training_ratio"] for r in rows),
    }


def main():
    config = read(LOCK)
    panel = read(OUT / "projection_lock.json")
    keys = panel["keys"]
    pins = digest(LOCK)
    data = []
    for k in keys:
        for kind in panel["networks"]:
            for s in panel["seeds"]:
                d = read(FOLDER / f"{k}_{kind}_{s}.json")
                if (d["task"], d["kind"], d["seed"], d["lock"]) != (k, kind, s, pins):
                    raise ValueError("Provenance error")
                for l in panel["layers"]:
                    for cut in config["cuts"]:
                        r = d["trials"][l + "_" + cut]
                        t = r["fit"]["bounded"]
                        if (
                            min(t["slack"]) < -1.0e-8
                            or t["gap"] < 0
                            or abs(sum(t["mix"]) - 1) > 1.0e-8
                            or min(t["multipliers"]) < 0
                            or min(t["gain"]) < -1.0e-10
                        ):
                            raise ValueError("Invalid numerical certificate")
                        max_ratio = max(
                            max(r["fit"]["arms"][m]["calibration_layer_ratios"])
                            for m in ("bounded", "radial")
                        )
                        if max_ratio > 1.0 + config["budget"] + 1.0e-7:
                            raise ValueError("Unverified constraint")
                        data.append(
                            {
                                "name": k,
                                "kind": kind,
                                "layer": l,
                                "seed": s,
                                "cut": cut,
                                "gap": t["gap"],
                                "status": t["status"],
                                "physical": r["max_physical_error"],
                                "saved": 100 * (1 - r["mac"][1] / r["mac"][0]),
                                "max_training_ratio": max_ratio,
                                "metrics": {
                                    m: summarize(r, m) for m in config["methods"]
                                },
                            }
                        )
    f = OUT / "recovery.csv"
    with f.open("w", newline="") as dest:
        wr = csv.writer(dest)
        wr.writerow(
            [
                "dataset",
                "network",
                "seed",
                "intervention",
                "cut",
                "method",
                "mac_saved_pct",
                *COLUMNS,
                "step",
                "output_sse",
            ]
        )
        for row in data:
            for key, v in row["metrics"].items():
                wr.writerow(
                    [
                        row["name"],
                        row["kind"],
                        row["seed"],
                        row["layer"],
                        row["cut"],
                        key,
                        row["saved"],
                        *[v[m] for m in COLUMNS],
                        v["calib_step"],
                        v["sse"],
                    ]
                )
    w = np.random.default_rng(82071).multinomial(
        len(keys), np.full(len(keys), 1 / len(keys)), 10000
    )
    out = {}
    for cut in config["cuts"]:
        rows = [r for r in data if r["cut"] == cut]
        out[cut] = {"all": group(rows, config["methods"], keys, w)}
        for b in panel["networks"]:
            for l in panel["layers"]:
                out[cut][b + "_" + l] = group(
                    [r for r in rows if r["kind"] == b and r["layer"] == l],
                    config["methods"],
                    keys,
                    w,
                )
        print(cut, out[cut]["all"]["arms"]["bounded"], flush=True)
    save(
        OUT / "recovery.json",
        {
            "lock": pins,
            "analysis": digest(HERE / "recovery_report.py"),
            "csv": digest(f),
            "datasets": len(keys),
            "scope": "Post-hoc, repeated 20 tasks. Differences are signed first minus second, lower is better for errors and violation rates. Budget applies to calibration views only. Equal-dataset resampling, pointwise intervals.",
            "data": out,
        },
    )


if __name__ == "__main__":
    main()
