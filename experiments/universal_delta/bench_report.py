"""Compare preserved relative errors and true task performance without conflating them."""

from __future__ import annotations

import csv
import sys

import numpy as np
from scipy.stats import binomtest

from .common import DATA, HERE, OUT, digest, read, save
from .compress import METHODS

LOCK = OUT / "bench_lock.json"
DIRECT = ("naive", "clean", "ols", "mean", "ball", "hull", "joint")
MODES = ("clean", "affine", "noise")
GROUPS = (
    ("conv", "mixer"),
    ("attention", "mixer"),
    ("conv", "ff"),
    ("attention", "ff"),
)


def paired(diff, draws):
    lo, hi = np.quantile(draws @ diff / len(diff), [0.025, 0.975])
    up = int((diff > 1.0e-10).sum())
    down = int((diff < -1.0e-10).sum())
    return {
        "advantage": float(diff.mean()),
        "ci95": [float(lo), float(hi)],
        "positive": up,
        "negative": down,
        "ties": len(diff) - up - down,
        "sign_p": float(binomtest(up, up + down).pvalue) if up + down else 1.0,
    }


def data(names, seed_list, folder):
    pin = digest(LOCK)
    records = {}
    for k in names:
        for b in ("conv", "attention"):
            for seed in seed_list:
                path = folder / f"{k}_{b}_{seed}.json"
                r = read(path)
                if r["lock"] != pin or (r["name"], r["backbone"], r["seed"]) != (
                    k,
                    b,
                    seed,
                ):
                    raise ValueError("Wrong model identity")
                for kind, x in r["layers"].items():
                    if x["params"][1] >= x["params"][0] or x["mac"][1] >= x["mac"][0]:
                        raise ValueError("Cost drift")
                    model = x["fit"]["joint"]
                    if (
                        abs(sum(model["weights"]) - 1) > 1.0e-9
                        or min(model["weights"]) < 0
                    ):
                        raise ValueError("Invalid dual weights")
                    if (
                        model["lower"] > model["upper"] + 1.0e-9
                        or abs(min(model["gains"]) - model["lower"]) > 1.0e-9
                    ):
                        raise ValueError("Unverified lower bound")
                    if any(
                        set(q["layer_error_ratio"]) != set(METHODS)
                        for q in x["evaluation"].values()
                    ):
                        raise ValueError("Missing arms")
                    if (
                        abs(
                            r["layers"]["ff"]["evaluation"]["clean"]["task"]["original"]
                            - r["layers"]["mixer"]["evaluation"]["clean"]["task"][
                                "original"
                            ]
                        )
                        > 1.0e-7
                    ):
                        raise ValueError("Source mismatch")
                    records[(k, b, kind, seed)] = x
    return records


def get(d, name):
    args = d["evaluation"]
    if name == "worst":
        return [
            max(z["layer_error_ratio"][key] for z in args.values()) for key in DIRECT
        ]
    if name == "network":
        return [args["clean"]["network_mse"][key] for key in DIRECT]
    if name == "clean_error":
        return [args["clean"]["layer_error_ratio"][key] for key in DIRECT]
    return [args[name]["task"][k] for k in ("original", *DIRECT)]


def stats(r, names, group, seeds, draws):
    values = [x for (_, b, l, _), x in r.items() if (b, l) in group]
    out = {}
    for field in ("worst", "clean_error", "network", *MODES):
        arms = ("original", *DIRECT) if field in MODES else DIRECT
        outcomes = np.asarray(
            [
                [get(r[n, b, l, seed], field) for b, l in group for seed in seeds]
                for n in names
            ]
        )
        if not np.isfinite(outcomes).all():
            raise ValueError("Nonfinite result")
        task_mean = outcomes.mean(1)
        means = task_mean.mean(0)
        fields = {
            "mean": dict(zip(arms, means.tolist(), strict=True)),
            "by_task": {
                k: dict(zip(arms, row.tolist(), strict=True))
                for k, row in zip(names, task_mean, strict=True)
            },
        }
        if draws is not None:
            effect = {}
            direction = 1 if field in MODES else -1
            for i, other in enumerate(arms[:-1]):
                d = (task_mean[:, -1] - task_mean[:, i]) * direction
                effect[other] = paired(d, draws)
            fields["joint_vs"] = effect
        out[field] = fields
    out.update(
        count=len(values),
        accepted=sum(x["fit"]["joint"]["status"] == "accepted" for x in values),
        min_calibrated_gain=min(x["fit"]["joint"]["lower"] for x in values),
        max_dual_gap=max(x["fit"]["joint"]["gap"] for x in values),
        max_retained_channel_difference=max(
            x["input_error_after_pruning"] for x in values
        ),
        median_model_mac_saved_pct=float(
            100 * np.median([1 - x["mac"][1] / x["mac"][0] for x in values])
        ),
        median_params_saved_pct=float(
            100 * np.median([1 - x["params"][1] / x["params"][0] for x in values])
        ),
    )
    return out


def report(extra):
    lock = read(LOCK)
    seeds = lock["seeds"]
    names = lock["other" if extra else "ucr"]
    if not extra and len(names) != 35:
        raise ValueError("Incomplete panel")
    rows = data(names, seeds, DATA / "bench")
    label = "other" if extra else "ucr"
    outfile = OUT / f"bench_{label}.csv"
    with outfile.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "dataset",
                "seed",
                "backbone",
                "removed_from",
                "method",
                "cost_original",
                "cost_narrow",
                "max_layer_error_ratio",
                "network_logit_mse",
                "clean",
                "affine",
                "noise",
                "metric",
            ]
        )
        for (k, b, g, s), x in sorted(rows.items()):
            for i, a in enumerate(("original", *DIRECT)):
                writer.writerow(
                    [
                        k,
                        s,
                        b,
                        g,
                        a,
                        *x["mac"],
                        get(x, "worst")[i - 1] if i else 0,
                        get(x, "network")[i - 1] if i else 0,
                        *[get(x, m)[i] for m in MODES],
                        "mae_years" if k == "age" else "accuracy_pct",
                    ]
                )
    result = {
        "lock": digest(LOCK),
        "analysis": digest(__file__),
        "data": digest(outfile),
        "datasets": len(names),
        "seeded_source_models": len(rows) // 2,
        "physical_interventions": len(rows),
        "scope": "Original models trained with labels, three-condition post-training reconstruction with unlabeled samples. Every task is held out for scoring only at the observation level; archive data are known development datasets.",
        "definition": "worst = maximum of three held-out layer squared error ratios to naive pruning (lower is better); positive paired advantage favors joint. Accuracy in %, age in years. Paired resampling units are the datasets after averaging seeds and intervention groups, 4000 draws. No multiple-testing claim.",
    }
    groups = {"all": GROUPS, **{f"{b}_{l}": [(b, l)] for b, l in GROUPS}}
    if extra:
        result["sets"] = {}
        for n in names:
            part = {k: x for k, x in rows.items() if k[0] == n}
            result["sets"][n] = {
                g: stats(part, [n], q, seeds, None) for g, q in groups.items()
            }
            print(n, result["sets"][n]["all"]["clean"]["mean"])
    else:
        seed = read(HERE / "plan.json")["boot"]
        draws = np.random.default_rng(seed).multinomial(
            len(names), np.ones(len(names)) / len(names), 4000
        )
        result["sets"] = {
            g: stats(rows, names, q, seeds, draws) for g, q in groups.items()
        }
        for label0, v in result["sets"].items():
            print(label0, v["worst"]["mean"], v["worst"]["joint_vs"]["mean"])
    save(OUT / f"bench_{label}.json", result)


if __name__ == "__main__":
    report(sys.argv[1] == "extra")
