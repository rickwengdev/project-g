"""Summarize the third archive study; resampling unit is a full task."""

import csv
from collections import defaultdict

import numpy as np

from .common import DATA, OUT, digest, read, save


def metrics(views, arm):
    main = [views[s] for s in ("clean", "affine", "noise")]
    stress = views["stress"]

    def relative(case, key):
        return case[arm][key] / max(1.0e-16, case["ols"][key])

    out = [relative(t, "logit_sse") for t in main]
    cost = [relative(t, "layer_sse") for t in main]
    return {
        "accuracy": main[0][arm]["accuracy"],
        "agreement": main[0][arm]["agreement"],
        "shifted_accuracy": np.mean([z[arm]["accuracy"] for z in main[1:]]),
        "logit": np.mean(out),
        "worst_logit": max(out),
        "layer": max(cost),
        "violation": 100.0 * (max(cost) > 1.05 + 1.0e-6),
        "regression": 100.0 * (np.mean(out) > 1.0 + 1.0e-6),
        "stress_accuracy": stress[arm]["accuracy"],
        "stress_logit": relative(stress, "logit_sse"),
        "stress_layer": relative(stress, "layer_sse"),
        "stress_violation": 100.0 * (relative(stress, "layer_sse") > 1.05 + 1.0e-6),
        "sum_sse": sum(t[arm]["logit_sse"] for t in main),
    }


def paired(d, boot):
    q = np.quantile(boot @ d / len(d), [0.0125, 0.025, 0.975, 0.9875])
    return {
        "mean": float(d.mean()),
        "ci95": q[[1, 2]].tolist(),
        "lo4": float(q[0]),
        "hi4": float(q[3]),
        "positive": int((d > 1.0e-9).sum()),
        "negative": int((d < -1.0e-9).sum()),
    }


def summary(block, keys, config, boot):
    arms = config["arms"]
    data = {a: {k: [] for k in keys} for a in arms}
    for r in block:
        data[r["arm"]][r["dataset"]].append(r)
    m = {a: {} for a in arms}
    series = {a: {} for a in arms}
    for a in arms:
        for name in (
            "accuracy",
            "agreement",
            "shifted_accuracy",
            "logit",
            "worst_logit",
            "layer",
            "violation",
            "regression",
            "stress_accuracy",
            "stress_logit",
            "stress_layer",
            "stress_violation",
            "sum_sse",
            "accepted",
        ):
            x = np.array([np.mean([p[name] for p in data[a][k]]) for k in keys])
            series[a][name] = x
            m[a][name] = float(x.mean())
    for a in arms:
        m[a]["pooled_sse"] = m[a]["sum_sse"] / m["ols"]["sum_sse"]
    tests = []
    for a, b, n, s in config["primary"]:
        r = paired(s * (series[a][n] - series[b][n]), boot)
        tests.append(
            {"a": a, "b": b, "metric": n, "sign": s, "passed": r["lo4"] > 0, **r}
        )
    extras = {}
    for a, b in [("subset_joint", x) for x in arms if x != "subset_joint"] + [
        ("bounded", "ols"),
        ("bounded", "bounded_mean"),
        ("bounded", "radial"),
        ("buffer", "bounded"),
    ]:
        extras[a + "-" + b] = {
            n: paired(t - series[b][n], boot) for n, t in series[a].items()
        }
    return {
        "cases": len(block) // len(arms),
        "arms": m,
        "primary": tests,
        "descriptive": extras,
    }


def main():
    lock = OUT / "subset_lock.json"
    config = read(lock)
    folders = DATA / "subset_recovery"
    panel = read(OUT / "unseen.json")
    records = []
    costs = []
    errors = []
    gaps = defaultdict(list)
    for task, entry in panel.items():
        for b in config["networks"]:
            for seed in config["seeds"]:
                r = read(folders / f"{task}_{b}_{seed}.json")
                if (
                    r["lock"] != digest(lock)
                    or r["task"] != task
                    or r["seed"] != seed
                    or r["network"] != b
                ):
                    raise ValueError("Mismatched receipt")
                for layer in config["layers"]:
                    t = r["layers"][layer]
                    errors.append(t["peak"])
                    costs.append(100 * (1 - t["mac"][1] / t["mac"][0]))
                    for a in ("subset_mean", "subset_joint"):
                        gaps[a].append(t["fit"][a]["gap"])
                    for a in config["arms"]:
                        v = t["fit"]["arms"].get(a, {})
                        if a.startswith("subset") and v["worst_surplus"] > 1.0e-11:
                            raise ArithmeticError("Unaudited subset excess")
                        records.append(
                            {
                                "dataset": task,
                                "family": entry["group"],
                                "network": b,
                                "seed": seed,
                                "layer_type": layer,
                                "arm": a,
                                "mac_reduction": costs[-1],
                                "step": v.get("step"),
                                "accepted": 100.0 * (v.get("step", 0) > 0),
                                "surplus": v.get("worst_surplus"),
                                **metrics(t["views"], a),
                            }
                        )
    path = OUT / "subset.csv"
    with path.open("w", newline="") as dest:
        w = csv.DictWriter(dest, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    rng = np.random.default_rng(
        read("experiments/universal_delta/robust_plan.json")["bootstrap"]
    )
    n = 12
    w = np.hstack([rng.multinomial(n, np.full(n, 1 / n), 10000) for _ in range(2)])
    keys = list(panel)
    assert [panel[k]["group"] for k in keys] == ["UCR"] * 12 + ["UEA"] * 12
    report = {"all": summary(records, keys, config, w)}
    for f, offset in [("UCR", 0), ("UEA", 12)]:
        report[f] = summary(
            [t for t in records if t["family"] == f],
            keys[offset : offset + 12],
            config,
            w[:, offset : offset + 12],
        )
    for b in config["networks"]:
        for l in config["layers"]:
            report[b + "_" + l] = summary(
                [t for t in records if t["network"] == b and t["layer_type"] == l],
                keys,
                config,
                w,
            )
    output = {
        "lock": digest(lock),
        "csv": digest(path),
        "groups": report,
        "task_count": len(panel),
        "sources": len(costs) // 2,
        "mac_saved_pct": np.quantile(costs, [0, 0.5, 1]).tolist(),
        "physical_error": max(errors),
        "gaps": {
            a: {
                "max": max(x),
                "median": float(np.median(x)),
                "optimal_at_1e7": int((np.array(x) <= 1.0e-7).sum()),
            }
            for a, x in gaps.items()
        },
        "scope": "Differences in primary are signed so positive favors the first arm. One-sided .05/4 correction on four tests over all 24 tasks. Other contrasts are raw A-B. Descriptive secondary analyses including stress and all subgroups. Draws are conditional on this task collection, not an independent population guarantee.",
    }
    save(OUT / "subset.json", output, once=True)
    for p in report["all"]["primary"]:
        print(p)


if __name__ == "__main__":
    main()
