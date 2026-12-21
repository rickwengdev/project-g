"""Re-evaluate the lost MobileNet channels without changing the test graph."""

from __future__ import annotations

import csv
import sys
from time import perf_counter

import numpy as np

from ...common import digest, read, save
from . import collect
from . import operator as op

ROOT = collect.ROOT
REPORT = collect.REPORT
LOCK = REPORT / "protocol.json"
PLAN = collect.HERE / "plan.json"


def fingerprints():
    return {
        p.name: digest(p)
        for p in (
            PLAN,
            collect.HERE / "operator.py",
            collect.HERE / "run.py",
            collect.HERE / "features.py",
            collect.HERE / "collect.py",
            collect.HERE.parents[1] / "prior.py",
            collect.HERE.parents[1] / "solver.py",
        )
    }


def load():
    receipt = read(REPORT / "features.json")["receipt"]
    f = ROOT / "calibration.npz"
    if receipt["calibration"] != digest(f) or fingerprints() != read(LOCK)["sources"]:
        raise ValueError("Change after lock")
    with np.load(f) as z:
        params = {k: z[k] for k in z.files if k not in ("stl", "mix")}
        train = {k: z[k] for k in ("stl", "mix")}
    return params, train


def train():
    p, sets = load()
    pooled = op.distribution(p)
    local = op.distribution(p, 1.0)
    with np.load(collect.study.WORK / (collect.MODEL + ".npz")) as z:
        reference = z["indices"]
    records = {}
    for domain, x in sets.items():
        fit = x[:, : op.COUNT]
        moment = op.gram(fit)
        masks = op.masks(fit, p, moment, pooled, local)
        if domain == "stl":
            np.testing.assert_array_equal(reference, masks["energy"])
        for tag, ids in masks.items():
            now = perf_counter()
            key = domain + "_" + tag
            results, audit = op.corrections(p, moment, pooled, local, ids)
            best, score = op.pick(p, x, ids, results)
            dest = ROOT / (key + ".npz")
            np.savez(dest, ids=ids, **results)
            records[key] = {
                "domain": domain,
                "mask": tag,
                "best": best,
                "names": list(results),
                "retained_vs_first": len(set(ids) & set(reference)),
                "cost": score,
                "proof": audit,
                "sha": digest(dest),
            }
            print("fit", key, best, round(perf_counter() - now, 2), flush=True)
    save(
        REPORT / "fit.json",
        {
            "records": records,
            "protocol": digest(LOCK),
            "calibration": digest(ROOT / "calibration.npz"),
        },
        once=True,
    )


def logit_measure(p, x, truth, ids, W, full):
    labels = []
    errors = []
    for i in range(0, len(x), 512):
        y = op.head(p, x[i : i + 512, ids], W)
        err = y - full[i : i + len(y)]
        errors.append(
            np.mean((err - err.mean(1, keepdims=True)).astype("d") ** 2, axis=1)
        )
        labels.append(y.argmax(1))
    pred = np.concatenate(labels)
    return np.column_stack(
        [pred == truth, pred == full.argmax(1), np.concatenate(errors)]
    )


def evaluate():
    rec = read(REPORT / "fit.json")
    p, _ = load()
    check = ROOT / "validation.npz"
    if (
        rec["protocol"] != digest(LOCK)
        or digest(check) != read(REPORT / "features.json")["receipt"]["test"]
    ):
        raise ValueError("Changed inputs")
    with np.load(check) as z:
        x, y = z["z"], z["y"]
        ref = z["reference"]
    full = op.head(p, x, p["hidden_w"])
    if np.sum(full.argmax(1) != ref) > 1:
        raise ValueError("Classifier replay mismatch")
    results = {}
    rows = []
    per = {}
    for name, meta in rec["records"].items():
        f = ROOT / (name + ".npz")
        if digest(f) != meta["sha"]:
            raise ValueError("Fit changed")
        results[name] = {}
        per[name] = {}
        with np.load(f) as z:
            ids = z["ids"]
            for a in meta["names"]:
                v = logit_measure(p, x, y, ids, z[a], full)
                per[name][a] = v
                r = {
                    "accuracy": 100 * v[:, 0].mean(),
                    "agreement": 100 * v[:, 1].mean(),
                    "output_mse": v[:, 2].mean(),
                }
                results[name][a] = r
                rows.append(
                    [
                        meta["domain"],
                        meta["mask"],
                        a,
                        *r.values(),
                        meta["retained_vs_first"],
                        a == meta["best"],
                    ]
                )
        per[name]["guard"] = per[name][meta["best"]]
        results[name]["guard"] = results[name][meta["best"]]
        print(
            name,
            [
                round(float(results[name][k]["accuracy"]), 2)
                for k in (
                    "naive",
                    "ols",
                    "ridge10",
                    "pooled_gaussian",
                    "mean",
                    "joint",
                    "guard",
                )
            ],
            flush=True,
        )
    t = REPORT / "diagnostics.csv"
    with t.open("w", newline="") as stream:
        c = csv.writer(stream)
        c.writerow(
            [
                "calibration",
                "mask",
                "method",
                "accuracy_pct",
                "agreement_pct",
                "logit_mse",
                "channels_common",
                "selected",
            ]
        )
        c.writerows(rows)
    baseline = read(collect.study.REPORT / "result.json")["networks"][collect.MODEL]
    for a in ("naive", "ols", "ridge"):
        np.testing.assert_allclose(
            results["stl_energy"][a]["accuracy"], baseline[a]["top1"], atol=0.011
        )
    # A fixed set of post-hoc contrasts, ignoring the best observed test row.
    pairs = [
        ("mix_energy", "ols", "stl_energy", "ols"),
        ("mix_obs", "ols", "mix_energy", "ols"),
        ("stl_prior_energy", "pooled_gaussian", "stl_energy", "ols"),
        ("stl_prior_obs", "pooled_gaussian", "stl_prior_energy", "pooled_gaussian"),
        ("mix_mix_obs", "joint", "mix_obs", "ols"),
        ("mix_mix_obs", "joint", "mix_mix_obs", "mean"),
        ("mix_mix_obs", "guard", "mix_mix_obs", "joint"),
        ("stl_energy", "joint", "stl_energy", "ridge10"),
        ("mix_energy", "joint", "mix_energy", "ridge10"),
        ("mix_energy", "joint", "mix_energy", "mean"),
    ]
    rng = np.random.default_rng(187)
    comparisons = {}
    for u, a, v, b in pairs:
        difference = per[u][a][:, 0] - per[v][b][:, 0]
        z, count = np.unique(difference, return_counts=True)
        sims = 100 * rng.multinomial(len(x), count / len(x), 10000) @ z / len(x)
        comparisons[f"{u}/{a} - {v}/{b}"] = {
            "difference": float(100 * difference.mean()),
            "ci95": np.quantile(sims, [0.025, 0.975]).tolist(),
        }
    save(
        REPORT / "diagnostics.json",
        {
            "fit": digest(REPORT / "fit.json"),
            "csv": digest(t),
            "protocol": digest(LOCK),
            "cases": len(rows),
            "original_top1": float(100 * np.mean(ref == y)),
            "reference_disagreements": int(np.sum(full.argmax(1) != ref)),
            "scope": "Exploratory same V2 labels, fixed masks and operators fitted without V2 labels. Pointwise image intervals do not account for retained-channel selection, calibration sets or earlier inspections.",
            "scores": results,
            "comparisons": comparisons,
        },
        once=True,
    )


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        if LOCK.exists() or (REPORT / "fit.json").exists():
            raise FileExistsError("Existing study")
        save(LOCK, {"sources": fingerprints(), "plan": read(PLAN)}, once=True)
    elif sys.argv[1] == "fit":
        train()
    elif sys.argv[1] == "score":
        evaluate()
    else:
        raise ValueError("seal, fit or score")
