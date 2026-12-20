"""Verify completeness and recompute all panel metrics before testing hypotheses."""

import hashlib
import json
import math

import numpy as np

from .data import CACHE, HERE, MODES, OUT, PROTOCOL, ROOT, SEEDS, TASKS

D = CACHE / "trials"
ALL = [*MODES, "mamba", "minirocket"]
DIGEST = hashlib.sha256((HERE / "protocol.json").read_bytes()).hexdigest()


def check(task, mode, width=24):
    x = []
    for seed in SEEDS:
        suffix = "" if mode == "minirocket" else "_" + str(width)
        file = D / f"{task}_{seed}_{mode}{suffix}.json"
        record = json.loads(file.read_text())
        if (record["dataset"], record["mode"], record["seed"]) != (task, mode, seed):
            raise ValueError(file)
        if mode != "minirocket" and (record["width"] != width or record["protocol"] != DIGEST):
            raise ValueError("Wrong protocol or width: " + str(file))
        if task == "ford":
            with np.load(ROOT / "data/cross/input_ford.npz") as z:
                y = z["labels"]
        else:
            with np.load(CACHE / (task + ".npz")) as z:
                y = z["yt"]
        pred = np.load(file.with_suffix(".npy"))
        if pred.shape != y.shape or len(y) != record["test"] or (pred == y).sum() != record["correct"]:
            raise ValueError("Incorrect denominator or correct count: " + str(file))
        x.append(record)
    vals = np.array([r["correct"] / r["test"] for r in x])
    return {"mean": float(vals.mean()), "std": float(vals.std(ddof=1)), "runs": x}


def contrast(x):
    delta = np.round(np.asarray(x), 13)
    n = len(delta)
    seed = 1729
    sampler = np.random.default_rng(seed).integers(n, size=(20000, n))
    lo, hi = np.quantile(delta[sampler].mean(1), [0.025, 0.975])
    pos = int((delta > 0).sum())
    neg = int((delta < 0).sum())
    k = pos + neg
    p = min(1.0, 2 * sum(math.comb(k, i) for i in range(min(pos, neg) + 1)) / 2**k)
    return {
        "mean_pp": float(100 * delta.mean()),
        "ci95_pp": [float(lo * 100), float(hi * 100)],
        "wins": pos,
        "ties": n - k,
        "losses": neg,
        "sign_p": p,
        "bootstrap_tasks": n,
        "resamples": 20000,
    }


def main():
    anchor = "anchored"
    rows = {t: {mode: check(t, mode) for mode in ALL} for t in TASKS}
    means = {m: float(np.mean([r[m]["mean"] for r in rows.values()])) for m in ALL}
    comparisons = {
        m: contrast([r[anchor]["mean"] - r[m]["mean"] for r in rows.values()])
        for m in ALL
        if m != anchor
    }
    panel = PROTOCOL["scale_check"]
    scale = {
        t: {str(w): {m: check(t, m, w) for m in panel["modes"]} for w in [12, 24, 48]}
        for t in panel["tasks"]
    }
    beta = np.array([run["beta"] for t in TASKS for run in rows[t][anchor]["runs"]])
    summary = {
        "protocol_sha256": DIGEST,
        "macro": means,
        "anchored_minus": comparisons,
        "cross_minus_equal": contrast([r["cross"]["mean"] - r["equal"]["mean"] for r in rows.values()]),
        "beta_abs_quantiles": np.percentile(abs(beta), [10, 50, 90]).tolist(),
        "beta_negative_fraction": float((beta < 0).mean()),
        "datasets": rows,
        "scale": scale,
        "exploratory_ford": check("ford", "minirocket"),
    }
    (OUT / "transfer.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(
        means,
        comparisons["equal"],
        summary["cross_minus_equal"],
        summary["beta_abs_quantiles"],
        summary["exploratory_ford"]["mean"],
    )


if __name__ == "__main__":
    main()
