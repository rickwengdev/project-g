"""Prospective five-domain macro decision, including non-wins."""

from __future__ import annotations

import csv

import numpy as np

from ...common import digest, read, save
from . import launch, transfer

ARMS = (*transfer.ARMS, "three")
COMPARED = ("base", "guard_mean", "pooled_multi", "guard_hull", "best_guard")
DRAWS = 4000


def score(name):
    base = launch.ROOT / (name + ".npz")
    data = read(launch.LOCK)
    n = data["plan"]["sets"][name]
    with np.load(base, allow_pickle=False) as z:
        y = z["test"]
        repeat = z["test_repeat"]
        index = int(z["counts"][:2].sum())
        x = {k: z[k][index:].astype("f") for k in transfer.NETWORKS}
    if len(y) != len(repeat) or np.any((y < 0) | (y >= n)):
        raise ValueError("Ontology mismatch")
    hits = []
    for i in range(3):
        file = launch.ROOT / f"{name}_{i}_maps.npz"
        r = read(launch.REPORT / f"{name}_{i}.json")
        if (
            r["input"] != digest(base)
            or r["maps"] != digest(file)
            or r["lock"] != digest(launch.LOCK)
        ):
            raise ValueError("Changed affine map")
        with np.load(file, allow_pickle=False) as z:
            models = {
                k: {
                    a: x[k] @ z[k + "_" + a + "_W"] + z[k + "_" + a + "_b"]
                    for a in transfer.ARMS
                }
                for k in x
            }
        masks = []
        for k, rows in models.items():
            rows["three"] = np.mean(
                [v["base"] for m, v in models.items() if m != k], axis=0
            )
            masks.append(np.stack([rows[a].argmax(1) == y for a in ARMS]))
        hits.append(np.stack(masks))
    return np.stack(hits), repeat


def values(a):
    return dict(zip(ARMS, (100 * a).tolist(), strict=True))


def main():
    launch.validate()
    tables = {}
    rng = np.random.default_rng(read(launch.PLAN)["seed"])
    draws = {a: [] for a in COMPARED}
    for k in launch.DATASETS:
        hits, discard = score(k)
        avg = hits.mean(axis=(0, 1))
        row = {
            "n": len(discard),
            "repeated_pixels": int(discard.sum()),
            "accuracy": values(avg.mean(-1)),
            "nonoverlap": values(avg[:, ~discard].mean(-1)),
            "networks": {
                m: values(hits[:, j].mean((0, 2)))
                for j, m in enumerate(transfer.NETWORKS)
            },
            "repetitions": [values(x.mean((0, 2))) for x in hits],
        }
        # One count table over prediction-agreement patterns. A single
        # resample applies to all students, repetitions and competing arms.
        matched = np.stack(
            [avg[ARMS.index("joint_multi")] - avg[ARMS.index(a)] for a in COMPARED],
            axis=1,
        )
        z, c = np.unique(np.rint(12 * matched).astype(int), axis=0, return_counts=True)
        distributions = (
            rng.multinomial(len(matched), c / c.sum(), DRAWS)
            @ z
            * (100.0 / (12 * len(matched)))
        )
        for j, a in enumerate(COMPARED):
            draws[a].append(np.r_[100 * matched[:, j].mean(), distributions[:, j]])
        tables[k] = row
        print(k, row["accuracy"], flush=True)
    result = {}
    for a, groups in draws.items():
        t = np.stack(groups)
        v = t.mean(0)
        left = (t[:, 0].sum() - t[:, 0]) / (len(t) - 1)
        result[a] = {
            "advantage_pp": float(v[0]),
            "ci95": np.quantile(v[1:], [0.025, 0.975]).tolist(),
            "lower3": float(np.quantile(v[1:], 0.05 / 3)),
            "wins": int((t[:, 0] > 0).sum()),
            "drop_one_domain_range": [float(left.min()), float(left.max())],
        }
    path = launch.REPORT / "accuracies.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "student", *ARMS])
        for k, r in tables.items():
            for m, v in r["networks"].items():
                w.writerow([k, m, *[v[a] for a in ARMS]])
    macro = {
        a: float(np.mean([r["accuracy"][a] for r in tables.values()])) for a in ARMS
    }
    save(
        launch.REPORT / "results.json",
        {
            "lock": digest(launch.LOCK),
            "csv": digest(path),
            "scope": "Fixed five source domains, students and three repetitions. The image draws do not represent unseen-dataset or training-seed uncertainty.",
            "macro": macro,
            "per_domain": tables,
            "joint_multi_minus": result,
            "decision": {k: result[k]["lower3"] > 0 for k in COMPARED[:3]},
        },
        once=True,
    )
    print("macro", macro, "contrasts", result, flush=True)


if __name__ == "__main__":
    main()
