"""Recompute all ablations after removing *every* shared 224x224 RGB digest."""

from __future__ import annotations

import csv
from collections import defaultdict

import numpy as np

from ...common import digest, read, save
from . import directed, launch, report

CONDITIONS = ("all", "unique_only", "drop_conflicts_collapse")
BLOCKS = (
    (
        "",
        "",
        8,
        "analytic",
        (
            "naive",
            "ols",
            "energy_ols",
            "linear",
            "ridge10",
            "obs_ridge",
            "mean_diag",
            "spatial",
            "original",
        ),
    ),
    (
        "extra_",
        "controls_",
        6,
        "analytic",
        ("udfc", "udfc_ridge", "quadratic", "linear", "mean", "joint"),
    ),
    ("extra_", "controls_", 8, "joint", ("mean", "uncertain", "analytic")),
    (
        "direction_",
        "direction_",
        6,
        "half",
        ("udfc", "naive_half", "quadratic_half", "analytic"),
    ),
    ("direction_", "direction_", 8, "half", ("analytic", "udfc", "quadratic_half")),
)


def groups():
    pool = defaultdict(list)
    rows = {}
    hashes = {}
    conflicts = {}
    for d in launch.PANELS:
        path = launch.ROOT / (d + "_metadata.npz")
        proof = read(launch.ROOT / (d + ".json"))
        if digest(path) != proof["files"][path.name]:
            raise ValueError("Image evidence changed")
        with np.load(path, allow_pickle=False) as z:
            rows[d] = z["labels"]
            hashes[d] = [bytes(x) for x in z["ids"]]
        for i, (p, label) in enumerate(zip(hashes[d], rows[d], strict=True)):
            pool[p].append((d, i, int(label)))
    masks = {}
    for d in launch.PANELS:
        ps = hashes[d]
        multi_label = [len({n for _, _, n in pool[p]}) > 1 for p in ps]
        once = np.array([len(pool[p]) == 1 for p in ps])
        representative = np.array(
            [
                not changed and pool[p][0][:2] == (d, i)
                for i, (p, changed) in enumerate(zip(ps, multi_label, strict=True))
            ]
        )
        masks[d] = {
            "all": np.ones(len(ps), bool),
            "unique_only": once,
            "drop_conflicts_collapse": representative,
        }
        conflicts[d] = int(sum(multi_label))
    metadata = {
        "digests": len(pool),
        "total": sum(map(len, rows.values())),
        "multi_label": sum(
            len({n for _, _, n in group}) > 1 for group in pool.values()
        ),
        "largest_group": max(map(len, pool.values())),
        "conflict_rows": conflicts,
        "kept": {k: {d: int(m[k].sum()) for d, m in masks.items()} for k in CONDITIONS},
        "categories": {
            k: {d: len(np.unique(rows[d][m[k]])) for d, m in masks.items()}
            for k in CONDITIONS
        },
    }
    return rows, masks, metadata


def load(d, prefix, report_prefix):
    proof = read(launch.ROOT / (prefix + d + ".json"))
    receipt = read(
        launch.REPORT
        / (report_prefix + proof["job" if prefix else "receipt"] + ".json")
    )
    methods = receipt["record" if prefix else "info"]["arms"]
    scores = []
    for key in launch.NETS:
        path = launch.ROOT / (prefix + d + "_" + key + ".npz")
        if digest(path) != proof["files"][path.name]:
            raise ValueError("Corrupted prediction evidence")
        with np.load(path, allow_pickle=False) as z:
            scores.append(z["top1"] if prefix else z["flags"][:, :, 0])
    return methods, np.stack(scores)


def contrast(t, a, b, arms):
    d = t[:, arms.index(a)] - t[:, arms.index(b)]
    return {
        "advantage_pp": float(d[0]),
        "ci95": np.quantile(d[1:], [0.025, 0.975]).tolist(),
        "lower4": float(np.quantile(d[1:], 0.05 / 4)),
    }


def main():
    if directed.design() != read(directed.LOCK):
        raise ValueError("Critical files changed")
    labels, masks, metadata = groups()
    print(metadata, flush=True)
    rng = np.random.default_rng(read(launch.LOCK)["study"]["seed"])
    samples = np.vstack(
        [np.ones(1000), rng.multinomial(1000, np.full(1000, 0.001), 10000)]
    )
    result = {}
    rows = []
    for p, r, n, a, controls in BLOCKS:
        case = p + str(n)
        tables = {k: [] for k in CONDITIONS}
        values = {k: {} for k in CONDITIONS}
        for d in launch.PANELS:
            arms, arrays = load(d, p, r)
            for k, mask in masks[d].items():
                scores = arrays[:n, mask, :].astype("d")
                m = scores.mean(1) * 100
                y = labels[d][mask]
                denom = samples @ np.bincount(y, minlength=1000)
                assert denom.min() > 0
                trials = (
                    samples
                    @ report.sample_numerator(y, scores.mean(0))
                    * 100.0
                    / denom[:, None]
                )
                tables[k].append(trials)
                values[k][d] = m
                for j, model in enumerate(launch.NETS[:n]):
                    rows.extend(
                        [
                            [case, k, d, model, arm, m[j, i]]
                            for i, arm in enumerate(arms)
                        ]
                    )
        result[case] = {}
        for k, v in tables.items():
            mean = np.mean(v, axis=0)
            per_model = np.mean(list(values[k].values()), axis=0)
            np.testing.assert_allclose(
                per_model.mean(0), mean[0], atol=1.0e-8, rtol=0.0
            )
            info = {}
            for b in controls:
                t = contrast(mean, a, b, arms)
                differences = per_model[:, arms.index(a)] - per_model[:, arms.index(b)]
                all_cells = np.stack(
                    [
                        m[:, arms.index(a)] - m[:, arms.index(b)]
                        for m in values[k].values()
                    ]
                )
                t["models"] = dict(
                    zip(launch.NETS[:n], differences.tolist(), strict=True)
                )
                t["wins"] = int((differences > 1.0e-8).sum())
                t["cells"] = int((all_cells > 1.0e-8).sum())
                t["negative_cells"] = int((all_cells < -1.0e-8).sum())
                info[b] = t
            result[case][k] = {
                "mean": dict(zip(arms, mean[0].tolist(), strict=True)),
                "main": a,
                "contrasts": info,
                "panels": {
                    d: dict(zip(arms, x.mean(0).tolist(), strict=True))
                    for d, x in values[k].items()
                },
            }
            print(
                case,
                k,
                "vs",
                controls[0],
                round(info[controls[0]]["advantage_pp"], 4),
                flush=True,
            )
        file = {
            "": "result",
            "controls_": "controls_result",
            "direction_": "directed_result",
        }[r]
        control = read(launch.REPORT / (file + ".json"))
        old = control["groups"][str(n)]["mean"] if p else control["macro"]
        for method, score in old.items():
            np.testing.assert_allclose(
                result[case]["all"]["mean"][method], score, rtol=0.0, atol=1.0e-9
            )
    f = launch.REPORT / "deduplication.csv"
    with f.open("w", newline="") as stream:
        wr = csv.writer(stream)
        wr.writerow(["block", "rule", "benchmark", "network", "method", "top1"])
        wr.writerows(rows)
    save(
        launch.REPORT / "deduplication.json",
        {
            "program": digest(__file__),
            "csv": digest(f),
            "inventory": metadata,
            "scope": "Supplement after discovering exact pixel repeats across and within public evaluation datasets. Unique_only removes every row in any repeat group. Drop_conflicts_collapse removes all conflicting groups, otherwise takes one copy in fixed threshold, R, sketch order. The observed labels are only used to describe duplicates in unique_only; the removal rule itself is pixel-only. Paired resampling by category, fixed network set. No new blind data or near-duplicate guarantee.",
            "arms": result,
        },
        once=True,
    )


if __name__ == "__main__":
    main()
