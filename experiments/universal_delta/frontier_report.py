"""Post-hoc equal-risk comparisons, including leave-one-dataset-out controls."""

from __future__ import annotations

import csv

import numpy as np

from .common import DATA, OUT, digest, read, save

LOCK = OUT / "frontier_lock.json"
FOLDER = DATA / "frontier"
FIELDS = (
    "accuracy",
    "agreement",
    "logit",
    "worst_logit",
    "layer",
    "violation",
    "cost",
    "stress_logit",
    "stress_accuracy",
    "stress_violation",
    "regression",
    "step",
    "surplus",
)


def bracket(grid, target):
    """Find adjacent risks, preferring larger budgets for tied risk."""
    lo = np.where(grid <= target[:, None], grid, -np.inf)
    hi = np.where(grid >= target[:, None], grid, np.inf)
    n = grid.shape[1]
    lower = n - 1 - lo[:, ::-1].argmax(1)
    upper = n - 1 - hi[:, ::-1].argmin(1)
    lower = np.where(np.isfinite(lo.max(1)), lower, upper)
    upper = np.where(np.isfinite(hi.min(1)), upper, lower)
    r = np.arange(len(grid))
    a, b = grid[r, lower], grid[r, upper]
    fraction = np.divide(
        target - a, b - a, out=np.zeros_like(a, dtype=float), where=b != a
    )
    return r, lower, upper, fraction.clip(0.0, 1.0)


def mix(values, indices):
    r, a, b, t = indices
    u = t[:, None]
    return (1 - u) * values[r, a, :] + u * values[r, b, :]


def summary(values):
    return dict(zip(FIELDS, np.asarray(values).tolist(), strict=True))


def contrast(points):
    q = np.quantile(points[1:], [0.025, 0.975], axis=0)
    return {
        "difference": summary(points[0]),
        "lower": summary(q[0]),
        "upper": summary(q[1]),
    }


def run():
    manifest = read(LOCK)
    earlier = read(OUT / "subset_lock.json")
    panel = read(OUT / "unseen.json")
    keys = list(panel)
    grid = [f"budget_{q}" for q in manifest["grid"]]
    rows = []
    for k in keys:
        for arch in earlier["networks"]:
            for s in earlier["seeds"]:
                r = read(FOLDER / f"{k}_{arch}_{s}.json")
                if (
                    r["lock"] != digest(LOCK)
                    or k != r["task"]
                    or s != r["seed"]
                    or arch != r["network"]
                ):
                    raise ValueError("Wrong trial")
                for l in earlier["layers"]:
                    block = r["items"][l]["stats"]
                    if (
                        max(
                            t["cost"]
                            for a, t in block.items()
                            if a in ("equal_mean", "equal_cap")
                        )
                        > block["subset"]["cost"] + 2.0e-9
                    ):
                        raise ValueError("Unequal allowances")
                    if (
                        max(
                            block[t]["surplus"]
                            for t in ("project", "subset", "subset_mean")
                        )
                        > 1.0e-11
                    ):
                        raise ValueError("Unsafe competitor")
                    for a, t in block.items():
                        rows.append([k, arch, s, l, a, *[t[m] for m in FIELDS]])
    file = OUT / "frontier.csv"
    with file.open("w", newline="") as dest:
        wr = csv.writer(dest)
        wr.writerow(["task", "backbone", "seed", "layer", "arm", *FIELDS])
        wr.writerows(rows)
    names = [
        *grid,
        "ols",
        "subset",
        "subset_mean",
        "project",
        "equal_cap",
        "equal_mean",
    ]
    task = np.array(
        [
            [
                np.mean(
                    [row[5:] for row in rows if row[0] == k and row[4] == a], axis=0
                )
                for a in names
            ]
            for k in keys
        ]
    )
    rng = np.random.default_rng(69025)
    counts = np.vstack(
        (
            np.ones(len(keys)),
            np.hstack(
                [rng.multinomial(12, np.full(12, 1 / 12), 10000) for _ in range(2)]
            ),
        )
    )
    pooled = (counts @ task.reshape(len(keys), -1) / len(keys)).reshape(
        len(counts), len(names), len(FIELDS)
    )
    risk = FIELDS.index("violation")
    primary = names.index("subset")
    base = pooled[:, primary, :]
    matched = bracket(pooled[:, : len(grid), risk], base[:, risk])
    mixture = mix(pooled, matched)
    excluded = (task.sum(0) - task) / (len(keys) - 1)
    fold = bracket(excluded[:, : len(grid), risk], excluded[:, primary, risk])
    out_of_fold = mix(task, fold)
    baseline = task[:, primary, :]
    _, low, high, f = matched
    result = {
        "lock": digest(LOCK),
        "csv": digest(file),
        "scope": "Post-hoc on the same 24 archive tasks. All differences subset minus control. Achieved test-risk interpolation is descriptive and not a deployment policy. LOTO chooses the mixture using only the other tasks' test risks. Fractions mean random choice between complete solver policies; no weights are averaged.",
        "arms": {k: summary(v) for k, v in zip(names, pooled[0], strict=True)},
        "paired": {
            a: contrast(base - pooled[:, j])
            for j, a in enumerate(names)
            if a != "subset"
        },
        "matched": {
            "lo": grid[low[0]],
            "hi": grid[high[0]],
            "upper_fraction": float(f[0]),
            "mixture": summary(mixture[0]),
            "contrasts": contrast(base - mixture),
            "fraction_without_bracket": float(
                np.mean(abs(mixture[:, risk] - base[:, risk]) > 1.0e-10)
            ),
        },
        "leave_task_out": {
            "mixture": summary(out_of_fold.mean(0)),
            "difference": summary((baseline - out_of_fold).mean(0)),
            "choices": {
                k: [grid[i], grid[j], p]
                for k, i, j, p in zip(keys, *fold[1:], strict=True)
            },
        },
        "cases": len(rows) // len(names),
    }
    save(OUT / "frontier.json", result, once=True)
    print(
        "matched",
        result["matched"]["lo"],
        result["matched"]["hi"],
        result["matched"]["contrasts"]["difference"],
    )
    print("out of fold", result["leave_task_out"]["difference"])


if __name__ == "__main__":
    run()
