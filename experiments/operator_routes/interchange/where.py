"""Exploratory: which tasks make the mixers differ, and by how much against no mixer."""

import json

import numpy as np

from ..common import series
from .confirm import MIXERS, OUT, SEEDS, STORE, TASKS
from .run import MIXERS as OLD_MIXERS
from .run import load


def interval(d, rng):
    b = d[rng.integers(len(d), size=(20000, len(d)))].mean(1)
    return [round(float(v), 3) for v in (d.mean(), *np.quantile(b, [0.025, 0.975]))]


def main():
    rng = np.random.default_rng(20261224)
    acc = np.array(
        [
            [
                np.mean(
                    [
                        100 * (np.load(STORE / f"{t}_{s}_{m}.npy").argmax(1) == series.load(t)[3]).mean()
                        for s in SEEDS
                    ]
                )
                for m in MIXERS
            ]
            for t in TASKS
        ]
    )
    many = np.array([series.load(t)[0].shape[2] > 1 for t in TASKS])
    size = np.array([len(series.load(t)[1]) for t in TASKS])
    groups = {
        "all 44": np.ones(len(TASKS), bool),
        "32 univariate": ~many,
        "12 multichannel": many,
        "train below 200": size < 200,
        "train 200 or more": size >= 200,
    }
    base = MIXERS.index("none")
    out = {}
    for name, g in groups.items():
        out[name] = {
            "tasks": int(g.sum()),
            "macro": dict(zip(MIXERS, acc[g].mean(0).round(2).tolist())),
            "minus_none": {
                m: interval(acc[g, j] - acc[g, base], rng) for j, m in enumerate(MIXERS) if j != base
            },
        }
    old, _ = load()
    old = old.mean(2)
    b = OLD_MIXERS.index("none")
    out["earlier 15 univariate"] = {
        "tasks": 15,
        "macro": {m: round(float(old[:, OLD_MIXERS.index(m)].mean()), 2) for m in MIXERS},
        "minus_none": {
            m: interval(old[:, OLD_MIXERS.index(m)] - old[:, b], rng) for m in MIXERS if m != "none"
        },
    }
    (OUT / "where.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items():
        print(k, v["tasks"], v["macro"])
        for m, c in v["minus_none"].items():
            print(f"    {m:10s} - none {c[0]:+.2f} [{c[1]:+.2f}, {c[2]:+.2f}]")


if __name__ == "__main__":
    main()
