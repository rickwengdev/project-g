"""Post-hoc exact four-coordinate Shapley values and wrong-convention controls."""

from __future__ import annotations

import math

import numpy as np

from experiments.selective.reserve import statistics as st

from ..common import digest, read, save
from . import external as ext
from . import fewshot, score
from . import repeats as old

BUDGET = 16
ALL = tuple(ext.SPLITS)
FLAGS = ((np.arange(16)[:, None] >> np.arange(4)[None]) & 1).astype("d")
NAMES = ("center_x", "center_y", "log_width", "log_height")
OUTPUT = ext.REPORT / "attribution.json"


def shapley(values):
    # values is trial x subset x measurement. First index is the original
    # fixed 16-label prefix and the remainder are the original random draws.
    if values.shape[1] != 16:
        raise ValueError("Need all sixteen subsets")
    contributions = {}
    for i, label in enumerate(NAMES):
        gains = np.zeros_like(values[:, 0])
        for a in range(16):
            if (a >> i) & 1:
                continue
            n = a.bit_count()
            weight = 1.0 / (4 * math.comb(3, n))
            gains += weight * (values[:, a | (1 << i)] - values[:, a])
        contributions[label] = gains
    np.testing.assert_allclose(
        sum(contributions.values()), values[:, 15] - values[:, 0], rtol=0.0, atol=1.0e-9
    )
    return contributions


def calibration(reader, entries, s, index):
    rng = np.random.default_rng(old.SEED + index)
    order = old.subsets(reader, s, rng)
    labels = reader.ground_truth(s)
    j = old.BUDGETS.index(BUDGET)
    proposals = {}
    for k in entries:
        p = ext.load(reader, k, s)
        rows = {name: fewshot.offset(b, labels[name]) for name, b in p.items()}
        a, n = old.estimate(rows, order)
        proposals[k] = np.where(n[:, j, None] >= 4, a[:, j], 0.0)
    return proposals, rng


def analyze(v):
    main = v[:, :16]
    m = main[:, 0]
    shifts = shapley(main)
    origin = main[:, 15]
    alternate = v[:, 16:20]
    transfer = {key: old.summaries(alternate[:, i] - m) for i, key in enumerate(ALL)}
    extra = {
        "both_horizontal": main[:, 5] - m,
        "both_vertical": main[:, 10] - m,
        "translation": main[:, 3] - m,
        "size": main[:, 12] - m,
        "y_by_height": main[:, 10] - main[:, 8] - main[:, 2] + m,
        "translation_by_size": origin - main[:, 3] - main[:, 12] + m,
        "reverse": v[:, 20] - m,
        "full": origin - m,
    }
    return {
        "base": old.summaries(m),
        "contributions": {k: old.summaries(z) for k, z in shifts.items()},
        "subset_means": [old.summaries(main[:, i]) for i in range(16)],
        "transfer_gains": transfer,
        "contrasts": {k: old.summaries(z) for k, z in extra.items()},
    }


def main():
    cfg = read(old.RESULT)
    if cfg["kernel"] != digest(old.CPP) or cfg["program"] != digest(old.__file__):
        raise ValueError("Other sampling study")
    cpp = old.kernel()
    first, items = ext.state("primary")
    final, _ = ext.state("confirm")
    families = {k: e["family"] for k, e in items.items()}
    support = {s: calibration(first, items, s, i) for i, s in enumerate(ALL)}
    areas = {}
    pooled = []
    for i, s in enumerate(ALL):
        anchor, rng = support[s]
        weights = old.fresh_trials(final, s, rng)
        gt = final.ground_truth(s)
        records = {}
        for k in items:
            p = ext.load(final, k, s)
            d = anchor[k]
            bank = np.stack([v[k] for v, _ in support.values()], axis=1)
            motion = np.concatenate(
                [d[:, None, :] * FLAGS[None, :, :], bank, -d[:, None, :]], axis=1
            )
            v = old.compute(cpp, p, gt, weights, motion)
            np.testing.assert_array_equal(v[:, 15], v[:, 16 + i])
            records[k] = v
        avg = st.balanced(records, sorted(items), families)
        with np.load(old.STORE / (s + ".npz")) as prior:
            j = old.BUDGETS.index(BUDGET)
            np.testing.assert_allclose(
                avg[:, 0], prior["base"][:, j], atol=1.0e-8, rtol=0.0
            )
            np.testing.assert_allclose(
                avg[:, 15], prior["direct"][:, j], atol=1.0e-8, rtol=0.0
            )
        areas[s] = analyze(avg)
        pooled.append({"values": avg})
        print(
            s,
            [round(t["average"][1], 3) for t in areas[s]["contributions"].values()],
            flush=True,
        )
    report = analyze(score.cross(pooled)["values"])
    save(
        OUTPUT,
        {
            "study": digest(old.RESULT),
            "budget": BUDGET,
            "code": digest(__file__),
            "domains": areas,
            "average": report,
            "columns": ["AP50_pp", "AP75_pp"],
            "flags": FLAGS.astype(int).tolist(),
            "scope": "Post-hoc same-scene draws. All sixteen subsets use the same estimated coordinates without refitting. Attribution is the average marginal difference across all 24 orders. It assigns interactions and is not causal evidence about image content. Wrong-domain interventions deliberately keep all other settings fixed.",
        },
        once=True,
    )


if __name__ == "__main__":
    main()
