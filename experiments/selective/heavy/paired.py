"""Compare predeclared views on the same images, including equal-cost contrasts."""

from __future__ import annotations

import argparse
import json

import numpy as np

from experiments.l4.common import finish
from experiments.selective.common import digest, save
from experiments.selective.public import pg_metrics

from . import challenge, view_scores, views

PAIRS = [
    ("s960", "s640"),
    ("rect1280", "s1280"),
    ("s1280", "tile2"),
    ("s640_rect1280", "tile2"),
    ("s1280_mirror", "s1280"),
    ("s1600", "s1280"),
    ("tile3", "tile2"),
    ("s640_s1600", "s640_s960_s1280"),
    ("s1600", "tile3"),
]


def ratio(hits, mass):
    return np.divide(hits, mass, out=np.full_like(mass, np.nan), where=mass > 0)


def compare(key, suite=views):
    cfg = suite.plan()
    report = suite.OUT / (key + ".json")
    data = json.loads(report.read_text())
    if data["missing"] or data["plan"] != digest(suite.PLAN):
        raise ValueError("Need final full summaries")
    keys = suite.sample()
    gt = suite.truth(keys)
    draws = cfg["bootstrap_images"]
    weights = np.vstack(
        [
            np.ones(len(keys)),
            np.random.default_rng(views.SEED).multinomial(
                len(keys), np.ones(len(keys)) / len(keys), draws
            ),
        ]
    )
    masks = np.vstack([mask for _, mask in gt.values()])
    mass = np.stack([mask.sum(0) for _, mask in gt.values()]).astype("d")
    denom = weights @ mass
    sampler = pg_metrics.Sampler(
        keys, np.repeat(mass[:, :1], 3, axis=1), "image", draws, views.SEED
    )
    arms = sorted({a for p in PAIRS for a in p})
    primitives = {
        s: view_scores.load(key, s, keys, gt, suite)
        for s in {s for a in arms for s in views.CONTROL[a]}
    }
    summaries = {}
    coverage = {}
    counts = suite.ROOT / (key + "_counts.npz")
    if digest(counts) != data["counts_sha256"]:
        raise ValueError("Counts changed")
    with np.load(counts, allow_pickle=False) as saved:
        if saved["keys"].tolist() != keys:
            raise ValueError("Image order changed")
        for a in arms:
            parts = [primitives[t] for t in views.CONTROL[a]]
            rows = [
                finish(np.concatenate(v))[:, :5]
                for v in zip(*(p["raw"] for p in parts), strict=True)
            ]
            evidence, _ = pg_metrics.evidence(
                rows, list(gt.values()), list(map(len, rows))
            )
            ap = ratio(sampler.sample(evidence, 50) * denom[:, :1], denom)
            np.testing.assert_allclose(
                ap[0],
                [data["arms"][a][g]["ap50"] for g in view_scores.GROUPS],
                atol=1e-10,
                rtol=0,
            )
            summaries[a] = {"ap50": ap}
            for metric in ("coverage005", "coverage05", "recall05", "recall50"):
                summaries[a][metric] = ratio(weights @ saved[a + "_" + metric], denom)
            coverage[a] = (
                np.maximum.reduce([np.concatenate(p["best"]) for p in parts]) > 0.005
            )
    result = {
        "key": key,
        "plan": digest(suite.PLAN),
        "source": digest(report),
        "scope": "Paired descriptive contrasts. Pointwise intervals only. Scores normalized on the entire selected sample.",
        "comparisons": {},
    }
    for a, b in PAIRS:
        difference = {
            name: 100 * (v - summaries[b][name]) for name, v in summaries[a].items()
        }
        first, second = data["arms"][a], data["arms"][b]
        out = {
            "gflop_difference": first["gflop_per_image"] - second["gflop_per_image"],
            "nominal_cost_ratio": first["gflop_per_image"] / second["gflop_per_image"],
        }
        for j, g in enumerate(view_scores.GROUPS):
            out[g] = {
                metric: view_scores._interval(v[:, j])
                for metric, v in difference.items()
            }
            out[g]["exclusive_at_005"] = [
                int((masks[:, j] & coverage[u] & ~coverage[v]).sum())
                for u, v in ((a, b), (b, a))
            ]
        result["comparisons"][a + "_minus_" + b] = out
    save(suite.OUT / (key + "_contrasts.json"), result)
    print(key, "contrasts", len(result["comparisons"]), flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("keys", nargs="+", choices=list(views.SOURCE))
    p.add_argument("--challenge", action="store_true")
    args = p.parse_args()
    for k in args.keys:
        compare(k, challenge if args.challenge else views)
