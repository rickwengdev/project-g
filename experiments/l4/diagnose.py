"""Exploratory geometry diagnostics. This file does not train, choose or replace any model."""

import sys
from time import sleep

import numpy as np

from .build import verify
from .capture import dest, load
from .common import OUT, ZERO, finish, save
from .evaluate import measure
from .novel import ground_truth as fddb
from .panels import ground_truth
from .registry import ADAPTERS, FILES, variants


def ideal(p, theta):
    """Mathematical postdecode transform. Never used as a deployment result."""
    g = p.copy()
    if len(p):
        t = theta[p[:, 5].astype(int)]
        scale = np.expm1(t[:, 2:4])
        g[:, :2] = p[:, :2] + (t[:, :2] - 0.5 * scale) * p[:, 2:4]
        g[:, 2:4] = p[:, 2:4] * (1 + scale)
    return g


def discrepancy(p, actual, reference):
    # Components are center-x, center-y, width and height, normalized by original size.
    if p.shape != actual.shape or not np.array_equal(p[:, 4:], actual[:, 4:]):
        raise ValueError("Coordinate-only transform must preserve scores and level")
    d = actual[:, :4].astype("d") - reference[:, :4]
    d[:, :2] += 0.5 * d[:, 2:]
    valid = (p[:, 2:4] > 0).all(1)
    return np.abs(d[valid] / np.tile(p[valid, 2:4], (1, 2)))


def one(k, s, gt):
    counter, deploy, n = load(k, s)
    op = ADAPTERS[k]
    v = variants()
    t = v["geometry"]
    pred = {
        a: {}
        for a in [
            "base",
            "ideal",
            "projected",
            "zero_replay",
            "post_nms_shift",
            "deployed",
        ]
    }
    err = []
    pre = []
    for key, raw in counter.items():
        p = op.replay(k, raw, ZERO)
        g = op.replay(k, raw, t)
        p0 = finish(p)
        ref = ideal(p, t)
        q = finish(op.replay(k, raw, v["zero"]))
        pred["base"][key] = p0[:, :5]
        pred["post_nms_shift"][key] = ideal(p0, t)[:, :5]
        pred["ideal"][key] = finish(ref)[:, :5]
        pred["projected"][key] = finish(g)[:, :5]
        pred["zero_replay"][key] = q[:, :5]
        pred["deployed"][key] = deploy[key]
        pre.append(len(p))
        err.append(discrepancy(p, g, ref))
    all_err = np.concatenate(err)
    stats = {
        "n": len(all_err),
        "pre_base": sum(pre),
        "pre_zero": n,
        "median_normalized_abs_error": np.median(all_err, axis=0).tolist(),
        "p95_normalized_abs_error": np.quantile(all_err, 0.95, axis=0).tolist(),
    }
    for cutoff in [0.5, 0.75]:
        values = {
            a: float(measure(p, gt, cut=cutoff)[0]) * 100 for a, p in pred.items()
        }
        # This is a telescoping path, not a causal decomposition or a search.
        stats[f"ap{int(cutoff * 100)}"] = {
            "values": values,
            "ideal_geometry": values["ideal"] - values["base"],
            "ideal_nms_effect": values["ideal"] - values["post_nms_shift"],
            "projection": values["projected"] - values["ideal"],
            "ranking_and_selection": values["zero_replay"] - values["projected"],
            "replay_residual": values["deployed"] - values["zero_replay"],
        }
    return stats


def run(wait):
    verify()
    datasets = {
        "oi": ground_truth("oi"),
        "ufdd": ground_truth("ufdd"),
        "fddb256": fddb(),
    }
    results = {s: {} for s in datasets}
    pending = {(s, k) for s in datasets for k in FILES}
    while pending:
        found = [
            (s, k) for s, k in sorted(pending) if dest(k, s).with_suffix(".ok").exists()
        ]
        if not found:
            if not wait:
                raise FileNotFoundError(pending)
            sleep(5)
            continue
        for s, k in found:
            r = one(k, s, datasets[s])
            results[s][k] = r
            print(s, k, round(r["ap50"]["projection"], 4), flush=True)
            pending.remove((s, k))
    save(OUT / "projection.json", results)


if __name__ == "__main__":
    run("--wait" in sys.argv)
