"""Single choice by retired WIDER/UFDD development data only, no holdout scores."""

import json

import numpy as np
from scipy.special import expit, logit

from experiments.frontier.wider_ap import flags
from experiments.single.head import decode
from experiments.single.sweep import dev_ap

from .data import OUT, ROOT
from .head import ZERO, export
from .learn import DOMAINS, frames

GAINS = (0.0, 0.015, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.35)


def plan():
    with np.load(ROOT / "filters.npz") as f:
        return {k: f[k] for k in f.files}


def labels(pred, gt, valid):
    if not len(gt):
        return np.ones((len(pred), valid.shape[1]), bool), np.zeros((len(pred), valid.shape[1]), bool)
    return flags(pred, gt, valid)


def evaluate(domain, filters):
    settings = [(k, g) for k in filters for g in GAINS if g] + [("geometry", 0.0)]
    if domain == "wider":
        heights = [50, 25, 10]
    else:
        heights = [0, 10]
    totals = np.zeros(len(heights))
    saved = {r: [] for r in settings}
    fp = {r: 0 for r in settings}
    empty = 0
    taps = np.stack(list(filters.values()), axis=1)
    for raw, moved, idx, roi, x, (gt, valid) in frames(domain, "dev"):
        mask = valid[:, None] & (gt[:, 3:4] >= heights)
        totals += mask.sum(0)
        if not len(gt):
            empty += 1
        s = logit(raw[:, :2].clip(1.0e-12, 1.0 - 1.0e-7))
        delta = (x.astype("f") @ taps[:, :, :512].reshape(-1, 512).T).reshape(len(s), 2, -1)
        delta += s[:, :, None] * taps[:, :, 512] + taps[:, :, 513]
        for j, k in enumerate(filters):
            for g in GAINS:
                if g == 0 and j != 0:
                    continue
                arm = (k, g) if g else ("geometry", 0.0)
                moved[:, :2] = expit(s + g * delta[:, :, j]) if g else raw[:, :2]
                pred = decode(moved, idx, roi)
                if not len(pred):
                    continue
                keep, hit = labels(pred, gt, mask)
                saved[arm].append(np.column_stack([pred[:, 4], keep, hit]))
                if not len(gt):
                    fp[arm] += int(pred[0, 4] >= 0.5)
    scores = {}
    for arm, blocks in saved.items():
        mat = np.vstack(blocks)
        entry = {"empty_with_fp": fp[arm], "empty": empty}
        for j, h in enumerate(heights):
            take = mat[mat[:, j + 1] > 0]
            entry[str(h)] = float(dev_ap(take[:, 0], take[:, j + 1 + len(heights)], totals[j]))
        scores[arm] = entry
    return scores


def criterion(w, u, wb, ub):
    """Maximize external recovery with an explicit price for loss on any WIDER proxy."""
    delta = np.array([w[k] - wb[k] for k in ["50", "25", "10"]]) * 100
    gain = 100 * (u["0"] - ub["0"])
    cost = (u["empty_with_fp"] - ub["empty_with_fp"]) / ub["empty"] * 100
    return float(gain + 0.4 * delta.mean() + 1.5 * min(0.0, delta.min()) - 0.12 * cost)


def run():
    filters = plan()
    # Compare signed feature ranking, pooled data without robustness, point supervision and center-only control.
    tested = {k: filters[k] for k in ["h1q1d1", "pooled", "point", "center_only", "h1q1d0"]}
    w, u = [evaluate(domain, tested) for domain in DOMAINS]
    zero = ("geometry", 0.0)
    records = []
    for k, g in w:
        r = {
            "filter": k,
            "gain": g,
            "wider": w[k, g],
            "ufdd": u[k, g],
            "objective": criterion(w[k, g], u[k, g], w[zero], u[zero]),
        }
        records.append(r)
        if k in ("h1q1d1", "geometry"):
            print(
                k,
                g,
                [round(100 * w[k, g][a], 4) for a in ["50", "25", "10"]],
                round(u[k, g]["0"] * 100, 4),
                u[k, g]["empty_with_fp"],
                round(r["objective"], 4),
                flush=True,
            )
    # Rank strength is the only hyperparameter picked. Always evaluate the full model,
    # and report explicitly if its dev risk did not clear that of pure motion.
    full = [r for r in records if r["filter"] == "h1q1d1"]
    winner = max(full, key=lambda r: r["objective"])
    gain = winner["gain"]
    weights = filters["h1q1d1"] * gain
    variants = {"stock": (ZERO, False), "motion": (ZERO, True)}
    for k, v in filters.items():
        for geom in (False, True):
            label = f"g{int(geom)}{k}" if k.startswith("h") else (k if geom else k + "_no_geom")
            variants[label] = (v * gain, geom)
    variants["half"] = (weights * 0.5, True)
    variants["double"] = (weights * 2, True)
    flow = {k: bool(g) for k, (m, g) in variants.items()}
    np.savez(ROOT / "pilot_arms.npz", **{k: m for k, (m, g) in variants.items()})
    (ROOT / "pilot_routing.json").write_text(json.dumps(flow))
    meta = {
        "winner": winner,
        "beats_motion_dev": winner["objective"] > 0,
        "grid": records,
        "arms": flow,
        "selected": "g1h1q1d1",
        "exports": {"pilot": export("pilot", weights), "motion": export("motion", ZERO)},
    }
    (OUT / "pilot.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    run()
