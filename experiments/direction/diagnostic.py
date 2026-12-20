"""Public-only diagnostics. Fixed thresholds and a 2 x 2 localization/ranking comparison."""

import json

import numpy as np

from experiments.frontier.paired import sample
from experiments.frontier.wider_ap import LEVELS, annotations, cached, evaluate, flags
from experiments.single.dataset import names
from experiments.single.head import decode, explicit, layout, load_graph

from .base import KEY, OUT, ROOT
from .metrics import bootstrap
from .public import read


def contrasts(sets):
    weights = bootstrap(61)
    d = {k: sample(sets[k], weights) for k in ("stock", "motion_only", "rank_only", "balanced")}
    results = {}
    for k, delta in [
        ("motion_at_stock_score", d["motion_only"] - d["stock"]),
        ("motion_at_adjusted_score", d["balanced"] - d["rank_only"]),
        ("score_at_stock_location", d["rank_only"] - d["stock"]),
        ("score_at_adjusted_location", d["balanced"] - d["motion_only"]),
        ("interaction", (d["balanced"] - d["rank_only"]) - (d["motion_only"] - d["stock"])),
    ]:
        intervals = np.percentile(100 * delta[1:], [2.5, 97.5], axis=0)
        results[k] = {
            name: {"pp": float(100 * delta[0, i]), "ci95_pp": intervals[:, i].tolist()}
            for i, name in enumerate(LEVELS)
        }
    return results


def threshold(pred, cutoff):
    totals = np.zeros((3, 3), dtype=np.int64)
    for key, (truth, mask) in annotations().items():
        totals[0] += mask.sum(0)
        p = pred[key]
        p = p[p[:, 4] >= cutoff]
        if not len(p) or not len(truth):
            continue
        valid, hit = flags(p, truth, mask)
        totals[1] += valid.sum(0)
        totals[2] += hit.sum(0)
    return {
        level: {
            "targets": int(t),
            "correct": int(hit),
            "false_positives": int(n - hit),
            "missed": int(t - hit),
            "precision": float(hit / n),
            "recall": float(hit / t),
            "f1": float(2 * hit / (t + n)),
        }
        for level, (t, n, hit) in zip(LEVELS, totals.T, strict=True)
    }


def run():
    _, scales = layout(load_graph(KEY))
    sets = {
        "stock": cached(KEY + "_640"),
        "start": read("start_val"),
        "balanced": read("balanced_val"),
        "first": read("selected_val"),
        "motion_only": {},
        "rank_only": {},
        "no_direction": {},
    }
    with np.load(ROOT / "followup.npz") as f:
        controls = {k: f[k] for k in ("motion_only", "rank_only", "no_direction")}
    for i, name in enumerate(names("val")):
        with np.load(ROOT / "val" / f"{i:04}.npz") as f:
            idx = f["idx"]
            raw = np.pad(f["raw"], ((0, 0), (0, 20)))
            params = f["params"]
        for k, op in controls.items():
            sets[k][name] = decode(explicit(raw, idx, scales, op), idx, params)
    results = {"interaction": contrasts(sets), "sensitivity": {}, "at_0.5": {}}
    previous = json.loads((OUT / "followup_wider.json").read_text())["results"]
    for k, rows in sets.items():
        levels = {str(t): evaluate(rows, min_iou=t) for t in (0.5, 0.6, 0.75)}
        np.testing.assert_allclose(
            list(levels["0.5"].values()),
            [v["ap"] for v in previous["selected" if k == "balanced" else k].values()],
            rtol=0,
            atol=1e-8,
        )
        results["sensitivity"][k] = levels
        results["at_0.5"][k] = threshold(rows, 0.5)
    (OUT / "diagnostics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    run()
