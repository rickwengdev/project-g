"""Replay the five source fits and evaluate paired AP75 for the locked endpoints."""

import json
import sys
from itertools import permutations
from time import sleep

import numpy as np

from experiments.direction.metrics import bootstrap

from .build import verify
from .capture import dest, load
from .common import OUT, ROOT, ZERO, finish, save
from .evaluate import diff, measure
from .novel import ground_truth as fddb
from .panels import ground_truth
from .registry import ADAPTERS, FILES, family

ARMS = ["base", "shift", "size", "geometry", "rank", "shift_rank", "size_rank", "zero"]


def allocation(effects):
    """Shapley decomposition across the six possible component orders."""
    v = [effects[k]["pp"] for k in ARMS]
    gains = np.zeros(3)
    for order in permutations(range(3)):
        mask = 0
        for term in order:
            nxt = mask | (1 << term)
            gains[term] += (v[nxt] - v[mask]) / 6
            mask = nxt
    if not np.isclose(gains.sum(), v[7] - v[0]):
        raise ValueError("Bad factorial decomposition")
    return dict(zip(["shift", "size", "rank"], gains.tolist(), strict=True))


def across(rows):
    families = sorted({family(k) for k in rows} - {"YOLOv5"})
    return np.mean(
        [
            np.mean([v for k, v in rows.items() if family(k) == g], axis=0)
            for g in families
        ],
        axis=0,
    )


def compute(key, s, gt, rules):
    x, deploy, _ = load(key, s)
    op = ADAPTERS[key]
    original = {k: finish(op.replay(key, v, ZERO))[:, :5] for k, v in x.items()}
    base = measure(original, gt)[0]
    changes = []
    for theta in rules:
        p = {
            k: finish(op.replay(key, v, np.asarray(theta)))[:, :5] for k, v in x.items()
        }
        changes.append(float((measure(p, gt)[0] - base) * 100))
    w = bootstrap(len(gt))
    strict = 100 * (measure(deploy, gt, w, 0.75) - measure(original, gt, w, 0.75))
    return np.asarray(changes), strict


def run(wait):
    verify()
    train = json.loads((OUT / "training.json").read_text())
    rules = train["rules"]["zero"]["resamples"]
    datasets = {
        "oi": ground_truth("oi"),
        "ufdd": ground_truth("ufdd"),
        "fddb256": fddb(),
    }
    pending = {(k, s) for k in FILES for s in datasets}
    changes = {s: {} for s in datasets}
    strict = {s: {} for s in datasets}
    while pending:
        ready = [
            (k, s) for k, s in sorted(pending) if dest(k, s).with_suffix(".ok").exists()
        ]
        if not ready:
            if not wait:
                raise ValueError("Waiting for primary predictions")
            sleep(4)
            continue
        for k, s in ready:
            a = ROOT / "sensitivity" / f"{s}_{k}.npz"
            a.parent.mkdir(exist_ok=True)
            if not a.is_file():
                x, y = compute(k, s, datasets[s], rules)
                np.savez(a, shifts=x, strict=y)
            with np.load(a) as f:
                changes[s][k] = f["shifts"]
                strict[s][k] = f["strict"]
            print(s, k, flush=True)
            pending.remove((k, s))
    while not (OUT / "blind.json").is_file() or not (OUT / "extra.json").is_file():
        if not wait:
            raise ValueError("Missing primary report")
        sleep(3)
    panels = json.loads((OUT / "blind.json").read_text())["panels"]
    panels["fddb256"] = json.loads((OUT / "extra.json").read_text())
    results = {}
    for s in datasets:
        results[s] = {
            "seed_macro_ap50_pp": across(changes[s]).tolist(),
            "paired_macro_ap75": diff(across(strict[s])),
            "components_pp": allocation(panels[s]["macro"]),
            "per_weight": {
                k: {
                    "ap50_per_seed_pp": changes[s][k].tolist(),
                    "paired_ap75": diff(strict[s][k]),
                }
                for k in sorted(FILES)
            },
        }
    save(OUT / "sensitivity.json", {"seeds": train["seeds"], "panels": results})


if __name__ == "__main__":
    run("--wait" in sys.argv)
