"""Descriptive checks only. No optimization on evaluation observations."""

import json
import sys
from collections import defaultdict
from time import sleep

import numpy as np

from experiments.l4.common import ZERO, finish, save
from experiments.l4.diagnose import ideal
from experiments.l4.evaluate import measure
from experiments.l4.registry import family
from experiments.robust.data import digest

from .build import verify
from .capture import dest, load
from .core import FILES, LOCK, ORIGINAL, OUT, ROOT, fold, replay
from .evaluate import average
from .panels import SPLITS, ground_truth
from .rules import mix


def seed_rules(k, record, training, source):
    ref = fold(family(k), source)
    x = np.array(record["analysis"]["descriptor"])
    values = []
    for i in range(len(training["seeds"])):
        y = dict(ref, theta=[training["experts"][s][i] for s in ref["keys"]])
        values.append(mix(x, y)[0])
    return values


def classify(k):
    if k.startswith("scrfd"):
        return "distance"
    if k.startswith(("yolo8", "yolo11", "yolo12")):
        return "DFL"
    if k.startswith(("y5", "yolo5", "y7")):
        return "anchor"
    return family(k)


def projection(k, cache, theta):
    # Look at admitted proposals with positive width and height. Score component
    # is disabled so their identities, including before NMS, are unchanged.
    accum = defaultdict(list)
    t = theta.copy()
    t[:, 4] = 0
    for raw in cache.values():
        p = replay(k, raw, ZERO)
        if not len(p):
            continue
        ref = ideal(p, t)
        for name, u in [
            ("old", replay(k, raw, t, "legacy_projection")),
            ("new", replay(k, raw, t)),
        ]:
            if p.shape != u.shape or not np.array_equal(p[:, 4:], u[:, 4:]):
                raise ValueError((k, name))
            wh = p[:, 2:4].astype("d")
            keep = (wh > 0).all(1)
            a = (u[:, :2].astype("d") - ref[:, :2])[keep] / wh[keep]
            b = a + (u[:, 2:4].astype("d") - ref[:, 2:4])[keep] / wh[keep]
            diff = np.column_stack([a, b])
            accum[name].append(diff)
    rows = {}
    for name, x in accum.items():
        err = np.concatenate(x)
        rows[name] = {
            "proposals": len(err),
            "edge_rmse_pct": float(np.sqrt(np.mean(err**2)) * 100),
            "mae_pct": float(np.mean(np.abs(err)) * 100),
            "p95_pct": float(np.quantile(abs(err), 0.95) * 100),
            "worst_pct": float(abs(err).max() * 100),
        }
    return rows


def one(k, s, record, gt, seed_t):
    cache, _, _ = load(k, s)
    shape = projection(k, cache, np.asarray(record["parameters"]["adapt"]))
    source = {k2: finish(replay(k, v, ZERO))[:, :5] for k2, v in cache.items()}
    base = measure(source, gt)[0]
    repeat = []
    for t in seed_t:
        pred = {k2: finish(replay(k, v, t))[:, :5] for k2, v in cache.items()}
        repeat.append(float((measure(pred, gt)[0] - base) * 100))
    return {"projection": shape, "seeds_pp": repeat}


def run(wait):
    state = verify()
    gt = {s: ground_truth(s) for s in SPLITS}
    bank = json.loads((OUT / "bank.json").read_text())
    train = json.loads((OUT / "training.json").read_text())
    ts = {k: seed_rules(k, state["models"][k], train, bank) for k in FILES}
    pending = {(k, s) for k in FILES for s in SPLITS}
    results = {s: {} for s in SPLITS}
    while pending:
        ready = [
            (k, s) for k, s in sorted(pending) if dest(k, s).with_suffix(".ok").exists()
        ]
        if not ready:
            if not wait:
                raise RuntimeError("Predictions not ready")
            sleep(6)
            continue
        for k, s in ready:
            f = ROOT / "diagnose" / f"{k}_{s}.json"
            token = digest(LOCK) + digest(dest(k, s))
            if not f.exists():
                result = one(k, s, state["models"][k], gt[s], ts[k])
                save(f, dict(result, source=token))
            row = json.loads(f.read_text())
            if row.pop("source") != token:
                raise RuntimeError("Stale diagnostics")
            results[s][k] = row
            pending.remove((k, s))
            print(k, s, len(pending), flush=True)
    tables = {}
    for s, tab in results.items():
        aggregate = average({k: np.asarray(r["seeds_pp"]) for k, r in tab.items()})
        tables[s] = {"models": tab, "seed_macro_pp": aggregate.tolist()}
    error = {}
    for name in sorted({classify(k) for k in ORIGINAL}):
        ks = [k for k in ORIGINAL if classify(k) == name]
        error[name] = {
            v: float(
                np.median(
                    [
                        results[s][k]["projection"][v]["edge_rmse_pct"]
                        for k in ks
                        for s in SPLITS
                    ]
                )
            )
            for v in ["old", "new"]
        }
    save(
        OUT / "diagnosis.json",
        {"freeze": digest(LOCK), "panels": tables, "projection_median": error},
    )


if __name__ == "__main__":
    run("--wait" in sys.argv)
