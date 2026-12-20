"""Isolate per-face movement, preserving every box ID, score and rank from one source."""

from __future__ import annotations

import sys

import numpy as np

from experiments.frontier.wider_ap import annotations, evaluate

from ..common import digest, save
from ..public import pg_metrics
from . import compare, features, local, operator, pool, warm
from . import evaluate as study


def medians():
    original, shape = local.lookup("y7", "train")
    data = local.truth("train")
    z = []
    for k, p in original.items():
        b, valid = data[k]
        if not len(p) or not len(b):
            continue
        overlap = pool.iou(p, b)
        ids = overlap.argmax(1)
        ok = np.flatnonzero((overlap.max(1) >= 0.4) & (p[:, 4] >= 0.35) & valid[ids])
        ok = ok[np.unique(ids[ok], return_index=True)[1]]
        if not len(ok):
            continue
        t = features.offsets(p[ok], b[ids[ok]])
        d = t[:, :2] * p[ok, 2:4]
        z.append(np.column_stack([p[ok], d, t, np.full(len(ok), 640 / max(shape[k]))]))
    z = np.concatenate(z)
    bins = np.array(
        [0.0, 8.0, 12.0, 16.0, 24.0, 36.0, 54.0, 80.0, 120.0, 180.0, 270.0, 420.0]
    )
    groups = np.searchsorted(bins, np.sqrt(z[:, 2] * z[:, 3]), side="right") - 1
    lut = np.array(
        [
            np.median(z[groups == j, 7:11], axis=0)
            if (groups == j).sum() >= 25
            else np.median(z[:, 7:11], axis=0)
            for j in range(len(bins))
        ]
    )
    return {
        "training_matches": len(z),
        "bins": bins.tolist(),
        "counts": np.bincount(groups, minlength=len(bins)).tolist(),
        "absolute": np.median(z[:, 5:7], axis=0).tolist(),
        "fractional": np.median(z[:, 7:11], axis=0).tolist(),
        "table": lut.tolist(),
    }


def deltas(p, t, learned, controls=True):
    if (p[:, 2:4] <= 0).any():
        raise ValueError("Nonpositive raw dimensions")
    step = {}
    if controls:
        step["original"] = np.zeros((len(p), 4), "f")
        step["half_left"] = step["original"].copy()
        step["half_left"][:, 0] = -0.5 / p[:, 2]
        step["fixed"] = step["original"].copy()
        step["fixed"][:, :2] = np.array(t["absolute"]) / p[:, 2:4]
        step["fraction"] = step["original"] + np.array(t["fractional"])
        k = np.searchsorted(t["bins"], np.sqrt(p[:, 2] * p[:, 3]), side="right") - 1
        step["table"] = np.array(t["table"])[k]
        step["position"] = learned * [1, 1, 0, 0]
        step["width_height"] = learned * [0, 0, 1, 1]
        step["horizontal"] = learned * [1, 0, 1, 0]
        step["vertical"] = learned * [0, 1, 0, 1]
    step["learned"] = learned
    return step


def predict(p, w, h, net, rule=None, controls=False, model=0, edge=640):
    rows = pool.annotate(p, 0, model, 0, edge / max(w, h), [0, 0, w, h])
    ids = rows[:, :2] + rows[:, 2:4] * 0.5
    valid = (
        (ids >= 0).all(1)
        & (ids < [w, h]).all(1)
        & (p[:, 2:4] > 0).all(1)
        & (p[:, 4] > 0)
    )
    move = np.zeros((len(p), 4), "f")
    t = features.make(rows, w, h)
    if t is not None:
        _, selected, *_ = pool.collection(rows, w, h)
        keep = np.flatnonzero(valid)[selected]
        if not np.array_equal(t.base, p[keep]):
            raise ValueError("Proposed identity changed")
        move[keep] = operator.infer(t, net)[0]
    output = {}
    for arm, correction in deltas(p, rule, move, controls).items():
        q = p.copy()
        if len(p):
            q[:, :4] = features.apply(p, correction)
            untouched = (correction == 0).all(1)
            q[untouched, :4] = p[untouched, :4]
        np.testing.assert_array_equal(q[:, 4], p[:, 4])
        output[arm] = q
    return output


def sample(p, draws=4000):
    gt = annotations()
    names = list(gt)
    totals = np.array([m.sum(0) for _, m in gt.values()])
    sampler = pg_metrics.Sampler(names, totals, draws=draws, seed=342702)
    data, _ = pg_metrics.evidence(
        [p[k] for k in names], list(gt.values()), [len(p[k]) for k in names]
    )
    return {str(iou): sampler.sample(data, iou) for iou in (50, 75)}


def run(tag):
    about, net = study.params(tag)
    if about["views"] != ["y7"]:
        raise ValueError("Not the single-view ablation")
    rule = medians()
    src = warm.read("y7")
    shape = warm.shapes()
    out = {}
    for k, p in src.items():
        for a, x in predict(p, *shape[k], net, rule, True).items():
            out.setdefault(a, {})[k] = x
    stats = {}
    draws = {}
    for a, t in out.items():
        table = {str(th): evaluate(t, min_iou=th / 100) for th in [50, 75]}
        stats[a] = table
        if a in ("original", "learned", "fixed", "table", "half_left"):
            draws[a] = sample(t)
            for m, y in draws[a].items():
                np.testing.assert_allclose(
                    y[0], list(table[m].values()), atol=1.0e-9, rtol=0
                )
        if a != "original":
            compare.store(study.WORK / f"{tag}_strict_{a}.npz", t)
        print(
            a,
            [round(v * 100, 4) for th in table.values() for v in th.values()],
            flush=True,
        )
    diff = {
        a: {m: compare.compare(draws["learned"][m], v) for m, v in data.items()}
        for a, data in draws.items()
        if a != "learned"
    }
    save(
        study.REPORT / f"{tag}_strict.json",
        {
            "operator": about["sha256"],
            "script": digest(__file__),
            "public_development": True,
            "matched": True,
            "exact_scores": True,
            "kept": sum(map(len, src.values())),
            "fit": rule,
            "ap": stats,
            "gain_vs": diff,
            "draws": 4000,
        },
    )


if __name__ == "__main__":
    run(sys.argv[1])
