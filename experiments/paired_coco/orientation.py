"""Hold absolute edge displacement fixed. The unit under study is a label, not a detector."""

from __future__ import annotations

import sys

import numpy as np

from . import dataset, followup, metric, predict, study
from .sources import HERE, REPORT, digest, read, seal

PLAN = HERE / "orientation.json"
LOCK = REPORT / "orientation_lock.json"
OUTPUT = REPORT / "orientation.json"
CATS = followup.CATS
CHECK = {"xnano", "rt34"}
FIXED = {
    "sama": ["forward", "reverse", "midpoint"],
    "rem": ["forward", "reverse", "midpoint"],
    "common": ["sama", "rem", "midpoint"],
}


def spec():
    followup.check()
    return {
        "source": digest(__file__),
        "plan": digest(PLAN),
        "factorial": digest(REPORT / "factorial.json"),
        "parent": digest(followup.LOCK),
        "status": "Exploratory. All panels already used.",
    }


def inside(rows, size):
    return (
        (rows[:, :2] >= 0) & (rows[:, 2:4] > 0) & (rows[:, :2] + rows[:, 2:4] <= size)
    ).all(1)


def matched(u, v, size):
    i, j = followup.paired(u, v)
    a, b = u[i, :4], v[j, :4]
    mirror = 2 * a - b
    keep = inside(a, size) & inside(b, size) & inside(mirror, size)
    return i[keep], b[keep], mirror[keep], len(i)


def triple(u, v, w, size):
    i, j = followup.paired(u, v)
    k, l = followup.paired(u, w)
    b, c = followup.paired(v, w)
    inv = np.full(len(u), -1, int)
    alt = np.full(len(v), -1, int)
    inv[k] = l
    alt[b] = c
    keep = (inv[i] >= 0) & (alt[j] == inv[i])
    i, j = i[keep], j[keep]
    a, b, c = u[i, :4], v[j, :4], w[inv[i], :4]
    allowed = inside(a, size) & inside(b, size) & inside(c, size)
    return i[allowed], b[allowed], c[allowed], len(i)


def edge_shift(old, new):
    z = new[:, :4] - old[:, :4]
    z[:, 2:] += z[:, :2]
    return z / np.tile(old[:, 2:4], 2)


def agreement(u, a, b):
    x, y = edge_shift(u, a), edge_shift(u, b)
    denom = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    idx = denom > 1e-12
    z = (x[idx] * y[idx]).sum(1) / denom[idx]
    return {
        "nonzero": len(z),
        "mean_cosine": float(np.mean(z)) if len(z) else None,
        "acute_fraction": float((z > 0).mean()) if len(z) else None,
    }


def inputs(t, s, records, ids):
    old = metric.stack([records["coco"][1][i] for i in ids])
    selections = []
    first = []
    second = []
    total = 0
    for m, id_ in enumerate(ids):
        u = records["coco"][1][id_]
        size = records["coco"][0][id_]
        if t == "common":
            ii, a, b, n = triple(
                u, records["sama"][1][id_], records["rem"][1][id_], size
            )
        else:
            ii, a, b, n = matched(u, records[t][1][id_], size)
        selections.append(ii + old[0][m])
        first.append(a)
        second.append(b)
        total += n
    ix = np.concatenate(selections)
    a, b = np.vstack(first), np.vstack(second)
    base = old[1][ix]
    meta = {"eligible_before_frame_check": total, "changed_subset": len(ix)}
    if t == "common":
        mid = 0.5 * (a + b)
        meta.update(agreement(base, a, b))
    else:
        mid = 0.5 * (base[:, :4] + a)
        if total != read(REPORT / f"geometry_{s}.json")["pairs"][t]["matches"]:
            raise ValueError("Match count changed")
        np.testing.assert_allclose(
            edge_shift(base, a), -edge_shift(base, b), rtol=0, atol=1e-10
        )

    def apply(move):
        data = old[1].copy()
        data[ix, :4] = move
        return old[0], data, old[2]

    tests = [apply(z) for z in (a, b, mid)]
    if t != "common":
        plan = read(PLAN)
        rng = np.random.default_rng(
            [plan["seed"], study.PANELS.index(s), followup.ALTS.index(t)]
        )
        for _ in range(plan["draws"]):
            choose = rng.integers(0, 2, (len(ix), 1), dtype=np.int8)
            tests.append(apply(np.where(choose, a, b)))
    return meta, tests


def summary(t, values):
    x = np.asarray(values)
    result = {k: float(x[i]) for i, k in enumerate(FIXED[t])}
    if t != "common":
        result.update(
            random_sign_mean=float(x[3:].mean()),
            random_sign_q05_q95=np.quantile(x[3:], [0.05, 0.95]).tolist(),
        )
    return result


def run():
    if read(LOCK) != spec():
        raise ValueError("Changed design")
    records = {k: dataset.source(k) for k in dataset.FILES}
    methods = study.check()["within"]
    errors = []
    out = {}
    primary = read(REPORT / "result.json")
    for t in FIXED:
        panels = []
        by_panel = {}
        for s in study.PANELS:
            ids = sorted(dataset.split()[s])
            meta, targets = inputs(t, s, records, ids)
            weights = np.ones((1, len(ids)))
            observations = {}
            for k in methods:
                pred = predict.outputs(k)
                rows = [pred[i] for i in ids]
                detector = metric.Response(rows, CATS)
                baseline = primary["scores"][s][k]["stock_coco"][1]
                curve = []
                for j, target in enumerate(targets):
                    ap = detector.run(target, weights, CATS, (0.75,))[0, 0]
                    if k in CHECK and j < 3:
                        gt = np.split(target[1], target[0][1:-1])
                        gold = metric.official(rows, gt, CATS)[1]
                        np.testing.assert_allclose(ap, gold, rtol=0, atol=1e-8)
                        errors.append(float(np.max(abs(ap - gold))))
                    curve.append(float(ap.mean() - baseline))
                observations[k] = curve
                print(t, s, k, len(curve), flush=True)
            mean = np.mean(list(observations.values()), axis=0)
            panels.append(mean)
            by_panel[s] = {
                "support": meta,
                "models": observations,
                "mean": summary(t, mean),
            }
        by_panel["average"] = summary(t, np.mean(panels, axis=0))
        out[t] = by_panel
    seal(
        OUTPUT,
        {
            "lock": digest(LOCK),
            "spec": FIXED,
            "checks": len(errors) * 80,
            "max_error": max(errors),
            "results": out,
            "scope": "Fixed-roster AP75 differences against COCO stock. Quantiles are sign-assignment spread only.",
        },
    )


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        if LOCK.exists() or OUTPUT.exists():
            raise ValueError("Late lock")
        seal(LOCK, spec())
    elif sys.argv[1] == "run":
        run()
    else:
        raise ValueError("freeze or run")
