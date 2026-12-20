"""Public development-only score/geometry search. The blind set is never opened."""

import numpy as np
from scipy.special import expit, logit
from scipy.stats import qmc

from .context_search import baseline
from .public import OUT, write
from .rank_search import REFERENCE


def value(ap):
    d = ap - REFERENCE
    return float(
        d @ [1.2, 1.8, 4.0, 0.18, 0.22, 0.31]
        + min(0, d[0] - 0.10) * 8
        + min(0, d[1] - 0.10) * 8
        + min(0, d[2] - 0.10) * 12
        + min(0, min(d[3:])) * 3
    )


def scores(
    t,
    prior,
    ctx,
    h=0.9,
    l=0.7,
    w=0.9,
    rate=0.8,
    area=0.2,
    neighborhood=0.1,
    power=1.0,
    shape=0.5,
    adjust=0.0,
    conf=0.0,
):
    p = t.p * t.by([1.0, h, l, w])
    p *= np.where((t.j == 1) & (t.u > 176), 0.79, 1.0)
    if adjust:
        p *= np.where(t.j == 0, 1.0, (1 - adjust * (1 - t.p)))
    top = t.top(p)
    total = t.add(p**power * t.sim**shape)
    index = t.rows
    q = t.top((p == top[index]) * (p**power) * t.sim**shape)
    total = np.maximum(total - q, 0.0)
    s = logit(np.clip(top + (1 - top) * (-np.expm1(-rate * total)), 1e-6, 0.999999))
    s += area * prior + neighborhood * ctx[:, 0] + conf * ctx[:, 3]
    return expit(0.60 * s)


def scan():
    e, t, _x, m, prior, _top, _total, ctx = baseline()
    params = np.asarray(
        [
            [0.82, 0.99],
            [0.55, 0.95],
            [0.8, 1],
            [0.45, 1.6],
            [0.05, 0.4],
            [0, 0.25],
            [0.65, 2.25],
            [0, 2.5],
            [0, 0.45],
            [0, 0.27],
        ]
    )
    rows = []
    for j, z in enumerate(qmc.Sobol(d=len(params), seed=814).random_base2(8)):
        q = params[:, 0] + z * (params[:, 1] - params[:, 0])
        s = scores(t, prior, ctx, *q)
        a = e.metrics(m, s)
        rows.append({"q": q.tolist(), "ap": a.tolist(), "value": value(a)})
        if j % 64 == 63:
            print(j, max(r["value"] for r in rows), flush=True)
    rows.sort(key=lambda r: -r["value"])
    for r in rows[:7]:
        print(np.round(r["q"], 3), np.round(r["ap"], 3), round(r["value"], 4))
    for n in (5, 10, 20, 50):
        q = np.median([a["q"] for a in rows[:n]], axis=0)
        a = e.metrics(m, scores(t, prior, ctx, *q))
        print("median", n, np.round(q, 3), np.round(a, 3), round(value(a), 4))
    print("best hard", max(rows, key=lambda r: r["ap"][2]))
    write(OUT / "score_scan.json", {"scenarios": len(rows), "top": rows[:20]})


if __name__ == "__main__":
    scan()
