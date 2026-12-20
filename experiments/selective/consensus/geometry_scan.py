"""Scale-dependent measurement and priors on public development data only."""

from time import perf_counter

import numpy as np
from scipy.stats import qmc

from .calibration_scan import scores, value
from .context_search import baseline
from .public import OUT, write

RANK = (0.925, 0.6, 0.925, 1.0, 0.16, 0.09, 1.15, 0.70, 1 / 3, 0.1)


def profile(
    t,
    gamma=2.0,
    similarity=1.5,
    noise=2.0,
    source=1.0,
    tiny=1.0,
    x=1.0,
    y=1.0,
    w=1.0,
    h=1.0,
    growth=0.0,
    ratio=0.0,
    quant=0.0,
):
    weights = (
        (t.q**gamma)
        * (t.sim**similarity)
        / (t.sigma**noise)
        * t.by([source, 1.0, tiny, 1.0])
    )
    mass = t.add(weights).clip(min=1e-12)

    def mean(v):
        return t.add(weights * v) / mass

    cx = mean(t.x + x * t.dx)
    cy = mean(t.y + y * t.dy)
    ww = np.exp(mean(np.log((t.w + w * t.dw + growth).clip(0.4))))
    hh = np.exp(mean(np.log((t.h + h * t.dh + growth).clip(0.4))))
    degree = np.clip(32 / np.sqrt(ww * hh), 0, 1)
    shape = ratio * degree * 0.5 * (np.log(0.78) - np.log(ww / hh))
    ww = ww * np.exp(shape)
    hh = hh * np.exp(-shape)
    boxes = np.column_stack([cx - ww * 0.5, cy - hh * 0.5, ww, hh])
    return (boxes + quant * (np.round(boxes) - boxes)).astype("f")


def run():
    e, t, _x, m, prior, _top, _total, ctx = baseline()
    s = scores(t, prior, ctx, *RANK)
    print("base", e.metrics(m, s), flush=True)
    for ratio in [-0.1, 0.0, 0.08, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7]:
        a = e.metrics(e.closest(profile(t, ratio=ratio)), s)
        print("ratio", ratio, np.round(a, 3), round(value(a), 3), flush=True)
    params = np.asarray(
        [
            [0.75, 4],
            [0.05, 3.0],
            [0, 3],
            [0.7, 2.8],
            [0.6, 1.8],
            [0.75, 1.25],
            [0.4, 1.4],
            [0.25, 1.3],
            [0, 1.7],
            [-0.1, 0.4],
            [-0.05, 0.35],
            [-0.1, 0.25],
        ]
    )
    rows = []
    start = perf_counter()
    for j, z in enumerate(qmc.Sobol(d=len(params), seed=874).random_base2(8)):
        q = params[:, 0] + z * (params[:, 1] - params[:, 0])
        a = e.metrics(e.closest(profile(t, *q)), s)
        rows.append({"q": q.tolist(), "ap": a.tolist(), "value": value(a)})
        if j % 64 == 63:
            print(
                j,
                max(r["value"] for r in rows),
                round(perf_counter() - start, 2),
                flush=True,
            )
    rows.sort(key=lambda r: -r["value"])
    for r in rows[:5]:
        print(np.round(r["q"], 3), np.round(r["ap"], 3), round(r["value"], 4))
    for n in (5, 10, 20, 50):
        q = np.median([a["q"] for a in rows[:n]], axis=0)
        a = e.metrics(e.closest(profile(t, *q)), s)
        print("median", n, np.round(q, 3), np.round(a, 3), round(value(a), 4))
    print("best strict hard", max(rows, key=lambda r: r["ap"][5]))
    write(OUT / "geometry_scan.json", {"scenarios": len(rows), "top": rows[:20]})


if __name__ == "__main__":
    run()
