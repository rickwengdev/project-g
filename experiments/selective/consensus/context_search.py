"""Public development search, all geometric features computed without labels."""

import numpy as np
from scipy.special import expit, logit

from .dev import pointer, train
from .pilot import Table
from .public import OUT, write
from .rank_search import objective


def context(e, x, score):
    a = np.ascontiguousarray(
        np.column_stack(
            [x[:, :2] + 0.5 * x[:, 2:4], np.sqrt(x[:, 2] * x[:, 3]), score]
        ),
        dtype="d",
    )
    assert a.shape == (e.begin[-1], 4)
    out = np.empty_like(a)
    e.lib.compute_context.restype = None
    e.lib.compute_context(len(e.keys), pointer(e.begin), pointer(a), pointer(out))
    return out


def baseline():
    e, v = train()
    t = Table(e, v)
    x = t.geometry(dx=1, dy=1, dw=1, dh=1)
    m = e.closest(x)
    prior = np.log(np.clip(np.sqrt(x[:, 2] * x[:, 3]), 8, 80) / 24)
    top = t.top(t.q)
    total = (t.add(t.q * np.minimum(1, t.sim / 0.65)) - top).clip(min=0)
    conf = top + (1 - top) * (-np.expm1(-0.73 * total))
    ctx = context(e, x, conf)
    return e, t, x, m, prior, top, total, ctx


def experiment():
    e, _t, _x, m, prior, top, total, ctx = baseline()
    rows = []
    for k in [0.4, 0.7, 1.0, 1.3]:
        base = logit(top + (1 - top) * (-np.expm1(-k * total)))
        for b in [0.05, 0.15, 0.3, 0.45, 0.6, 0.8]:
            for channel in range(4):
                for coeff in [0.075, 0.15, 0.25, 0.4, 0.65, 1.0]:
                    eta = coeff * (-1 if channel == 2 else 1)
                    s = expit(0.55 * (base + b * prior + eta * ctx[:, channel]))
                    ap = e.metrics(m, s)
                    rows.append(
                        {
                            "rate": k,
                            "size": b,
                            "feature": channel,
                            "strength": eta,
                            "value": objective(ap),
                            "ap": ap.tolist(),
                        }
                    )
    rows.sort(key=lambda r: -r["value"])

    def show(r):
        print(
            r["rate"],
            r["size"],
            r["feature"],
            r["strength"],
            round(r["value"], 4),
            np.round(r["ap"], 4),
        )

    for r in rows[:8]:
        show(r)
    for channel in range(4):
        show(next(r for r in rows if r["feature"] == channel))
    for i in range(6):
        show(max(rows, key=lambda r: r["ap"][i]))
    write(OUT / "context_search.json", rows[:25])


if __name__ == "__main__":
    experiment()
