"""A bounded family of hand-written score functions, public development only."""

from time import perf_counter

import numpy as np
from scipy.special import expit, logit

from .dev import train
from .pilot import Table
from .public import OUT, write


def objective(ap):
    # Gain relative to the dynamic comparison on this development subset.
    gain = ap - REFERENCE
    # Emphasize the three AP50 settings without allowing a strict-overlap collapse.
    return float(
        gain[:3] @ [2, 2, 2.6]
        + gain[3:] @ [0.25, 0.3, 0.35]
        + min(0.0, min(gain[:3])) * 10
        + min(0.0, min(gain[3:])) * 2
    )


REFERENCE = np.array([97.1201, 96.3667, 92.3672, 80.0461, 76.8878, 59.3445])


def base():
    e, v = train()
    table = Table(e, v)
    boxes = table.geometry(dx=1, dy=1, dw=1, dh=1)
    matched = e.closest(boxes)
    area = np.sqrt(boxes[:, 2] * boxes[:, 3]).astype("d")
    return e, table, matched, area


def run():
    e, t, m, size = base()
    prior = np.log(np.clip(size, 8, 80) / 24)
    top = t.top(t.q)
    total = t.add(t.q * np.minimum(1.0, t.sim / 0.65)) - top
    start = perf_counter()
    rows = []
    for rule in ("exp", "sum", "logit", "odds"):
        for k in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]:
            if rule == "exp":
                z = logit(top + (1 - top) * (-np.expm1(-k * total)))
            if rule == "sum":
                z = 3 * (top + k * total)
            if rule == "logit":
                z = logit(top) + k * total
            if rule == "odds":
                z = logit(top) + k * np.log1p(total)
            for b in [-0.25, 0, 0.15, 0.3, 0.45, 0.65, 0.9, 1.2]:
                s = expit(0.6 * (z + b * prior))
                ap = e.metrics(m, s)
                rows.append(
                    {
                        "rule": rule,
                        "k": k,
                        "b": b,
                        "ap": ap.tolist(),
                        "value": objective(ap),
                    }
                )
    rows.sort(key=lambda x: -x["value"])
    for r in rows[:14]:
        print(r["rule"], r["k"], r["b"], np.round(r["ap"], 3), round(r["value"], 4))
    for x in range(6):
        r = max(rows, key=lambda r: r["ap"][x])
        print("single", x, r["rule"], r["k"], r["b"], np.round(r["ap"], 3))
    print("Elapsed", perf_counter() - start)
    write(OUT / "rank_search.json", rows)


if __name__ == "__main__":
    run()
