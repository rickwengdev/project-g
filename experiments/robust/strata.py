"""Dev-only check for large face regressions, prior to locking the model."""

import json

import numpy as np

from .data import OUT, ROOT
from .learn import DOMAINS, samples, train
from .selection import criterion, evaluate, plan


def run():
    sets = [samples(k) for k in DOMAINS]
    filters = {"0": plan()["h1q1d1"]}
    for a in (0.35, 0.7, 1.0):
        filters[str(a)] = train(sets, scale=a)
    w, u = [evaluate(d, filters) for d in DOMAINS]
    wb, ub = w["geometry", 0.0], u["geometry", 0.0]
    # Favor simultaneous performance over mean gains. Impose at most
    # 0.02pp regression on each WIDER proxy and require fewer false alarms.
    records = []
    for key, g in w:
        a = w[key, g]
        b = u[key, g]
        fits = (
            all(a[str(h)] >= wb[str(h)] - 0.0002 for h in (50, 25, 10))
            and b["empty_with_fp"] <= ub["empty_with_fp"]
            and b["0"] >= ub["0"]
        )
        records.append(
            {
                "weight": key,
                "gain": g,
                "wider": a,
                "ufdd": b,
                "eligible": bool(fits),
                "objective": criterion(a, b, wb, ub),
            }
        )
    best = max((r for r in records if r["eligible"]), key=lambda r: r["objective"])
    (OUT / "strata.json").write_text(json.dumps({"best": best, "grid": records}, indent=2) + "\n")
    np.savez(ROOT / "strata.npz", **filters)
    print(best, flush=True)


if __name__ == "__main__":
    run()
