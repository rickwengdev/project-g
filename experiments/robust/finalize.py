"""Freeze all factorial contrasts at one development-selected strength."""

import json
from itertools import product

import numpy as np

from experiments.direction.base import KEY
from experiments.single.audit import verify_graph
from experiments.single.head import fold, load_graph

from .data import OUT, ROOT, digest
from .head import ZERO, compose, export, motion
from .learn import DOMAINS, samples, train


def run():
    best = json.loads((OUT / "strata.json").read_text())["best"]
    a, gain = float(best["weight"]), best["gain"]
    sets = [samples(d) for d in DOMAINS]
    filters = {}
    arms = {}
    for h, q, d in product((0, 1), repeat=3):
        k = f"h{h}q{q}d{d}"
        filters[k] = train(sets, hard=h, quality=q, domain=d, scale=a) * gain
        for g in (0, 1):
            arms[f"g{g}{k}"] = (k, g)
    with np.load(ROOT / "strata.npz") as f:
        np.testing.assert_allclose(filters["h1q1d1"], f[str(a)] * gain, atol=1e-6)
    for k, options in [
        ("pooled", {"penalty": False}),
        ("center_only", {"context": False}),
        ("pointwise", {"point": True, "penalty": False}),
    ]:
        filters[k] = train(sets, scale=a, **options) * gain
    with np.load(ROOT / "filters.npz") as f:
        filters["no_strata"] = f["h1q1d1"] * gain
        filters["pilot"] = f["h1q1d1"] * json.loads((OUT / "pilot.json").read_text())["winner"]["gain"]
    filters["half"] = filters["h1q1d1"] * 0.5
    filters["double"] = filters["h1q1d1"] * 2
    for k in list(filters)[8:]:
        arms[k] = (k, 1)
    filters["none"] = ZERO.copy()
    arms.update(stock=("none", 0), motion=("none", 1))
    np.savez(ROOT / "frozen.npz", **filters)
    (ROOT / "routing.json").write_text(json.dumps(arms))
    info = {
        name: export(name, weights, geometry)
        for name, weights, geometry in [
            ("robust", filters["h1q1d1"], True),
            ("motion", ZERO, True),
            ("rank_only", filters["h1q1d1"], False),
        ]
    }
    original = load_graph(KEY)
    geomodel = fold(KEY, motion())
    for k, (kind, g) in arms.items():
        net = compose(filters[kind], g)
        verify_graph(original, net)
        changes = verify_graph(geomodel if g else original, net)
        if not all("stride_cls" in n for n in changes):
            raise ValueError(k)
    summary = {
        "selected": "g1h1q1d1",
        "winner": best,
        "arms": arms,
        "checked_graphs": len(arms),
        "exports": info,
        "sha256": digest(ROOT / "frozen.npz"),
    }
    (OUT / "final.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary["winner"], flush=True)


if __name__ == "__main__":
    run()
