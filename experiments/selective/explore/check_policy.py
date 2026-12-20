"""Recheck the paired perturbations through the packed bit-mask evaluator.

Report AP50 and AP75 at all three difficulty levels. Fused prediction lists
can be longer than a single detector output, so do not apply a new top-k.
"""

import json

import numpy as np

from experiments.frontier.wider_ap import annotations

from ..common import OUT, ROOT, digest, save
from ..public import pg_metrics as pg
from . import compare
from . import evaluate as study
from . import policy_sensitivity as sim


def aggregate(pred, gt, index, mass, geom):
    bits = np.concatenate(
        [pg.marks(pred[k], (sim.modify(b, *geom), mask)) for k, (b, mask) in gt.items()]
    )
    output = []
    for j in (0, 1):
        hist = np.column_stack(
            [
                np.bincount(index, weights=h, minlength=len(pg.GRID))
                for h in pg.matrix(bits[:, j]).T
            ]
        )
        output.extend(pg.integrate(hist, mass[None, :])[0].tolist())
    return np.array(output) * 100


def main():
    refs = json.loads((study.REPORT / "paired_decision.json").read_text())
    original = json.loads((OUT / "consensus/verification.json").read_text())["sets"][
        "all"
    ]["metrics"]
    gt = annotations()
    mass = sum(mask.sum(0) for _, mask in gt.values())
    paths = [
        ROOT / "explore/warm_quartet_dynamic.npz",
        ROOT / "consensus/quartet_consensus_v2.npz",
    ]
    assert [digest(p) for p in paths] == refs["input_sha256"][:2]
    preds = [compare.read(f) for f in paths]
    idx = [pg.bins(np.concatenate([p[k][:, 4] for k in gt])) for p in preds]
    results = {}
    for name, *geom in sim.POLICIES:
        a, b = [
            aggregate(p, gt, i, mass, geom) for p, i in zip(preds, idx, strict=True)
        ]
        if name == "original":
            np.testing.assert_allclose(
                [a, b], [original["dynamic"], original["v2"]], atol=1.0e-8, rtol=0.0
            )
        ref = refs["fusion_conditions"][name]
        np.testing.assert_allclose(
            [a[-1], b[-1]], [ref["first_pct"], ref["second_pct"]], atol=1.0e-8, rtol=0.0
        )
        results[name] = {
            "dynamic": a.tolist(),
            "v2": b.tolist(),
            "delta_pp": (b - a).tolist(),
        }
        print(name, np.round(b - a, 3), flush=True)
    save(
        study.REPORT / "check_policy.json",
        {
            "scope": "Post-hoc secondary endpoints. Packed TP/FP accumulation cross-check of all 22 Hard AP75 values. Same geometric intervention and annotations as paired_decision.",
            "script": digest(__file__),
            "conditions": results,
            "columns": [
                "AP50 Easy",
                "AP50 Medium",
                "AP50 Hard",
                "AP75 Easy",
                "AP75 Medium",
                "AP75 Hard",
            ],
        },
    )


if __name__ == "__main__":
    main()
