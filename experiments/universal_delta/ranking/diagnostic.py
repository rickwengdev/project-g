"""Recheck the historical four-view result from fixed post-NMS prediction files."""

from __future__ import annotations

from fractions import Fraction as Q

import numpy as np

from experiments.frontier.wider_ap import annotations
from experiments.selective.common import OUT, ROOT
from experiments.selective.explore import compare

from ..common import digest, read, save
from . import curve, study, verify


def main():
    reference = read(OUT / "explore/val/paired_decision.json")["fusion_conditions"]
    files = {
        "dynamic": ROOT / "explore/warm_quartet_dynamic.npz",
        "v2": ROOT / "consensus/quartet_consensus_v2.npz",
    }
    gt = annotations()
    target = list(gt.values())
    raw = {k: compare.read(p) for k, p in files.items()}
    rows = {k: [m[n] for n in gt] for k, m in raw.items()}
    meta = read(OUT / "consensus/verification.json")["sets"]["all"]["metrics"]
    scores = {}
    for axis, d in enumerate(study.AXES):
        result = {}
        for iou in (75, 50):
            paths = {}
            for arm, p in rows.items():
                expected = meta[arm][:3] if iou == 50 else meta[arm][3:]
                study.capture("quartet", arm, d, iou, p, target, expected)
                c, _ = study.cached("quartet", arm, d, iou)
                paths[arm] = c.scalar(2)
                if iou == 75:
                    for x in (-1, -0.5, 0, 0.5, 1):
                        field = "first_pct" if arm == "dynamic" else "second_pct"
                        label = f"{d}{x:+g}px" if x else "original"
                        np.testing.assert_allclose(
                            c.at(Q(x))[-1], reference[label][field], rtol=0, atol=1.0e-8
                        )
            paired = curve.difference(paths["v2"], paths["dynamic"], Q(1))
            out = curve.stable(paired)
            out["plot"] = [
                [j / 100, float(paired.at(Q(j, 100)))] for j in range(-100, 101)
            ]
            out["independent"] = [
                float(paths["v2"].y.min() - paths["dynamic"].y.max()),
                float(paths["v2"].y.max() - paths["dynamic"].y.min()),
            ]
            if out["radius"] is not None:
                # Validate a point in the first opposite open interval with
                # the original floating point evaluator, separately from a tie.
                bad = [
                    j
                    for j in range(1, len(paired.y), 2)
                    if paired.y[j] * out["nominal"] < 0
                ]
                if bad:
                    j = min(bad, key=lambda i: abs(paired.where(i)))
                    t = paired.where(j)
                    contrasts = [
                        verify.reference(p, target, axis, t, iou)[2]
                        for p in rows.values()
                    ]
                    diff = contrasts[1] - contrasts[0]
                    np.testing.assert_allclose(diff, paired.y[j], rtol=0, atol=1.0e-8)
                    out["recheck"] = {
                        "shift": float(t),
                        "difference": float(diff),
                        "original": float(contrasts[0]),
                        "v2": float(contrasts[1]),
                    }
            result[str(iou)] = out
            print(d, iou, out["nominal"], out["radius"], out.get("recheck"), flush=True)
        scores[d] = result
    save(
        study.REPORT / "quartet.json",
        {
            "lock": study.lock(),
            "inputs": {k: digest(p) for k, p in files.items()},
            "axes": scores,
            "scope": "Same fixed four-view predictions, reused WIDER validation. First loss of strict original ordering in [-1,1], not an empirical distribution of annotation bias. Intersections are exact rationals; AP uses the repository FP64 bins.",
        },
        once=True,
    )


if __name__ == "__main__":
    main()
