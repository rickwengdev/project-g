"""Pair true on-graph outputs with score-preserving low-cost calibrations."""

from __future__ import annotations

import numpy as np

from experiments.selective.public import results

from ..common import digest, read, save
from . import public_report as study
from . import wider


def main():
    names, counts = results.references()
    run = read(study.REPORT / "physical.json")
    match = read(study.REPORT / "post.json")
    sampler = study.pg.Sampler(names, counts, "event", study.DRAWS, study.SEED)
    controls = (
        "base",
        "constant4",
        "worst4",
        "mean4",
        "corrected",
        "affine4",
        "worst_affine",
        "canvas4",
    )
    if not all(a["output"] and a["input"] for a in run["parity"].values()):
        raise ValueError("Physical and replay source differ")
    families = {k: b["family"] for k, b in read(study.cal.LOCK)["models"].items()}
    if not (run["head"] == match["head"] == digest(study.cal.LOCK)):
        raise ValueError("Operator lock drift")
    points = {}
    draws = {}
    for k in families:
        p = study.WORK / (k + ".npz")
        record = results.records(True) / k / "receipt.json"
        if p.with_suffix(".ok").read_text() != run["head"] + digest(record) + digest(
            study.__file__
        ) + digest(p):
            raise ValueError("Calibration evidence changed")
        with np.load(p) as z:
            draws[k] = {a: z[a] for a in controls}
        for a in ("base", "folded"):
            t = wider.load(k, a)
            values = 100 * np.stack([sampler.sample(t, i) for i in (50, 75)], axis=1)
            if a == "base":
                np.testing.assert_allclose(values, draws[k][a], rtol=0, atol=1.0e-10)
            draws[k][a] = values
        points[k] = {a: t[0].tolist() for a, t in draws[k].items()}
        print(k, flush=True)
    output = study.summarize(
        points,
        draws,
        families,
        (*controls, "folded"),
        [("folded", a) for a in controls],
    )
    for key in ("base", "folded"):
        np.testing.assert_allclose(output["mean"][key], run["mean"][key], atol=1.0e-10)
    save(
        study.REPORT / "deployment.json",
        {
            "post": digest(study.REPORT / "post.json"),
            "physical": digest(study.REPORT / "physical.json"),
            "seed": study.SEED,
            "draws": study.DRAWS,
            "scope": "Post-hoc physical graph vs calibrated box controls. Baseline prediction bytes identical; all 4,000 shared event resamples independently matched. Pointwise CIs only.",
            **output,
        },
        once=True,
    )
    print("folded vs constant", output["paired"]["folded-constant4"], flush=True)


if __name__ == "__main__":
    main()
