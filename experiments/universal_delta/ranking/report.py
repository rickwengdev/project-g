"""Comparison on common horizontal and vertical annotation policies."""

from __future__ import annotations

import csv
import sys
from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache

import numpy as np

from ..common import digest, read, save
from . import curve, study

FAMILIES = {k: e["family"] for k, e in read(study.cal.LOCK)["models"].items()}
GROUP = Counter(FAMILIES.values())
WEIGHTS = {k: 1.0 / len(GROUP) / GROUP[f] for k, f in FAMILIES.items()}


def weighted(traces, weights):
    # Sparse jump representation preserves exact event positions. Do not
    # combine independently favorable policies for different checkpoints.
    changes = {}
    for k, f in traces.items():
        change = np.diff(f.y, prepend=0.0) * weights[k]
        for i, t in enumerate(f.x):
            if t not in changes:
                changes[t] = [0.0, 0.0]
            step = changes[t]
            step[0] += change[2 * i]
            if 2 * i + 1 < len(change):
                step[1] += change[2 * i + 1]
    knots = tuple(sorted(changes))
    levels = np.array([changes[x] for x in knots]).ravel()[:-1].cumsum()
    combined = curve.Curve(knots, levels).compressed()
    for p in (knots[0], Q(0), knots[-1]):
        expected = sum(f.at(p) * weights[k] for k, f in traces.items())
        np.testing.assert_allclose(combined.at(p), expected, atol=2.0e-8, rtol=0.0)
    return combined


def summary(traces, radius):
    v = weighted(traces, WEIGHTS)
    status = curve.stable(v)
    minima = {k: float(f.y.min()) for k, f in traces.items()}
    status["independent_min"] = sum(minima[k] * WEIGHTS[k] for k in minima)
    status["independent_max"] = sum(
        float(f.y.max()) * WEIGHTS[k] for k, f in traces.items()
    )
    status["positive_nominal"] = sum(bool(c.at(0) > 1.0e-10) for c in traces.values())
    status["positive_everywhere"] = sum(b > 1.0e-10 for b in minima.values())
    status["negative_somewhere"] = sum(b < -1.0e-10 for b in minima.values())
    status["plot"] = [
        [float(i * radius / 50), float(v.at(i * radius / 50))] for i in range(-50, 51)
    ]
    status["per_model"] = {k: curve.stable(f) for k, f in traces.items()}
    return status


def analyze(physical):
    selector = read(study.LOCK)["models"]
    base = read(study.pub.REPORT / "physical.json") if physical else {}
    prefix = "physical" if physical else "scalar"
    table = []
    report = {}
    for axis in study.AXES:
        info = {}
        arcs = 0

        @lru_cache(maxsize=8)
        def fetch(k, arm, iou, axis=axis):
            return study.cached(k, arm, axis, iou)[0].scalar(2)

        if not physical:
            for iou in (75, 50):
                records = {a: {} for a in study.ARMS[1:]}
                for k, family in FAMILIES.items():
                    source, meta = study.cached(k, "base", axis, iou)
                    arcs += meta["vertices"]
                    hard = source.scalar(2)
                    fit = selector[k][axis]
                    for a, d in fit["shifts"].items():
                        if a == "zero":
                            continue
                        new = hard.shifted(Q(d))
                        c = curve.difference(new, hard, study.RADIUS)
                        records[a][k] = c
                        table.append(
                            [
                                k,
                                family,
                                axis,
                                iou,
                                a,
                                d,
                                fit["minimum"][a],
                                *list(source.at(-Q(d))),
                                float(c.at(0)),
                                float(c.y.min()),
                                float(c.y.max()),
                            ]
                        )
                for a, z in records.items():
                    name = f"ap{iou}_{a}"
                    info[name] = summary(z, study.RADIUS)
                    print(
                        axis,
                        name,
                        info[name]["nominal"],
                        info[name]["minimum"],
                        flush=True,
                    )
                del records
        comparisons = (
            [("folded", "paired")]
            if physical
            else [("worst4", "base"), ("constant4", "base"), ("worst4", "constant4")]
        )
        for a, b in comparisons:
            traces = {}
            for k in FAMILIES:
                reference = b
                if physical and base["parity"][k]["output"]:
                    reference = "base"
                traces[k] = curve.difference(
                    fetch(k, a, 75), fetch(k, reference, 75), Q(1)
                )
            name = a + "-" + b
            info[name] = summary(traces, Q(1))
            print(axis, name, info[name]["nominal"], info[name]["radius"], flush=True)
        if not physical:
            for a, b in [
                ("y7", "scrfd34plain"),
                ("y7", "yunet"),
                ("scrfd34plain", "scrfd34"),
            ]:
                info[a + "-" + b] = curve.stable(
                    curve.difference(fetch(a, "base", 75), fetch(b, "base", 75), Q(1))
                )
        fetch.cache_clear()
        report[axis] = {"profiles": info, "base_vertices": arcs}
    out = {
        "lock": study.lock(),
        "script": digest(__file__),
        "axes": report,
        "scope": "WIDER validation, previously used for development. Every ranking profile is Hard only. One real-valued translation axis at a time, with both models evaluated under the same label policy. Family-balanced mean of 26 weights. Positive throughout means strictly positive on every vertex and open interval. No statistical significance implied by a minimum or maximum.",
    }
    if not physical:
        f = study.REPORT / "translations.csv"
        with f.open("w", newline="") as dest:
            w = csv.writer(dest)
            w.writerow(
                [
                    "model",
                    "family",
                    "axis",
                    "iou",
                    "method",
                    "delta",
                    "calib_min75",
                    "easy",
                    "medium",
                    "hard",
                    "nominal_gain",
                    "test_min",
                    "test_max",
                ]
            )
            w.writerows(table)
        out["csv"] = digest(f)
        proofs = [p["proof"] for c in selector.values() for p in c.values()]
        out["certificates"] = {
            "n": len(proofs),
            "tight": sum(bool(v["tight"]) for v in proofs),
            "active": sum(v["deploy"] != 0 for v in proofs),
            "positive_upper": sum(v["upper"] > 1.0e-9 for v in proofs),
            "largest_deployed_gap": max(v["deploy_gap"] for v in proofs),
        }
    save(study.REPORT / (prefix + ".json"), out, once=True)


if __name__ == "__main__":
    if sys.argv[1] not in ("scalar", "physical"):
        raise ValueError("Unknown study")
    analyze(sys.argv[1] == "physical")
