"""Predefined comparisons and stop rule. No role for supplemental scores in dispatch."""

from __future__ import annotations

import csv

import numpy as np

from . import protocol, study
from .sources import REPORT, digest, read, seal

PANELS = study.PANELS
EPS = study.RHO
THRESHOLD = 0.10


def sign(x):
    return np.where(x > EPS, 1, np.where(x < -EPS, -1, 0))


def label(pair):
    a, j, b, h = pair
    return f"{b} {h} - {a} {j}"


def differences(banks, group, tag, index):
    segments = []
    for s in PANELS:
        pairs = []
        for a, u, b, v in group:

            def take(k, arm, vote, s=s):
                return banks[s][k][arm, vote][index]

            left = take(b, v, "coco") - take(a, u, "coco")
            right = take(b, v, tag) - take(a, u, tag)
            pairs.append(np.stack([left, right, right - left]))
        segments.append(np.stack(pairs))
    return np.stack(segments)


def decisions(left, right):
    if left.shape != right.shape or left.shape[0] != 2:
        raise ValueError("Require two panels")
    reversal = sign(left) * sign(right) < 0
    margin = (np.minimum(abs(left), abs(right)) >= THRESHOLD) & reversal
    replication = reversal.all(0) & (sign(left[0]) == sign(left[1]))
    strong = replication & margin.all(0)
    return reversal, margin, replication, strong


def simultaneous(all_d):
    z = all_d[..., 1:]
    sd = np.std(z, axis=-1, ddof=1)
    maximum = (
        (abs(z - all_d[..., :1]) / sd.clip(EPS)[..., None])
        .reshape(-1, study.DRAWS)
        .max(0)
    )
    return float(np.quantile(maximum, 0.95))


def compare(d, keys, critical=None):
    # [panel, comparison, COCO/change-set/interaction, draw including original]
    first = d[:, :, 0, 0]
    second = d[:, :, 1, 0]
    flips, large, repl, material = decisions(first, second)
    info = {
        "pairs": len(keys),
        "flips": flips.sum(1).tolist(),
        "material": large.sum(1).tolist(),
        "replicated": int(repl.sum()),
        "replicated_material": int(material.sum()),
        "details": [],
    }
    upper = lower = point = None
    supported = np.zeros(len(keys), bool)
    if d.shape[-1] > 1:
        point = np.quantile(d[..., 1:], [0.025, 0.975], axis=-1)
    if critical is not None:
        stdev = d[..., 1:].std(-1, ddof=1)
        lower = d[..., 0] - critical * stdev
        upper = d[..., 0] + critical * stdev
        crossed = ((lower[:, :, 0] > EPS) & (upper[:, :, 1] < -EPS)) | (
            (lower[:, :, 1] > EPS) & (upper[:, :, 0] < -EPS)
        )
        supported = repl & crossed.all(0)
        info["supported"] = int(supported.sum())
        info["material_supported"] = int((material & supported).sum())
        info["supported_change_each"] = (
            (np.maximum(lower[:, :, 2], -upper[:, :, 2]) > EPS).sum(1).tolist()
        )
    for j, p in enumerate(keys):
        item = {
            "key": label(p),
            "spec": list(p),
            "values": d[:, j, :, 0].tolist(),
            "flip": flips[:, j].tolist(),
            "material": large[:, j].tolist(),
            "replicated": bool(repl[j]),
            "replicated_material": bool(material[j]),
        }
        if point is not None:
            item.update(pointwise95=point[:, :, j].tolist())
        if critical is not None:
            item.update(
                lower=lower[:, j].tolist(),
                upper=upper[:, j].tolist(),
                supported=bool(supported[j]),
            )
        info["details"].append(item)
    return info


def count(x):
    return {k: v for k, v in x.items() if k != "details"}


def decide(a, b):
    fam = sorted(
        {
            protocol.family(x["spec"][0])
            for x in a["details"]
            if x["replicated_material"]
        }
    )
    left, right = a["replicated_material"], b["replicated_material"]
    if left >= 3 and len(fam) >= 2 and left - right >= 2 and a["supported"] >= 1:
        verdict = "proceed"
    elif max(left, right) <= 1 and a["supported"] + b["supported"] == 0:
        verdict = "stop_flip_methods"
    else:
        verdict = "inconclusive"
    return {
        "decision": verdict,
        "within": count(a),
        "across": count(b),
        "replicated_material_families": fam,
        "tests": {
            "at_least_three": left >= 3,
            "at_least_two_families": len(fam) >= 2,
            "margin_two_pairs": left - right >= 2,
            "at_least_one_supported": a["supported"] >= 1,
        },
    }


def main():
    w, b, all_pairs, baseline = study.pairs()
    banks = {}
    errors = []
    point = {}
    hashes = {}
    for s in PANELS:
        banks[s] = {}
        point[s] = {}
        expected = read(REPORT / ("geometry_" + s + ".json"))["weights"]
        for k in baseline:
            values, item = study.records(k, s)
            if expected != item["resampling"]:
                raise ValueError("Unpaired draws")
            if item["panel"] != s or item["key"] != k:
                raise ValueError("Other endpoint")
            banks[s][k] = values
            errors.extend(item["pycocotools_error"].values())
            point[s][k] = {a: v["mean"] for a, v in item["points"].items()}
            hashes[s + "_" + k] = digest(REPORT / "evidence" / (s + "_" + k + ".json"))
    primary = differences(banks, w + b, "sama", 1)
    c = simultaneous(primary)
    result = {}
    for t in study.TAGS[1:]:
        for i, name in enumerate(study.TARGETS):
            value = differences(banks, w + b, t, i)
            crit = c if t == "sama" and i == 1 else None
            records = {
                "within": compare(value[:, : len(w)], w, crit),
                "across": compare(value[:, len(w) :], b, crit),
            }
            stress = [(k, "stock", k, "expand") for k in baseline]
            records["expand"] = compare(differences(banks, stress, t, i), stress)
            for title, lo, hi in [
                ("gap_lt_1", 0, 1),
                ("gap_1_to_5", 1, 5),
                ("gap_gt_5", 5, np.inf),
                ("nearest", 0, np.inf),
            ]:
                selected = [
                    p
                    for p in all_pairs
                    if (
                        abs(baseline[p[0]] - baseline[p[2]]) < 1
                        if title == "gap_lt_1"
                        else abs(baseline[p[0]] - baseline[p[2]]) > 5
                        if title == "gap_gt_5"
                        else lo <= abs(baseline[p[0]] - baseline[p[2]]) <= hi
                    )
                ]
                if title == "nearest":
                    selected = selected[:10]
                if selected:
                    records[title] = compare(
                        differences(banks, selected, t, i), selected
                    )
                else:
                    records[title] = {"pairs": 0, "details": []}
            result[t + "_" + name] = records
    main = result["sama_AP75"]
    outcome = decide(main["within"], main["across"])
    csv_file = REPORT / "comparisons.csv"
    with csv_file.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "endpoint",
                "type",
                "difference_B_minus_A",
                "split",
                "original_pp",
                "alternative_pp",
                "interaction_pp",
                "flip",
                "material",
                "replicated",
                "replicated_material",
                "simultaneous_flip",
            ]
        )
        for metric, groups in result.items():
            for key, info in groups.items():
                for row in info["details"]:
                    for j, s in enumerate(PANELS):
                        writer.writerow(
                            [
                                metric,
                                key,
                                row["key"],
                                s,
                                *row["values"][j],
                                row["flip"][j],
                                row["material"][j],
                                row["replicated"],
                                row["replicated_material"],
                                row.get("supported", ""),
                            ]
                        )
    seal(
        REPORT / "result.json",
        {
            "lock": digest(study.SEAL),
            "inputs": hashes,
            "categories": 80,
            "panels": PANELS,
            "columns": [
                "COCO delta (second - first)",
                "alternative delta",
                "alternative minus COCO delta",
            ],
            "all": result,
            "main": outcome,
            "critical": c,
            "score_keys": study.TARGETS,
            "nearest_calibration_ap75": baseline,
            "scores": point,
            "official_cells": len(errors) * 160,
            "max_error": max(errors),
            "table": digest(csv_file),
            "scope": "Local predeclared test on public detector outputs. Not an official benchmark submission or an independent random sample of models. A and B are disjoint images, not two independent annotation teams.",
        },
    )
    print(outcome, flush=True)


if __name__ == "__main__":
    main()
