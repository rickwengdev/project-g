"""No-cap model summaries and optional paired public WIDER confidence intervals."""

from __future__ import annotations

import numpy as np

from . import catalog, results
from .pg_metrics import Sampler
from .pg_models import LEVELS, METHODS, active, digest, sha

ARMS = ("base", *METHODS)
GOALS = np.array([0.965, 0.955, 0.87])


def _stats(x):
    return {name: int(v) for name, v in zip(LEVELS, x, strict=True)}


def _interval(values):
    result = {}
    for i, level in enumerate(LEVELS):
        q = values[:, i]
        v = {"pp": float(q[0])}
        if len(q) > 1:
            v["ci95_pp"] = np.quantile(q[1:], [0.025, 0.975]).tolist()
        result[level] = v
    return result


def _arm_scores(item, model, boxes, sampler, iou):
    values = {}
    summary = {}
    for arm in ARMS:
        proof = item["arms"][arm]
        if arm in active(model):
            raw = proof["summary"]
            first = np.array([raw["AP" + str(iou)][n] for n in LEVELS])
            measured = first[None]
            if sampler is not None:
                data = results.read_evidence(model["key"], arm, boxes)
                measured = sampler.sample(data, iou)
                np.testing.assert_allclose(measured[0], first, rtol=0, atol=1e-10)
        else:
            raw = item["arms"]["base"]["summary"]
            measured = values["base"]
        values[arm] = measured
        summary[arm] = {
            "physical": proof["physical"],
            "sha256": proof["sha256"],
            "inferences": proof["inferences"],
            **raw,
        }
        # Use explicit difficulty order regardless of JSON key sorting.
        summary[arm]["passes_three_public_point_targets"] = all(
            raw["AP50"][n] >= t for n, t in zip(LEVELS, GOALS, strict=True)
        )
        if arm != "base":
            summary[arm]["paired_difference"] = _interval(
                (measured - values["base"]) * 100
            )
    return summary, values


def _family(groups, values, arm):
    return {
        family: np.mean([values[k][arm] for k in members], axis=0)
        for family, members in groups.items()
    }


def groups_for(snapshot):
    keys = set(snapshot["models"])
    complete = keys - {"y5p"}
    above = {
        k
        for k in complete
        if snapshot["models"][k]["before"]["total_mac"] > 24_000_000_000
    }
    return {
        "all_original_files_26": sorted(complete),
        "over_24G_8": sorted(above),
        "preregistered_18": snapshot["eligible"],
        "old_20": sorted(complete - set(snapshot["transfer_only"])),
        "new_5": snapshot["new_models"],
        "derived_y5p_only": ["y5p"],
    }


def _group(snapshot, expected, values):
    missing = sorted(set(expected) - set(values))
    if missing:
        return {"complete": False, "missing": missing}
    groups = {}
    for k in expected:
        groups.setdefault(snapshot["models"][k]["family"], []).append(k)
    record = {"complete": True, "members": expected, "families": groups, "methods": {}}
    base = _family(groups, values, "base")
    for a in METHODS:
        target = _family(groups, values, a)
        delta = np.stack([100 * (target[f] - base[f]) for f in groups])
        record["methods"][a] = {
            "n_changed": sum(
                not snapshot["models"][key][a]["abstain"] for key in expected
            ),
            "family_macro_delta": _interval(delta.mean(0)),
            "file_macro_delta": _interval(
                np.mean(
                    [100 * (values[k][a] - values[k]["base"]) for k in expected], axis=0
                )
            ),
            "n_improved_families": _stats((delta[:, 0, :] > 0).sum(0)),
            "per_family_delta": {
                f: _interval(d) for f, d in zip(groups, delta, strict=True)
            },
        }
    return record


def summarize(snapshot, requested, *, boxes=False, unit="event", draws=0, iou=50):
    if not 0 <= draws <= 50000 or iou not in {50, 75}:
        raise ValueError("Invalid paired analysis")
    inventory = results.inventory(snapshot, boxes, strong=True)
    names, counts = results.references()
    sample = (
        None
        if not draws
        else Sampler(names, counts, unit=unit, draws=draws, seed=snapshot["seed"])
    )
    missing = sorted(set(requested) - set(inventory))
    if len(missing) == len(requested):
        raise ValueError("No fresh public results for requested graphs")
    header = {
        "scope": "Public validation development comparison. No WIDER test-server scores. Primary display spans all original files, with historical subgroup retained.",
        "protocol_sha256": sha(catalog.canonical(catalog.definition())),
        "freeze": catalog.LOCK,
        "missing": missing,
        "requested": requested,
        "boxes": boxes,
        "resampling": {
            "unit": unit,
            "draws": draws,
            "seed": snapshot["seed"],
            "iou": iou,
            "method": "Same weights for every graph. Fixed all-image score normalization. Pointwise paired percentile intervals, descriptive only.",
        },
        "models": {},
    }
    values = {}
    for k in requested:
        if k not in inventory:
            continue
        rec = inventory[k]
        descriptor = catalog.describe(snapshot, k)
        result, values[k] = _arm_scores(rec["model"], descriptor, boxes, sample, iou)
        header["models"][k] = {
            "family": descriptor["family"],
            "conv_mac": descriptor["conv_mac"],
            "total_mac": descriptor["total_mac"],
            "derived_from": "yolo5m" if k == "y5p" else None,
            "job": rec["job"],
            "backend": rec["backend"],
            "record_sha256": digest(results.records(boxes) / k / "receipt.json"),
            "arms": result,
        }
        print("verified scores", k, result["base"]["AP50"], flush=True)
    header["groups"] = {
        name: _group(snapshot, keys, values)
        for name, keys in groups_for(snapshot).items()
    }
    prefix = "full" if boxes else "compact"
    label = f"{prefix}_{unit}_{draws}_iou{iou}"
    if len(requested) != 27 or missing:
        label += "_partial_" + sha(catalog.canonical(sorted(values)))[:10]
    out = catalog.OUT / (label + ".json")
    results.save(out, header)
    print("summary", out, "missing", missing)
    return header
