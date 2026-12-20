"""Immutable endpoints. Paired familywise inference plus factorial and display diagnostics."""

import json
from itertools import product

import numpy as np

from experiments.direction.base import KEY
from experiments.direction.metrics import (
    PROXIES,
    bootstrap,
    comparisons,
    external_sample,
)
from experiments.direction.verify_results import direct as reference
from experiments.frontier.paired import sample
from experiments.frontier.wider_ap import LEVELS, annotations, cached, evaluate, flags

from .data import OLD, OUT, ROOT, digest
from .panels import gt_for

CANDIDATE = "g1h1q1d1"
FAMILY = ("stock", "motion", "balanced", "yolo5m", "yolo11m")
PUBLIC = (*FAMILY, "start", "scrfd34", "scrfd10", "retina50")


def read(split, name):
    path = ROOT / f"{split}_{name}.npz"
    if digest(path) != path.with_suffix(".sha").read_text():
        raise ValueError("Stale predictions")
    with np.load(path) as f:
        return dict(f)


def previous(label):
    with np.load(OLD / f"{label}_val.npz") as f:
        return dict(f)


def names_for(split):
    if split == "wider":
        for k, source in [
            ("stock", KEY),
            ("scrfd34", "scrfd34"),
            ("scrfd10", "scrfd10"),
            ("retina50", "retina50"),
        ]:
            yield k, cached(source + "_640")
        for key in ("start", "balanced", "yolo11m", "yolo5m"):
            yield key, previous(key)
        yield "stock_replay", read(split, "arm_stock")
        yield "balanced_replay", read(split, "arm_balanced_replay")
        yield "motion", read(split, "arm_motion")
    else:
        yield "stock", read(split, "arm_stock")
        for k in ("balanced", "yolo11m", "yolo5m", "motion"):
            yield k, read(split, k)
        yield "balanced_replay", read(split, "arm_balanced_replay")
        yield "motion_replay", read(split, "arm_motion")
    yield "selected", read(split, "robust")
    for label in json.loads((ROOT / "routing.json").read_text()):
        if label not in ("stock", "motion"):
            yield label, read(split, "arm_" + label)


def factorial(values, levels):
    effects = {}
    for idx, name in enumerate(("geometry", "hard_negatives", "iou_order", "cross_domain")):
        diff = []
        for bits in product((0, 1), repeat=4):
            if bits[idx]:
                continue
            pair = list(bits)
            pair[idx] = 1
            diff.append(values["g{}h{}q{}d{}".format(*pair)] - values["g{}h{}q{}d{}".format(*bits)])
        delta = 100 * np.mean(diff, axis=0)
        ci = np.percentile(delta[1:], [2.5, 97.5], axis=0)
        effects[name] = {
            k: {"pp": float(delta[0, i]), "ci95": ci[:, i].tolist()} for i, k in enumerate(levels)
        }
    return effects


def at_half(rows, gt, external):
    if external:
        return reference(rows, gt)
    hits = false = 0
    for k, pred in rows.items():
        boxes, mask = gt[k]
        p = pred[pred[:, 4] >= 0.5]
        if not len(boxes) or not len(p):
            continue
        counted, tp = flags(p, boxes, mask)
        hits += int(tp[:, 2].sum())
        false += int(counted[:, 2].sum() - tp[:, 2].sum())
    return {"correct_at_half": hits, "false_at_half": false}


def summarize(split):
    external = split != "wider"
    gt = gt_for(split) if external else annotations()
    groups = {k: i for i, k in enumerate(sorted(gt))}
    levels = PROXIES if external else LEVELS
    w = bootstrap(len(groups) if external else 61)
    rows = {}
    diagnostics = {}
    for name, pred in names_for(split):
        if name in ("selected", "motion", "stock", "balanced", "yolo5m", "yolo11m", "start"):
            diagnostics[name] = at_half(pred, gt, external)
        if external:
            z = external_sample(pred, gt, groups, w)
            if name in diagnostics:
                np.testing.assert_allclose(z[0, 0], diagnostics[name]["ap50"], rtol=0, atol=1e-9)
                bad = np.array([not len(gt[k][0]) and np.any(pred[k][:, 4] >= 0.5) for k in sorted(gt)])
                diagnostics[name]["fp_rows"] = w @ bad.astype("d")
        else:
            z = sample(pred, w)
            np.testing.assert_allclose(z[0], list(evaluate(pred).values()), rtol=0, atol=1e-9)
        rows[name] = z
        print(split, name, len(pred), flush=True)
    checks = {"selected": CANDIDATE, "balanced": "balanced_replay"}
    checks["motion" if external else "stock"] = "motion_replay" if external else "stock_replay"
    errors = {
        key: float(100 * np.max(abs(rows[key][0] - rows[alias][0]))) for key, alias in checks.items()
    }
    if max(errors.values()) > 0.01:
        raise ValueError(f"Replay differs from deployment: {errors}")
    family = FAMILY if external else PUBLIC
    summary = comparisons(rows, levels, family)
    if external:
        total = sum(not len(t) for t, v in gt.values())
        counts = w @ np.array([not len(gt[k][0]) for k in sorted(gt)], "d")
        fp = {k: v.pop("fp_rows") for k, v in diagnostics.items()}
        for k, v in diagnostics.items():
            delta = 100 * (fp["selected"] - fp[k]) / counts
            v.update(
                empty_rate=float(fp[k][0] / total),
                selected_minus_rate_pp=float(delta[0]),
                fp_rate_ci95_pp=np.percentile(delta[1:], [2.5, 97.5]).tolist(),
            )
        summary.update(
            empty=total,
            faces=sum(int(v.sum()) for t, v in gt.values()),
            overall_vs_all_positive=all(
                summary["results"][k]["overall"]["selected_minus_pp"] > 0 for k in family
            ),
            overall_vs_all_lower_positive=all(
                np.quantile((rows["selected"] - rows[k])[1:, 0], 0.05 / len(family)) > 0 for k in family
            ),
        )
    summary.update(
        images=len(gt),
        locked_factorial=CANDIDATE,
        replay_error_pp=errors,
        at_half=diagnostics,
        effects=factorial(rows, levels),
    )
    (OUT / f"{split}.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    summarize("wider")
