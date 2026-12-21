"""Exploratory crowd and small-face evaluation. Only reads caller-provided arrays."""

from __future__ import annotations

import json

import numpy as np

from . import bootstrap as boot
from .matching import Matches, Truth, fraction, thresholds


def _misses(m, cut):
    missing = m.score <= cut
    # A surviving neighbor can itself overlap the missed target at IoU >= 0.5.
    # Prefer direct raw evidence to labeling this ambiguous case as competition.
    compatible = (
        missing & (m.suppressed > cut)
        if m.suppressed is not None
        else np.zeros_like(missing)
    )
    conflict = missing & (m.best > cut) & ~compatible
    rejected = missing & np.isfinite(m.best) & (m.best <= cut) & ~compatible
    unsupported = missing & ~np.isfinite(m.best)
    d = {"match_competition": conflict, "post_below_threshold": rejected}
    if m.pre is None:
        d["no_post_overlap"] = unsupported
    else:
        d["nms_compatible"] = compatible
        d["pre_only_other"] = unsupported & (m.pre > cut) & ~compatible
        d["pre_below_threshold"] = unsupported & np.isfinite(m.pre) & (m.pre <= cut)
        d["no_pre_or_post_overlap"] = unsupported & ~np.isfinite(m.pre)
    if not np.array_equal(sum(v.astype(int) for v in d.values()), missing.astype(int)):
        raise AssertionError("Non-exhaustive miss partitions")
    return d


def _counts(groups, mask):
    return {label: int(np.sum(mask & flags)) for label, flags in groups.items()}


def _point(t, m, cut):
    hit = m.score > cut
    fp_mask = m.fp_score > cut
    fp = int(fp_mask.sum())
    tp = int(hit.sum())
    empty_hits = np.bincount(m.fp_image[fp_mask], minlength=len(t.keys))[t.empty]
    by_kind = np.bincount(m.fp_type[fp_mask], minlength=3)
    a, b = t.near_pairs.T
    jointly = hit[a] & hit[b]
    miss = _misses(m, cut)
    subsets = {}
    for k, flag in t.masks.items():
        n = int(flag.sum())
        y = int((hit & flag).sum())
        subsets[k] = {"faces": n, "tp": y, "recall": fraction(y, n)}
    item = {
        "exclude_score_le": float(cut) if np.isfinite(cut) else None,
        "tp": tp,
        "fp": fp,
        "fppi": fp / len(t.keys),
        "precision": fraction(tp, tp + fp),
        "recall": fraction(tp, len(t.face_image)),
        "ignored_predictions": int(np.sum(m.ignored > cut)),
        "fp_types": {
            "background": int(by_kind[0]),
            "localization": int(by_kind[1]),
            "duplicate": int(by_kind[2]),
        },
        "bins": subsets,
        "empty": {
            "images": len(empty_hits),
            "fp": int(empty_hits.sum()),
            "images_with_fp": int((empty_hits > 0).sum()),
            "fppi": fraction(int(empty_hits.sum()), len(empty_hits)),
            "any_rate": fraction(int((empty_hits > 0).sum()), len(empty_hits)),
        },
        "neighbor_pairs": {
            "pairs": len(a),
            "both": int(jointly.sum()),
            "only_one": int((hit[a] ^ hit[b]).sum()),
            "neither": int((~hit[a] & ~hit[b]).sum()),
            "both_recall": fraction(int(jointly.sum()), len(a)),
        },
        "misses": _counts(miss, t.masks["all"]),
        "near_misses": _counts(miss, t.masks["near"]),
        "near_nms_compatible_rate": (
            fraction(int(miss["nms_compatible"].sum()), int(t.masks["near"].sum()))
            if m.pre is not None
            else None
        ),
        "pre_nms_available": m.pre is not None,
    }
    return item, hit, miss


def _delta(a, b, factor=1):
    return (a - b) * factor if a is not None and b is not None else None


def _pair(t, group, base, alternative):
    ref, h0, fail0 = base
    alt, h1, fail1 = alternative
    won = h1 & ~h0
    lost = ~h1 & h0
    face_cluster = group[t.face_image]
    rows = {}
    for k, mask in t.masks.items():
        n = int(mask.sum())
        x = int((won & mask).sum())
        y = int((lost & mask).sum())
        miss = int((~h0 & mask).sum())
        rows[k] = {
            "faces": n,
            "n_scenes": len(np.unique(face_cluster[mask])),
            "changed_scenes": len(np.unique(face_cluster[mask & (won | lost)])),
            "baseline_missed": miss,
            "rescued": x,
            "lost": y,
            "net_tp": x - y,
            "rescued_pp": fraction(100 * x, n),
            "lost_pp": fraction(100 * y, n),
            "delta_pp": fraction(100 * (x - y), n),
            "recovered_fraction": fraction(x, miss),
        }
    rows["auxiliary"] = {
        "delta_empty_fppi": _delta(alt["empty"]["fppi"], ref["empty"]["fppi"]),
        "delta_empty_any_pp": _delta(
            alt["empty"]["any_rate"], ref["empty"]["any_rate"], 100
        ),
        "delta_both_neighbors_pp": _delta(
            alt["neighbor_pairs"]["both_recall"],
            ref["neighbor_pairs"]["both_recall"],
            100,
        ),
        "delta_near_nms_compatible_pp": _delta(
            alt["near_nms_compatible_rate"],
            ref["near_nms_compatible_rate"],
            100,
        ),
        "rescued_from": _counts(fail0, won),
        "lost_to": _counts(fail1, lost),
        "near_rescued_from": _counts(fail0, won & t.masks["near"]),
        "near_lost_to": _counts(fail1, lost & t.masks["near"]),
    }
    return rows


def _budgets(fppi):
    raw = [fppi] if np.isscalar(fppi) else list(fppi)
    values = tuple(float(v) for v in raw)
    if (
        not values
        or not np.isfinite(values).all()
        or min(values) < 0
        or len({f"{v:g}" for v in values}) != len(values)
    ):
        raise ValueError("Expected distinct finite nonnegative FPPI budgets")
    return values


def evaluate(
    predictions,
    gt,
    *,
    baseline="base",
    image_wh=None,
    pre_nms=None,
    scene_ids=None,
    draws=2000,
    seed=24122317,
    fppi=(0.01, 0.1, 1.0),
    iou=0.5,
    nms_iou=0.4,
    pixel_inclusive=True,
    contrasts=None,
    wider_protocol=False,
):
    """Evaluate all methods jointly and return pure JSON data.

    predictions and optionally pre_nms map method names to {image: Nx5 xywhscore}.
    Pre-NMS data may cover a subset of methods. gt maps every image to a pair
    (Nx4 xywh, N valid flags). Scene IDs follow sorted(gt) or are a mapping.
    image_wh enables an extra geometric fit-to-640 projection for all methods.
    contrasts optionally maps a new comparison name to (reference, alternative).
    All default alternative-vs-baseline comparisons are retained.
    """
    if baseline not in predictions or any(
        not isinstance(k, str) or not k for k in predictions
    ):
        raise ValueError("Expected a named baseline and nonempty method names")
    if isinstance(draws, bool) or not isinstance(draws, (int, np.integer)) or draws < 0:
        raise ValueError("draws must be a nonnegative integer")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    draws, seed = int(draws), int(seed)
    budgets = _budgets(fppi)
    t = Truth.create(gt, image_wh, pixel_inclusive, wider_protocol)
    groups = boot.codes(t.keys, scene_ids)
    raw = {} if pre_nms is None else pre_nms
    if not set(raw) <= set(predictions):
        raise ValueError("Unknown raw candidate method")
    comparisons = {m: (baseline, m) for m in predictions if m != baseline}
    for name, pair in (contrasts or {}).items():
        if (
            not isinstance(name, str)
            or not name
            or name in comparisons
            or not isinstance(pair, (tuple, list))
            or len(pair) != 2
            or pair[0] == pair[1]
            or not set(pair) <= set(predictions)
        ):
            raise ValueError("Invalid comparison name or pair")
        comparisons[name] = tuple(pair)
    matches = {
        m: Matches.create(t, pred, raw.get(m), iou, nms_iou)
        for m, pred in predictions.items()
    }
    point = {}
    methods = {m: {} for m in matches}
    for m, state in matches.items():
        cuts = thresholds(state, np.ones((1, len(t.keys)), dtype=np.int64), budgets)[0]
        for b, cut in zip(budgets, cuts, strict=True):
            view = _point(t, state, cut)
            if view[0]["fppi"] > b + 1.0e-10:
                raise AssertionError("Operating point exceeds declared budget")
            point[m, b] = view
            methods[m][f"{b:g}"] = view[0]
    paired = {
        name: {
            f"{b:g}": _pair(t, groups, point[ref, b], point[alt, b]) for b in budgets
        }
        for name, (ref, alt) in comparisons.items()
    }
    paths = (
        boot.curves(t, matches, comparisons, groups, budgets, draws, seed)
        if comparisons
        else {}
    )
    adjustment = boot.attach(paired, paths, list(t.masks), draws)
    out = {
        "images": len(t.keys),
        "scenes": int(groups.max() + 1),
        "faces": len(t.face_image),
        "empty_images": int(t.empty.sum()),
        "ignore_only_images": sum(
            int(len(b) > 0 and not v.any()) for b, v, _, _ in t.entries
        ),
        "ignored_faces": sum(int((~v).sum()) for _, v, _, _ in t.entries),
        "baseline": baseline,
        "comparisons": {k: list(v) for k, v in comparisons.items()},
        "protocol": {
            "iou": float(iou),
            "nms_iou": float(nms_iou),
            "pixel_inclusive": bool(pixel_inclusive),
            "matching": "highest IoU including ignored targets, first hit wins, descending score then "
            + ("input order" if wider_protocol else "xywh"),
            "wider_protocol": bool(wider_protocol),
            "operating_points": "in-sample ranking curve, whole score ties, reselect each method cutoff in every draw",
            "fppi": list(budgets),
            "draws": draws,
            "seed": seed,
            "fit640": image_wh is not None,
            "near": "IoU >= 0.15 or normalized center distance <= 1.25",
            "crowd": "at least five valid faces per image",
            "small": "minimum face side < 32 px",
            "neighborhood_evidence": "compatible with suppression, not proof of causation",
            "uncertainty": adjustment,
        },
        "methods": methods,
        "paired": paired,
    }
    json.dumps(out, allow_nan=False)
    return out
