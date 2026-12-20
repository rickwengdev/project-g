"""Annotation-only sensitivity flags. No imputed positives; no model-dependent exclusions."""

from __future__ import annotations

from collections import Counter

import numpy as np

FACE_CLASSES = {
    "face_with_mask",
    "face_no_mask",
    "face_other_covering",
    "face_with_mask_incorrect",
}
MASKS = {"mask_surgical", "mask_colorful"}
RULES = {
    "suspicious_min_side_lt": 16,
    "suspicious_pair_iou_ge": 0.5,
    "accessory_over_smaller_ge": 0.5,
    "broaden_nonface_accessory_left_top_right_bottom": [0.25, 0.75, 0.25, 0.60],
    "border": "touches image boundary",
    "action": "sensitivity removes whole images only; original valid flags never edited",
}


def mmd(row, annotation):
    b = np.asarray(row["boxes"], "d").reshape(-1, 4)
    wh = row["wh"]
    n = len(b)
    lo = b[:, :2]
    hi = lo + b[:, 2:]
    area = b[:, 2:].prod(1)
    clipped = np.any((lo <= 0) | (hi >= wh), axis=1)
    tiny = b[:, 2:].min(1) < RULES["suspicious_min_side_lt"]
    i = (
        (np.minimum(hi[:, None], hi[None]) - np.maximum(lo[:, None], lo[None]))
        .clip(0)
        .prod(2)
    )
    iou = i / (area[:, None] + area[None] - i)
    np.fill_diagonal(iou, 0)
    crowded = iou.max(1) >= RULES["suspicious_pair_iou_ge"]
    classes = np.asarray(row["classes"])
    if n != len(classes) or not set(classes) <= FACE_CLASSES:
        raise ValueError("Unexpected MMD classes")
    targets = [x for x in annotation["Annotations"] if x["classname"] in FACE_CLASSES]
    raw = np.array([x["BoundingBox"] for x in targets], dtype="d").reshape(-1, 4)
    if [x["classname"] for x in targets] != row["classes"] or not np.array_equal(
        raw, np.column_stack([lo, hi])
    ):
        raise ValueError("MMD source mismatch")
    left, top, right, bottom = RULES["broaden_nonface_accessory_left_top_right_bottom"]
    pad_lo = lo - [left, top] * b[:, 2:]
    pad_hi = hi + [right, bottom] * b[:, 2:]
    unsupported = []
    ambiguous = []
    masks = np.zeros(n, np.int32)
    for x in annotation["Annotations"]:
        name = x["classname"]
        if name in FACE_CLASSES:
            continue
        p, q = np.array(x["BoundingBox"], "d").reshape(2, 2)
        low, high = (lo, hi) if name in MASKS else (pad_lo, pad_hi)
        inter = (np.minimum(q, high) - np.maximum(p, low)).clip(0).prod(1)
        good = inter >= RULES["accessory_over_smaller_ge"] * np.minimum(
            area, (q - p).prod()
        )
        if np.any(q <= p) or not good.any():
            unsupported.append(name)
        elif good.sum() > 1:
            ambiguous.append(name)
        elif name in MASKS:
            masks += good
    unusual = (
        np.isin(classes, ["face_with_mask", "face_with_mask_incorrect"]) & (masks != 1)
    ) | ((classes == "face_no_mask") & (masks > 0))
    stable = ~(clipped | tiny | crowded | unusual)
    flags = {
        "border": int(clipped.sum()),
        "tiny": int(tiny.sum()),
        "high_overlap": int(crowded.sum()),
        "mask_assignment": int(unusual.sum()),
        "unlinked_accessory": len(unsupported),
        "multi_assignment": len(ambiguous),
    }
    return {
        "annotation_flags": flags,
        "face_consistency": stable.tolist(),
        "strict": not any(flags.values()),
        "unlinked_classes": dict(Counter(unsupported)),
        "ambiguous_classes": dict(Counter(ambiguous)),
    }


def summary(table):
    a = Counter()
    counts = Counter()
    for v in table.values():
        q = v["quality"]
        for k, n in q["annotation_flags"].items():
            a[k] += int(n > 0)
            counts[k] += n
    return {
        "strict_frames": sum(row["quality"]["strict"] for row in table.values()),
        "strict_faces": sum(
            sum(r["valid"]) for r in table.values() if r["quality"]["strict"]
        ),
        "flagged_frames": dict(a),
        "flag_instances": dict(counts),
        "classes": dict(Counter(c for r in table.values() for c in r["classes"])),
    }
