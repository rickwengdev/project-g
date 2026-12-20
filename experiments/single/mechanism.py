"""Fix the original NMS decisions, evaluate localization, and compare constant shifts."""

import json

import numpy as np

from experiments.frontier.wider_ap import LEVELS, annotations, evaluate, flags

from .audit import paired
from .cache import chunks
from .dataset import LOCAL, OUT
from .head import CELLS, STEP, decode, explicit, layout, load_graph


def locked(key):
    with np.load(LOCAL / f"{key}_center_maps.npz") as f:
        op = f["selected"]
    _, scales = layout(load_graph(key))
    data = {}
    for keys, rois, offsets, raw, _ in chunks(key, "val"):
        for i, name in enumerate(keys):
            image = raw[offsets[i] : offsets[i + 1]]
            before, ids = decode(image, CELLS, rois[i], True)
            cell = ids // 2
            columns = 2 + (ids % 2) * 4
            idx = np.arange(len(ids))
            old = image[cell]
            adjusted = explicit(old, cell, scales, op)
            shift = (old - adjusted)[idx[:, None], columns[:, None] + np.arange(2)]
            before[:, :2] += shift * STEP[cell, None] / rois[i, 0]
            data[name] = before
    return data


def by_size(db):
    # Count one-to-one matches, respecting ignored faces, at the UI's score cutoff.
    summary = np.zeros((3, 2), np.int64)
    for name, (truth, mask) in annotations().items():
        if not len(truth):
            continue
        group = np.searchsorted([25, 50], truth[:, 3], side="right")
        boxes = db[name]
        boxes = boxes[boxes[:, 4] >= 0.5]
        if len(boxes):
            lo = boxes[:, :2].astype("d")
            hi = lo + boxes[:, 2:4] + 1.0
            lt = truth[:, :2]
            rb = lt + truth[:, 2:4] + 1.0
            wh = np.maximum(0, np.minimum(hi[:, None], rb) - np.maximum(lo[:, None], lt))
            inter = wh.prod(2)
            iou = inter / ((hi - lo).prod(1)[:, None] + (rb - lt).prod(1) - inter).clip(1e-12)
            best = iou.argmax(1)
            unique = np.unique(best[iou.max(1) >= 0.5])
            counted = unique[mask[unique, 2]]
            if len(counted) != int(flags(boxes, truth, mask)[1][:, 2].sum()):
                raise ValueError("Match mismatch")
            np.add.at(summary[:, 1], group[counted], 1)
        np.add.at(summary[:, 0], group[mask[:, 2]], 1)
    return summary.tolist()


def run(key):
    folder = LOCAL / f"{key}_center_replay"
    data = {}
    for name in ("original", "selected", "bias", "unrestricted"):
        with np.load(folder / f"{name}.npz") as f:
            data[name] = dict(f)
    data["original_nms"] = locked(key)
    result = {
        "hard_match_counts_at_score_0.5_by_height_lt25_25to49_ge50": {
            k: by_size(t) for k, t in data.items()
        },
        "overlap_sensitivity": {},
        "paired_pp": {},
    }
    for cutoff in (0.5, 0.6, 0.75):
        result["overlap_sensitivity"][str(cutoff)] = {
            k: evaluate(t, min_iou=cutoff) for k, t in data.items()
        }
    for baseline, arm in [
        ("original", "original_nms"),
        ("original_nms", "selected"),
        ("bias", "unrestricted"),
        ("bias", "selected"),
    ]:
        result["paired_pp"][arm + "_minus_" + baseline] = paired(data[baseline], data[arm])
    (OUT / f"{key}_mechanism.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        key,
        {
            k: [round(100 * (scores["selected"][m] - scores["original"][m]), 3) for m in LEVELS]
            for k, scores in result["overlap_sensitivity"].items()
        },
        flush=True,
    )


if __name__ == "__main__":
    import sys

    for key in sys.argv[1:]:
        run(key)
