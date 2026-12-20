"""Local reproduction of WIDER FACE validation protocol. No external test server."""

import json
from functools import lru_cache

import numpy as np
from scipy.io import loadmat

from engine import DATA

from .assets import LOCAL, OUT, path

LEVELS = ("easy", "medium", "hard")
GRID = 1 - np.arange(1, 1001) / 1000


@lru_cache
def annotations():
    src = loadmat(path("wider_face_val.mat"))
    groups = [loadmat(path("wider_" + key + "_val.mat"))["gt_list"] for key in LEVELS]
    result = {}
    for event, folder in enumerate(src["event_list"][:, 0]):
        for j, file in enumerate(src["file_list"][event, 0][:, 0]):
            key = f"{folder[0]}/{file[0]}.jpg"
            boxes = src["face_bbx_list"][event, 0][j, 0].astype(np.float64).reshape(-1, 4)
            mask = np.zeros((len(boxes), 3), bool)
            for i, part in enumerate(groups):
                indices = part[event, 0][j, 0].ravel().astype(int) - 1
                if len(indices) and (indices.min() < 0 or indices.max() >= len(boxes)):
                    raise ValueError(key)
                mask[indices, i] = True
            result[key] = (boxes, mask)
    totals = sum(mask.sum(0) for _, mask in result.values())
    if len(result) != 3226 or list(totals) != [7211, 13319, 31958]:
        raise ValueError("Unexpected annotations")
    return result


def flags(boxes, gt, mask, *, min_iou=0.5):
    # WIDER uses an inclusive-pixel convention, a single maximum match, and
    # ignores detections assigned to faces excluded from a given difficulty.
    lo = boxes[:, :2].astype("d")
    hi = lo + boxes[:, 2:4] + 1.0
    tl = gt[:, :2].astype("d")
    br = tl + gt[:, 2:4] + 1.0
    inter = np.maximum(0, np.minimum(hi[:, None], br) - np.maximum(lo[:, None], tl)).prod(2)
    iou = inter / np.maximum((hi - lo).prod(1)[:, None] + (br - tl).prod(1) - inter, 1e-12)
    closest = iou.argmax(1)
    ok = iou[np.arange(len(lo)), closest] >= min_iou
    counted = ~ok[:, None] | mask[closest]
    tp = np.zeros_like(counted)
    hits = np.flatnonzero(ok)
    if len(hits):
        first = hits[np.unique(closest[hits], return_index=True)[1]]
        tp[first] = mask[closest[first]]
    return counted, tp


def precision_integral(precision, recall):
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.diff(np.r_[0.0, recall]) @ envelope)


def evaluate(preds, *, min_iou=0.5):
    gt = annotations()
    if set(preds) != set(gt):
        raise ValueError("All validation images are mandatory")
    counts = sum(mask.sum(0) for _, mask in gt.values())
    scores = np.concatenate([r[:, -1] for r in preds.values()]).astype("d")
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Invalid predictions")
    hi, lo = scores.max(), scores.min()
    proposals = np.zeros((1000, 3), np.int64)
    hits = np.zeros_like(proposals)
    for key, (boxes, mask) in gt.items():
        r = preds[key]
        if not len(boxes) or not len(r):
            continue
        if r.shape[1] != 5 or not np.isfinite(r).all() or (np.diff(r[:, 4]) > 0).any():
            raise ValueError(key)
        counted, tp = flags(r, boxes, mask, min_iou=min_iou)
        # Count once in the first eligible bucket, then prefix-sum to recover all thresholds.
        confidence = (r[:, 4].astype("d") - lo) / (hi - lo) if hi > lo else np.ones(len(r))
        indices = np.searchsorted(-GRID, -confidence, side="left")
        np.add.at(proposals, indices, counted)
        np.add.at(hits, indices, tp)
    pr = np.cumsum(proposals, 0)
    found = np.cumsum(hits, 0)
    p = found / np.maximum(pr, 1)
    recall = found / counts
    return {name: precision_integral(p[:, i], recall[:, i]) for i, name in enumerate(LEVELS)}


def cached(key):
    if key in ("yolo", "yunet", "scrfd05_640"):
        wanted = "scrfd" if key == "scrfd05_640" else key
        result = {}
        with (DATA / "predictions.jsonl").open() as f:
            for line in f:
                name, r = json.loads(line)
                boxes = np.array(r[wanted][1], dtype=np.float32).reshape(-1, 15)
                result[name] = boxes[np.argsort(-boxes[:, -1], kind="stable")[:750]][:, [0, 1, 2, 3, -1]]
        return result
    if key == "edge":
        result = {}
        for file in ("wide_dev", "wide_test"):
            with np.load(DATA / (file + ".npz")) as f:
                for name in f.files:
                    r = f[name]
                    result[name] = r[np.argsort(-r[:, -1], kind="stable")[:750]][:, [0, 1, 2, 3, -1]]
        return result
    with np.load(LOCAL / (key + ".npz")) as f:
        return dict(f)


if __name__ == "__main__":
    import sys

    for key in sys.argv[1:]:
        res = evaluate(cached(key))
        print(key, res, flush=True)
        (OUT / (key + ".json")).write_text(json.dumps(res, indent=2) + "\n")
