"""Shared 640 single-pass detector settings. No labels in the inference pipeline."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from dataset import decode
from experiments.robust.data import sources, truth
from silicon import indexed_nms

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ROOT = PROJECT / "data/l4"
OUT = PROJECT / "reports/l4"
PLAN = json.loads((HERE / "protocol.json").read_text())
ZERO = np.zeros((3, 5), "d")


def save(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, allow_nan=False, indent=2, ensure_ascii=False) + "\n")


def finish(raw):
    """Sparse xywh, score, stride index. Preserve the index in an unused landmark slot."""
    if raw.ndim != 2 or raw.shape[1] != 6 or not np.isfinite(raw).all():
        raise ValueError("Bad proposal tensor")
    if len(raw) > 5000:
        raw = raw[np.argsort(-raw[:, 4], kind="stable")[:5000]]
    if len(raw) == 0:
        return np.empty((0, 6), "f")
    arr = np.zeros((len(raw), 15), "f")
    arr[:, :4] = raw[:, :4]
    arr[:, 4] = raw[:, 5]
    arr[:, -1] = raw[:, 4]
    # edge controls spatial indexing only. All arms use the same original pixel boxes.
    return indexed_nms(arr, 1024)[:750, [0, 1, 2, 3, 14, 4]].copy()


def examples(boxes, gt, valid):
    """Strip image identity and absolute locations, keeping only relative geometry."""
    p = boxes.astype("d")
    p = p[(p[:, 2:4] > 0).all(1)]
    n = len(p)
    q = np.zeros(n)
    target = np.zeros((n, 4))
    if len(gt):
        tl = p[:, :2]
        br = tl + p[:, 2:4] + 1
        low = gt[:, :2]
        high = low + gt[:, 2:] + 1
        overlap = np.maximum(
            0, np.minimum(br[:, None], high) - np.maximum(tl[:, None], low)
        ).prod(2)
        iou = overlap / np.maximum(
            (br - tl).prod(1)[:, None] + (high - low).prod(1) - overlap, 1.0e-9
        )
        j = iou.argmax(1)
        q = iou[np.arange(n), j]
        good = (q < 0.35) | valid[j]
        gt = gt[j]
        target[:, :2] = (
            (gt[:, :2] + 0.5 * gt[:, 2:]) - (p[:, :2] + 0.5 * p[:, 2:4])
        ) / p[:, 2:4]
        target[:, 2:] = gt[:, 2:] / p[:, 2:4]
        target[q < 0.25] = 0
    else:
        good = np.ones(n, bool)
    return np.column_stack([p[:, 5], p[:, 4], q, 1 / p[:, 2:4], target])[good].astype(
        "f"
    )


def development(part="fit", count=8):
    for d in ["wider", "ufdd"]:
        gt = truth(d, part)
        path, files = sources(d, part)
        with ZipFile(path) as z:
            for k in list(files)[:count]:
                yield d, k, decode(z.read(files[k])), gt[k]


def prepare():
    from . import anchors

    records = {}
    for d in ("wider", "ufdd"):
        gt = truth(d, "fit")
        rows = anchors.fit_cache(d)
        if set(rows) != set(gt) or len(rows) != 1024:
            raise ValueError(d)
        tab = [
            examples(finish(anchors.replay("y5p", v, ZERO)), *gt[k])
            for k, v in rows.items()
        ]
        records[d] = np.concatenate(tab)
        print(d, records[d].shape, np.bincount(records[d][:, 0].astype(int)))
    np.savez_compressed(ROOT / "anonymous.npz", **records)


if __name__ == "__main__":
    prepare()
