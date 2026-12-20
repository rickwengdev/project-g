"""Compact WIDER image records with exact TP/FP masks and paired resampling."""

from __future__ import annotations

import hashlib
import io
from zipfile import ZipFile

import numpy as np
from scipy import sparse

if __package__:
    from .pg_models import LEVELS
else:
    from pg_models import LEVELS

IOU = (0.5, 0.75)
GRID = 1 - np.arange(1, 1001) / 1000
BITS = np.array([1, 2, 4], dtype="u1")
WIDTH = 6


def key_hash(keys):
    return hashlib.sha256("\n".join(keys).encode()).hexdigest()


def marks(p, target):
    """Two uint8 columns, IoU .50 and .75. Low three bits count, high three hit."""
    gt, mask = target
    labels = np.zeros((len(p), 2), "u1")
    if not len(p) or not len(gt):
        return labels
    lo = p[:, :2].astype("d")
    hi = lo + p[:, 2:4] + 1
    gl = gt[:, :2].astype("d")
    gh = gl + gt[:, 2:4] + 1
    inter = np.maximum(
        0, np.minimum(hi[:, None], gh) - np.maximum(lo[:, None], gl)
    ).prod(2)
    iou = inter / np.maximum(
        (hi - lo).prod(1)[:, None] + (gh - gl).prod(1) - inter, 1e-12
    )
    best = iou.argmax(1)
    match = iou[np.arange(len(p)), best]
    gt_bits = mask.astype("u1") @ BITS
    for c, cut in enumerate(IOU):
        ok = np.flatnonzero(match >= cut)
        labels[:, c] = 7
        if len(ok):
            labels[ok, c] = gt_bits[best[ok]]
            first = ok[np.unique(best[ok], return_index=True)[1]]
            labels[first, c] |= gt_bits[best[first]] << 3
    return labels


def evidence(rows, targets, before, boxes=False):
    if not len(rows) == len(targets) == len(before):
        raise ValueError("Image order mismatch")
    markers = np.concatenate([marks(p, t) for p, t in zip(rows, targets, strict=True)])
    allrows = np.concatenate(rows)
    data = {
        "n": np.asarray(list(map(len, rows)), dtype="<u2"),
        "pre": np.asarray(before, dtype="<u4"),
        "scores": allrows[:, 4].astype("<f4"),
        "flags": markers,
    }
    if boxes:
        data["boxes"] = allrows[:, :4].astype("<f4")
    trace = hashlib.sha256(data["n"].tobytes())
    trace.update(allrows.astype("<f4", copy=False).tobytes())
    return data, trace.hexdigest()


def pack(data):
    buf = io.BytesIO()
    np.savez_compressed(buf, **data)
    return buf.getvalue()


def unpack(blob, boxes):
    fields = {"n", "pre", "scores", "flags"} | ({"boxes"} if boxes else set())
    with ZipFile(io.BytesIO(blob)) as z:
        if (
            set(z.namelist()) != {k + ".npy" for k in fields}
            or len(z.infolist()) != len(fields)
            or sum(v.file_size for v in z.infolist()) > 60_000_000
        ):
            raise ValueError("Unexpected evidence layout")
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        return {k: z[k] for k in fields}


def validate(data, gt_counts):
    n = data["n"]
    before = data["pre"]
    s = data["scores"]
    flags = data["flags"]
    if (
        n.shape != (len(gt_counts),)
        or n.dtype != np.uint16
        or before.shape != n.shape
        or before.dtype != np.uint32
    ):
        raise ValueError("Invalid image counts")
    if (
        (n > 750).any()
        or (before < n).any()
        or (before > 25200).any()
        or n.sum() != len(s)
        or not len(s)
    ):
        raise ValueError("Invalid proposal counts")
    if (
        s.shape != (len(s),)
        or s.dtype != np.float32
        or not np.isfinite(s).all()
        or (s <= 0.05).any()
        or (s > 1.0).any()
    ):
        raise ValueError("Invalid confidence")
    crossed = np.diff(s) > 0
    boundaries = n.cumsum()[:-1].astype(int)
    crossed[boundaries[(boundaries > 0) & (boundaries < len(s))] - 1] = False
    if crossed.any():
        raise ValueError("Within-image rows are not score sorted")
    if (
        flags.shape != (len(s), 2)
        or flags.dtype != np.uint8
        or (flags > 63).any()
        or ((flags >> 3) & ~flags).any()
    ):
        raise ValueError("Inconsistent labels")
    index = np.repeat(np.arange(len(n)), n)
    for col in range(2):
        for i, bit in enumerate(BITS):
            found = np.bincount(
                index, weights=((flags[:, col] >> 3) & bit) > 0, minlength=len(n)
            )
            if np.any(found > gt_counts[:, i]):
                raise ValueError("Duplicate true positive")
    if "boxes" in data:
        a = data["boxes"]
        if a.shape != (len(s), 4) or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError("Invalid coordinates")


def bins(scores):
    v = scores.astype("d")
    lo, hi = v.min(), v.max()
    norm = (v - lo) / (hi - lo) if hi > lo else np.ones_like(v)
    return np.searchsorted(-GRID, -norm, side="left")


def matrix(bits):
    return (bits[:, None] & np.array([1, 2, 4, 8, 16, 32], "u1")) > 0


def integrate(hist, denominator):
    """Inputs [..., 1000, 6], [..., 3], respectively."""
    curves = hist.cumsum(-2)
    precision = curves[..., 3:] / np.maximum(curves[..., :3], 1)
    envelope = np.maximum.accumulate(precision[..., ::-1, :], axis=-2)[..., ::-1, :]
    if np.any(denominator <= 0):
        raise ValueError("Undefined resampled recall")
    return (hist[..., 3:] * envelope).sum(-2) / denominator


def summarize(data, gt_counts):
    validate(data, gt_counts)
    ix = bins(data["scores"])
    display = data["scores"] >= 0.5
    result = {
        "pre_nms": int(data["pre"].sum()),
        "post_nms": len(ix),
        "gt_totals": gt_counts.sum(0).tolist(),
        "score_range": [float(data["scores"].min()), float(data["scores"].max())],
    }
    for j, label in enumerate(("50", "75")):
        bits = matrix(data["flags"][:, j])
        hist = np.column_stack(
            [np.bincount(ix, weights=b, minlength=len(GRID)) for b in bits.T]
        )
        ap = integrate(hist, gt_counts.sum(0))
        at_half = bits[display].sum(0)
        result["AP" + label] = dict(zip(LEVELS, map(float, ap), strict=True))
        result["display" + label] = {
            k: {"tp": int(at_half[i + 3]), "fp": int(at_half[i] - at_half[i + 3])}
            for i, k in enumerate(LEVELS)
        }
    return result


class Sampler:
    """One set of paired draws across graphs. Fix full-split normalization."""

    def __init__(self, names, counts, unit="event", draws=4000, seed=24122027):
        if unit not in {"image", "event"} or not 1 <= draws <= 50000:
            raise ValueError("Invalid paired resampling settings")
        if unit == "event":
            _, group = np.unique(
                [k.split("/", 1)[0] for k in names], return_inverse=True
            )
        else:
            group = np.arange(len(names))
        self.group = group
        self.size = int(group.max()) + 1
        self.totals = np.zeros((self.size, 3), "d")
        np.add.at(self.totals, group, counts)
        self.seed = seed
        self.draws = draws
        self.unit = unit

    def sample(self, data, iou=50, batch=64):
        if iou not in (50, 75) or batch < 1:
            raise ValueError("Invalid pairing request")
        group = np.repeat(self.group, data["n"])
        row, col = np.nonzero(matrix(data["flags"][:, 0 if iou == 50 else 1]))
        slot = bins(data["scores"])[row] * WIDTH + col
        hist = sparse.csr_matrix(
            (np.ones(len(slot)), (group[row], slot)),
            shape=(self.size, len(GRID) * WIDTH),
        )
        if self.unit == "event":
            hist = hist.toarray()
        else:
            hist = hist.T.tocsr()
        out = []
        rng = np.random.default_rng(self.seed)
        for first in range(0, self.draws, batch):
            b = min(batch, self.draws - first)
            w = rng.multinomial(self.size, np.ones(self.size) / self.size, b)
            if first == 0:
                w = np.vstack((np.ones(self.size, int), w))
            stack = w @ hist if self.unit == "event" else (hist @ w.T).T
            out.append(
                integrate(stack.reshape(len(w), len(GRID), WIDTH), w @ self.totals)
            )
        return np.vstack(out)
