"""Deterministic, high-to-low matching and diagnostics in original image coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix


def ratios(n, d):
    n, d = np.broadcast_arrays(np.asarray(n, dtype=float), np.asarray(d, dtype=float))
    return np.divide(n, d, where=d > 0, out=np.full(n.shape, np.nan))


def fraction(n, d):
    return float(n / d) if d else None


def ious(a, b, pixel=True):
    """Pairwise IoU for xywh. The project default includes the final pixel."""
    w = a[:, 2:4] + int(pixel)
    h = b[:, 2:4] + int(pixel)
    top = np.maximum(a[:, None, :2], b[None, :, :2])
    bot = np.minimum((a[:, :2] + w)[:, None], (b[:, :2] + h)[None])
    cross = np.maximum(bot - top, 0.0).prod(2)
    return cross / (w.prod(1)[:, None] + h.prod(1)[None, :] - cross).clip(min=1e-12)


def neighbors(b, pixel=True):
    """Unordered pairs. Distance uses each axis of the smaller face side."""
    center = b[:, :2] + b[:, 2:4] / 2.0
    scale = np.minimum(b[:, None, 2:4], b[None, :, 2:4]).clip(min=1e-12)
    dist = np.linalg.norm((center[:, None] - center[None]) / scale, axis=2)
    ov = ious(b, b, pixel)
    near = (ov >= 0.15) | (dist <= 1.25)
    valid_geometry = (b[:, 2:] > 0).all(1)
    near &= valid_geometry[:, None] & valid_geometry[None, :]
    np.fill_diagonal(near, False)
    np.fill_diagonal(ov, 0.0)
    return near, ov >= 0.30


def _targets(value, wider_protocol=False):
    boxes, flags = value
    b = np.asarray(boxes, dtype="d")
    v = np.asarray(flags)
    if b.shape == (0,):
        b = b.reshape(0, 4)
    if (
        b.ndim != 2
        or b.shape[1] != 4
        or v.shape != (len(b),)
        or not np.isin(v, [True, False]).all()
    ):
        raise ValueError("Expected Nx4 boxes and a one-dimensional validity mask")
    if not np.isfinite(b).all() or (
        not wider_protocol
        and (np.any(b[:, 2:] < 0) or np.any(b[v.astype(bool), 2:] <= 0))
    ):
        raise ValueError("Invalid target dimensions")
    return b, v.astype(bool)


def detections(x, stable_ties=False):
    a = np.asarray(x, dtype="d")
    if a.shape == (0,):
        a = a.reshape(0, 5)
    if (
        a.ndim != 2
        or a.shape[1] != 5
        or not np.isfinite(a).all()
        or (a[:, 2:4] <= 0).any()
    ):
        raise ValueError("Expected finite positive-sized xywhscore predictions")
    # Geometry supplies an order for tied proposals independent of target labels.
    order = (
        np.argsort(-a[:, 4], kind="stable")
        if stable_ties
        else np.lexsort((a[:, 3], a[:, 2], a[:, 1], a[:, 0], -a[:, 4]))
    )
    return a[order]


@dataclass
class Truth:
    keys: list
    entries: list
    face_image: np.ndarray
    empty: np.ndarray
    near_pairs: np.ndarray
    masks: dict
    matrix: csr_matrix
    pixel: bool
    wider_protocol: bool

    @classmethod
    def create(cls, gt, image_wh=None, pixel=True, wider_protocol=False):
        if not gt or (image_wh is not None and set(gt) != set(image_wh)):
            raise ValueError("Missing images or dimensions")
        keys = sorted(gt)
        rows = []
        wh = []
        near = []
        overlap = []
        pairs = []
        face_image = []
        empty = []
        scaled = []
        offset = 0
        for i, k in enumerate(keys):
            b, v = _targets(gt[k], wider_protocol)
            valid = b[v]
            n = len(valid)
            a, o = neighbors(valid, pixel)
            empty.append(not len(b))  # Ignore-only frames are never empty controls.
            rows.append((b, v, a, slice(offset, offset + n)))
            near.extend(a.any(1))
            overlap.extend(o.any(1))
            pairs.extend((np.argwhere(np.triu(a, 1)) + offset).tolist())
            face_image.extend([i] * n)
            wh.extend(valid[:, 2:])
            if image_wh is not None:
                actual = np.asarray(image_wh[k], "d")
                if (
                    actual.shape != (2,)
                    or not np.isfinite(actual).all()
                    or np.any(actual <= 0)
                ):
                    raise ValueError("Each image must have a valid width and height")
                scaled.extend(valid[:, 2:] * (640.0 / actual.max()))
            offset += n
        face_image = np.asarray(face_image, np.int64)
        faces = np.asarray(wh, "d").reshape(-1, 2)
        density = np.bincount(face_image, minlength=len(keys))[face_image]
        geometry = (faces > 0).all(1)
        bins = {"all": np.ones(offset, bool), "invalid_dimensions": ~geometry}

        def add_bins(dims, prefix):
            for axis, x in {
                "width": dims[:, 0],
                "height": dims[:, 1],
                "short": dims.min(1),
            }.items():
                name = prefix + axis + "_"
                bins[name + "lt16"] = geometry & (x < 16)
                bins[name + "16_32"] = geometry & (x >= 16) & (x < 32)
                bins[name + "32_64"] = geometry & (x >= 32) & (x < 64)
                bins[name + "ge64"] = geometry & (x >= 64)
            bins[prefix + "short_lt32"] = geometry & (dims.min(1) < 32)

        add_bins(faces, "")
        if image_wh is not None:
            add_bins(np.asarray(scaled, "d").reshape(-1, 2), "fit640_")
        bins["single"] = density == 1
        bins["count_2_4"] = (density >= 2) & (density < 5)
        bins["count_5_19"] = (density >= 5) & (density < 20)
        bins["count_ge20"] = density >= 20
        bins["crowd_ge5"] = density >= 5
        bins["near"] = np.asarray(near, bool)
        bins["isolated"] = ~bins["near"] & geometry
        bins["overlap_ge30"] = np.asarray(overlap, bool)
        bins["small_crowd"] = bins["short_lt32"] & bins["crowd_ge5"]
        bins["small_near"] = bins["short_lt32"] & bins["near"]
        if image_wh is not None:
            bins["fit640_small_crowd"] = bins["fit640_short_lt32"] & bins["crowd_ge5"]
        a = csr_matrix(np.stack(list(bins.values())).astype("d"))
        return cls(
            keys,
            rows,
            face_image,
            np.asarray(empty, bool),
            np.asarray(pairs, np.int64).reshape(-1, 2),
            bins,
            a,
            bool(pixel),
            bool(wider_protocol),
        )

    def scores(self, values):
        return np.asarray(self.matrix @ values.T).T


@dataclass
class Matches:
    score: np.ndarray
    best: np.ndarray
    pre: np.ndarray | None
    suppressed: np.ndarray | None
    fp_score: np.ndarray
    fp_image: np.ndarray
    fp_type: np.ndarray
    ignored: np.ndarray

    @classmethod
    def create(cls, truth, pred, pre_nms=None, iou=0.5, nms_iou=0.4):
        if set(pred) != set(truth.keys) or (
            pre_nms is not None and set(pre_nms) != set(truth.keys)
        ):
            raise ValueError(
                "Predictions and optional raw candidates must cover every image ID exactly"
            )
        if not 0 < iou <= 1 or not 0 < nms_iou <= 1:
            raise ValueError("IoU thresholds must be in (0,1]")
        n = len(truth.face_image)
        hits = np.full(n, -np.inf)
        best = hits.copy()
        before = hits.copy() if pre_nms is not None else None
        compatible = hits.copy() if pre_nms is not None else None
        counts = []
        fp_image = []
        fp_kind = []
        ignored = []
        for i, k in enumerate(truth.keys):
            b, v, near, sl = truth.entries[i]
            p = detections(pred[k], truth.wider_protocol)
            n_valid = int(v.sum())
            raw = detections(pre_nms[k]) if pre_nms is not None else None
            if not len(b):
                counts.extend(p[:, 4])
                fp_image.extend([i] * len(p))
                fp_kind.extend([0] * len(p))
                continue
            local = np.cumsum(v) - 1
            assigned = np.full(n_valid, -1, dtype=np.int64)
            chunk = max(1, 500000 // len(b))
            for start in range(0, len(p), chunk):
                group = p[start : start + chunk]
                ov = ious(group, b, truth.pixel)
                any_box = ov[:, v] >= iou
                a, j = np.nonzero(any_box)
                np.maximum.at(best[sl], j, group[a, 4])
                for j, t in enumerate(ov.argmax(1)):
                    conf = group[j, 4]
                    value = ov[j, t]
                    if value >= iou:
                        if not v[t]:
                            ignored.append(conf)
                            continue
                        target = local[t]
                        if assigned[target] < 0:
                            assigned[target] = start + j
                            hits[sl.start + target] = conf
                            continue
                        kind = 2
                    else:
                        kind = int(value >= 0.10)
                    counts.append(conf)
                    fp_image.append(i)
                    fp_kind.append(kind)
            if raw is not None and n_valid and len(raw):
                # Check an unchanged, higher-scored surviving neighbor against a
                # dropped raw candidate. Fusion or score changes break this check.
                loc, comp = pre_support(
                    raw, p, b, v, near, assigned, iou, nms_iou, truth.pixel
                )
                before[sl] = loc
                compatible[sl] = comp
        counts = np.asarray(counts, "d")
        idx = np.argsort(-counts, kind="stable")
        return cls(
            hits,
            best,
            before,
            compatible,
            counts[idx],
            np.asarray(fp_image, np.int64)[idx],
            np.asarray(fp_kind, np.int8)[idx],
            np.asarray(ignored, "d"),
        )


def pre_support(raw, p, b, v, near, assigned, iou, nms_iou, pixel):
    n = int(v.sum())
    pre = np.full(n, -np.inf)
    evidence = pre.copy()
    chunk = max(1, 500000 // len(b))
    local = np.cumsum(v) - 1
    winners = np.flatnonzero((assigned >= 0) & near.any(1))
    surviving = set(map(tuple, raw)) if len(winners) else set()
    unchanged = np.array(
        [j for j in winners if tuple(p[assigned[j]]) in surviving], np.int64
    )
    for start in range(0, len(raw), chunk):
        group = raw[start : start + chunk]
        ov = ious(group, b, pixel)
        a, j = np.nonzero(ov[:, v] >= iou)
        np.maximum.at(pre, j, group[a, 4])
        if not len(unchanged):
            continue
        nearest = ov.argmax(1)
        a = np.flatnonzero(v[nearest] & (ov.max(1) >= iou))
        if not len(a):
            continue
        target = local[nearest[a]]
        eligible = near[target[:, None], unchanged[None, :]]
        if eligible.any():
            survivor = p[assigned[unchanged]]
            compatible = eligible & (survivor[None, :, 4] > group[a, None, 4])
            compatible &= ious(group[a], survivor, pixel) > nms_iou
            present = compatible.any(1)
            np.maximum.at(evidence, target[present], group[a[present], 4])
    return pre, evidence


def thresholds(match, weights, budgets):
    """Largest complete score prefix respecting FP/image, for each bootstrap row.

    The returned number is the score of the first excluded false positive.
    Scores equal to this boundary are excluded together, including any TPs.
    """
    limits = np.floor(
        weights.sum(1)[:, None] * np.asarray(budgets)[None] + 1.0e-10
    ).astype(np.int64)
    cut = np.full(limits.shape, -np.inf)
    if not len(match.fp_image):
        return cut
    used = np.zeros(len(weights), np.int64)
    # Sorted FP stream. Stop when the largest required budget is exceeded.
    block = max(256, 1500000 // max(len(weights), 1))
    for j in range(0, len(match.fp_image), block):
        indexes = match.fp_image[j : j + block]
        cs = np.cumsum(weights[:, indexes], axis=1, dtype=np.int64)
        cs += used[:, None]
        for r in range(len(weights)):
            to_take = (limits[r] >= used[r]) & (limits[r] < cs[r, -1])
            if np.any(to_take):
                pos = np.searchsorted(cs[r], limits[r, to_take], side="right")
                cut[r, to_take] = match.fp_score[j + pos]
        used = cs[:, -1].copy()
        if (used > limits.max(1)).all():
            break
    return cut
