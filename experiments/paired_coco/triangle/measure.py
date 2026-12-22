"""Score three rotations on target-independent candidate sets."""

from __future__ import annotations

import hashlib

import numpy as np
from scipy.optimize import linear_sum_assignment

from .stats import SOURCES, THRESHOLDS, other


def order(image_id):
    return hashlib.sha256(
        ("pg-annotation-train-v1|" + str(int(image_id))).encode()
    ).digest()


def overlap(x, y):
    u = np.minimum((x[..., :2] + x[..., 2:4])[..., None, :], y[:, :2] + y[:, 2:4])
    v = np.maximum(x[..., :2][..., None, :], y[:, :2])
    intersect = np.maximum(u - v, 0).prod(axis=-1)
    union = x[..., 2:4].prod(axis=-1)[..., None] + y[:, 2:4].prod(axis=-1) - intersect
    return intersect / union * (x[..., 4, None] == y[:, 4])


def candidates(x, y):
    # The held-out source is intentionally not an argument.
    if not len(x) or not len(y):
        return np.empty((4, 0, 5))
    adjacency = overlap(x, y) >= 0.5
    i, j = np.nonzero(
        adjacency & (adjacency.sum(0) == 1) & (adjacency.sum(1)[:, None] == 1)
    )
    left, right = x[i], y[j]
    center = (left + right) * 0.5
    geom = center.copy()
    geom[:, 2:4] = np.sqrt(left[:, 2:4] * right[:, 2:4])
    geom[:, :2] += (center[:, 2:4] - geom[:, 2:4]) * 0.5
    return np.stack([left, right, center, geom])


def assignment(values):
    i, j = linear_sum_assignment(values, maximize=True)
    return values[i, j].sum()


def independent(rows, t, threshold):
    """Slow, separate xyxy and augmenting-path count for validation."""
    edges = []
    for x, y, w, h, c in rows:
        accepted = []
        for j, (u, v, a, b, label) in enumerate(t):
            if label != c:
                continue
            area = max(0, min(u + a, x + w) - max(x, u)) * max(
                0, min(v + b, y + h) - max(y, v)
            )
            if area / (w * h + a * b - area) >= threshold:
                accepted.append(j)
        edges.append(accepted)
    chosen = {}

    def visit(i, seen):
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in chosen or visit(chosen[j], seen):
                chosen[j] = i
                return True
        return False

    return sum(visit(i, set()) for i in range(len(rows)))


def measure(x, y, t, verify=False):
    arms = candidates(x, y)
    n = arms.shape[1]
    hits = np.zeros((4, 3), dtype=int)
    mass = np.zeros(4)
    if n and len(t):
        iou = overlap(arms, t)
        for h, v in enumerate(iou):
            mass[h] = assignment(v)
            for j, level in enumerate(THRESHOLDS):
                hits[h, j] = assignment(v >= level)
    if verify:
        for h, v in enumerate(arms):
            if independent(v, t, 0.75) != hits[h, 1]:
                raise ValueError("Assignment disagreement")
    if hits.max() > min(n, len(t)) or (np.diff(hits, axis=1) > 0).any():
        raise ValueError("Metric range")
    return n, len(t), hits, mass


def run(arrays, ids):
    totals = {
        k: {
            "candidates": 0,
            "reference": 0,
            "hits": np.zeros((4, 3), dtype=np.int64),
            "iou_sum": np.zeros(4),
        }
        for k in SOURCES
    }
    vectors = np.zeros((len(ids), 9), dtype=np.int32)
    checked = min(600, len(ids))
    for h, i in enumerate(ids):
        boxes = {k: arrays[k].at(i) for k in SOURCES}
        for j, t in enumerate(SOURCES):
            a, b = other(t)
            n, m, hits, mass = measure(boxes[a], boxes[b], boxes[t], h < checked)
            total = totals[t]
            total["candidates"] += n
            total["reference"] += m
            total["hits"] += hits
            total["iou_sum"] += mass
            vectors[h, 3 * j : 3 * (j + 1)] = [
                n + m,
                hits[2, 1] - hits[0, 1],
                hits[2, 1] - hits[1, 1],
            ]
        if (h + 1) % 10000 == 0:
            print("processed", h + 1, "of", len(ids), flush=True)
    for q in totals.values():
        q["hits"] = q["hits"].tolist()
        q["iou_sum"] = q["iou_sum"].tolist()
    groups, multiplicity = np.unique(vectors, axis=0, return_counts=True)
    return {
        "images": len(ids),
        "checked": checked,
        "totals": totals,
        "groups": np.c_[groups, multiplicity].tolist(),
    }
