"""Sparse per-candidate tokens and label-free cluster statistics for dynamic correction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import pool

OBS = (
    "x",
    "y",
    "log_width",
    "log_height",
    "abs_x",
    "abs_y",
    "abs_log_width",
    "abs_log_height",
    "x_vs_mean",
    "y_vs_mean",
    "width_vs_mean",
    "height_vs_mean",
    "score",
    "score_logit",
    "quality",
    "seed_iou",
    "seed",
    "pixels",
    "aspect",
    "magnification",
    "mirror",
    "truncation",
    "touch_left",
    "touch_top",
    "touch_right",
    "touch_bottom",
    "y7",
    "scrfd10",
    "scrfd05",
    "scrfd34",
    "y6",
    "other",
)
SCENE = (
    "n",
    "top",
    "sum_other",
    "min",
    "dispersion_x",
    "dispersion_y",
    "dispersion_w",
    "dispersion_h",
    "mean_x",
    "mean_y",
    "mean_w",
    "mean_h",
    "log_area",
    "aspect_ratio",
    "raw_side",
    "nearest_overlap",
    "border",
    "density",
    "views",
    "overlap_ratio",
)


@dataclass
class Tokens:
    base: np.ndarray
    obs: np.ndarray
    glob: np.ndarray
    offset: np.ndarray
    weight: np.ndarray
    ix: np.ndarray

    def arrays(self):
        return self.obs, self.glob, self.offset, self.weight, self.ix


def sum_by(z, ix, n):
    if z.ndim == 1:
        return np.bincount(ix, z, minlength=n).astype("f")
    out = np.zeros((n, z.shape[1]), "f")
    np.add.at(out, ix, z)
    return out


def logit(v):
    x = np.clip(v, 0.0001, 0.9999)
    return np.log(x / (1.0 - x))


def offsets(origin, moving):
    scale = origin[:, 2:4].clip(0.01)
    change = moving[:, 2:4].clip(0.01) / scale
    middle = (
        (moving[:, :2] - origin[:, :2]) + 0.5 * (moving[:, 2:4] - origin[:, 2:4])
    ) / scale
    return np.column_stack([middle, np.log(change)]).astype("f")


def apply(base, corr):
    wh = base[:, 2:4] * np.exp(np.clip(corr[:, 2:4], -0.8, 0.8))
    ul = base[:, :2] + base[:, 2:4] * (0.5 + corr[:, :2]) - 0.5 * wh
    return np.column_stack([ul, wh]).astype("f")


def make(rows, width, height):
    c = pool.collection(rows, width, height)
    if c is None:
        return None
    a, seed, members, ix, sim, q, trust, pixel = c
    n = len(seed)
    top = a[seed]
    z = a[members]
    ref = top[ix]
    kind = z[:, 6].astype(int)
    d = offsets(ref, z)
    count = np.bincount(ix, minlength=n).astype("f")
    if np.any(count == 0):
        raise ValueError("Empty seed")
    score = z[:, 4]
    prob = np.maximum(1.0e-5, q[members]).astype("f")
    w = prob**2 * np.maximum(sim, 0.05) ** 1.5
    mean = sum_by(d * w[:, None], ix, n) / sum_by(w, ix, n)[:, None]
    diff = d - mean[ix]
    var = sum_by(diff**2 * w[:, None], ix, n) / sum_by(w, ix, n)[:, None]
    high = np.zeros(n, "f")
    low = np.ones(n, "f")
    np.maximum.at(high, ix, score)
    np.minimum.at(low, ix, score)
    supp = sum_by(score, ix, n) - high
    scale = z[:, 8].clip(1.0e-4)
    side = np.sqrt(top[:, 2] * top[:, 3])
    gap = np.column_stack([z[:, :2] - z[:, 9:11], z[:, 11:13] - z[:, :2] - z[:, 2:4]])
    gaps = gap / z[:, [2, 3, 2, 3]]
    edge = top[:, :2] + top[:, 2:4] * 0.5
    edge_dist = np.minimum(edge, np.asarray([width, height]) - edge) / top[:, 2:4]
    clearance = np.min(edge_dist, axis=1)
    table = pool.iou(top, top)
    np.fill_diagonal(table, 0)
    close = table.max(1)
    crowd = float((a[:, 4] > 0.4).sum()) / max(1, len(np.unique(a[:, 5])))
    numviews = len(np.unique(a[:, 5]))
    # A view observing an artificial crop edge is different from a full image edge.
    trunc = 1 - trust[members]
    obs = np.column_stack(
        [
            d * 7,
            abs(d) * 7,
            diff * 10,
            2 * score - 1,
            logit(score) / 3,
            prob,
            sim,
            (members == seed[ix]),
            np.log(pixel[members].clip(1) / 30),
            np.log(z[:, 2] / z[:, 3]).clip(-2, 2),
            np.log(scale),
            z[:, 7],
            trunc,
            np.clip(0.5 - gaps, 0, 1),
            kind == 0,
            kind == 1,
            kind == 2,
            kind == 3,
            np.isin(kind, (5, 6)),
            ~np.isin(kind, (0, 1, 2, 3, 5, 6)),
        ]
    ).astype("f")
    glob = np.column_stack(
        [
            np.log(count),
            high,
            np.log1p(supp),
            low,
            np.sqrt(var) * 10,
            mean * 7,
            np.log((side * 640 / max(width, height)).clip(1) / 30),
            np.log(top[:, 2] / top[:, 3]).clip(-2, 2),
            np.log(side.clip(1) / 30),
            close,
            np.clip(clearance, 0, 2),
            np.full(n, np.log1p(crowd) / 3),
            np.full(n, np.log(numviews)),
            count / numviews,
        ]
    ).astype("f")
    if (
        obs.shape[1] != len(OBS)
        or glob.shape[1] != len(SCENE)
        or not np.isfinite(obs).all()
        or not np.isfinite(glob).all()
    ):
        raise ArithmeticError("Candidate features changed")
    # High confidence and good agreement form a prior, changed by the learnt operator.
    return Tokens(top[:, :5].copy(), obs, glob, d, w.astype("f"), ix.astype(np.int64))


def combine(rows):
    index = np.cumsum([0] + [len(q.base) for q in rows])
    return Tokens(
        *(
            np.concatenate([getattr(v, key) for v in rows])
            for key in ("base", "obs", "glob", "offset", "weight")
        ),
        np.concatenate([v.ix + i for i, v in zip(index[:-1], rows, strict=True)]),
    ), index


def targets(t, gt):
    boxes, valid = gt
    n = len(t.base)
    y = np.zeros((n, 6), "f")
    y[:, 4] = 1
    if not len(boxes):
        return y
    iou = pool.iou(t.base, boxes)
    best = iou.argmax(1)
    quality = iou[np.arange(n), best]
    take = (quality >= 0.24) & valid[best]
    y[take, :4] = offsets(t.base[take], boxes[best[take]])
    y[:, 5] = np.where(take, quality, 0.0)
    y[(quality >= 0.24) & ~valid[best], 4] = 0
    # Training only: exactly one full positive per target; remaining near
    # duplicates do not supply a second box-regression target.
    candidates = np.flatnonzero(take)
    score = quality[candidates] + 0.03 * t.base[candidates, 4]
    order = candidates[np.argsort(-score, kind="stable")]
    duplicates = np.ones(len(order), bool)
    duplicates[np.unique(best[order], return_index=True)[1]] = False
    y[order[duplicates], 5] = 0.0
    return y
