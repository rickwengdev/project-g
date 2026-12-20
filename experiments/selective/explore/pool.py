"""Shared input format, proposal overlap, score and geometry for all exploration arms."""

import numpy as np

MODEL_IDS = {
    "y7": 0,
    "scrfd10": 1,
    "scrfd05": 2,
    "scrfd34": 3,
    "yv2": 4,
    "m6l": 5,
    "m6m": 6,
    "clean": 7,
    "y7s": 8,
    "slim1": 9,
    "scrfd34plain": 10,
    "yolo5m": 11,
}
COLUMNS = (
    "x",
    "y",
    "width",
    "height",
    "score",
    "view_id",
    "model_id",
    "flip_x",
    "scale",
    "crop_x0",
    "crop_y0",
    "crop_x1",
    "crop_y1",
    "stride",
)
EMPTY = np.empty((0, 14), "f")


def annotate(a, view, model, flip, scale, crop, strides=None):
    if a.ndim != 2 or a.shape[1] < 5:
        raise ValueError("Expected N by 5")
    z = np.zeros((len(a), 14), "f")
    z[:, :5] = a[:, :5]
    z[:, 5:13] = [view, model, int(flip), scale, *crop]
    if strides is not None:
        z[:, 13] = strides
    return z


def iou(p, q):
    """Continuous coordinates for clustering, only evaluation uses inclusive endpoints."""
    x1, y1, w1, h1 = p[:, :4].T
    x2, y2, w2, h2 = q[:, :4].T
    dx = np.minimum((x1 + w1)[:, None], x2 + w2) - np.maximum(x1[:, None], x2)
    dy = np.minimum((y1 + h1)[:, None], y2 + h2) - np.maximum(y1[:, None], y2)
    inter = np.maximum(dx, 0) * np.maximum(dy, 0)
    return inter / np.maximum(1.0e-8, (w1 * h1)[:, None] + w2 * h2 - inter)


def sanitize(a, width, height):
    """Reject invalid predictions and boxes centred outside their own crop."""
    if (
        a.ndim != 2
        or a.shape[1] != 14
        or width <= 0
        or height <= 0
        or not np.isfinite(a).all()
    ):
        raise ValueError("Malformed proposal bank")
    center = a[:, :2] + 0.5 * a[:, 2:4]
    valid = (
        (a[:, 2:4] > 0).all(1)
        & (center >= a[:, 9:11]).all(1)
        & (center < a[:, 11:13]).all(1)
        & (a[:, 4] > 0)
    )
    return a[valid]


def border(rows, width, height):
    c = rows[:, :2] + rows[:, 2:4] * 0.5
    lo = c - rows[:, 9:11]
    hi = rows[:, 11:13] - c
    # Full image borders are not treated as artificial truncation.
    lo[rows[:, 9:11] <= 0.01] = np.inf
    hi[rows[:, 11:13] >= [width - 0.01, height - 0.01]] = np.inf
    return np.min(np.minimum(lo, hi) / np.maximum(rows[:, 2:4], 1.0e-3), axis=1).clip(
        0, 5
    )


def order(p):
    return p[np.argsort(-p[:, 4], kind="stable")[:750], :5].astype("f")


def seeds(rows, scores):
    from silicon import indexed_nms

    if not len(rows):
        return np.empty(0, int)
    tmp = np.zeros((len(rows), 15), "f")
    tmp[:, :4] = rows[:, :4]
    tmp[:, 4] = np.arange(len(rows), dtype="f")
    tmp[:, -1] = scores
    return indexed_nms(tmp, max(1.0, (rows[:, :2] + rows[:, 2:4]).max()))[
        :750, 4
    ].astype(int)


def assign(rows, indices, cut=0.45):
    group = np.full(len(rows), -1, int)
    similarity = np.zeros(len(rows), "f")
    selected = rows[indices]
    if len(selected):
        for i in range(0, len(rows), 512):
            span = slice(i, i + 512)
            table = iou(rows[span], selected)
            ix = np.argmax(table, axis=1)
            high = table[np.arange(len(ix)), ix]
            group[span] = np.where(high >= cut, ix, -1)
            similarity[span] = high
        group[indices] = np.arange(len(indices))
        similarity[indices] = 1.0
    return group, similarity


def collection(rows, width, height, cut=0.42):
    a = sanitize(rows, width, height)
    if not len(a):
        return None
    model = a[:, 6].astype(int)
    scale = a[:, 8]
    pixel = np.sqrt(a[:, 2] * a[:, 3]) * scale
    edge = border(a, width, height)
    trust = np.clip((edge - 0.20) / 0.7, 0.06, 1.0)
    # Score scales differ. Distinguish high resolution evidence for tiny
    # faces from extrapolation on oversized faces, especially at crop edges.
    soft = np.where(model == 2, 0.70, np.where(np.isin(model, (1, 3)), 0.90, 1.0))
    soft *= np.where((model == 1) & (pixel > 176), 0.79, 1.0)
    q = a[:, 4] * soft * trust
    ix = seeds(a, q)
    group, sim = assign(a, ix, cut)
    # At most one observation per view per seed. Stable ties go to the
    # observation with better agreement with the selected neighbourhood.
    keep = np.flatnonzero(group >= 0)
    view = a[:, 5].astype(int)
    priority = (0.5 + 0.5 * sim) * q
    idx = keep[np.argsort(-priority[keep], kind="stable")]
    ids = np.unique(group[idx] * int(view.max() + 1) + view[idx], return_index=True)[1]
    take = idx[np.sort(ids)]
    return a, ix, take, group[take], sim[take], q, trust, pixel


def dynamic(rows, width, height, *, geometry=True, ranking=True):
    c = collection(rows, width, height)
    if c is None:
        return np.empty((0, 5), "f")
    a, ix, take, group, sim, q, _trust, pixel = c
    vote = a[take]
    n = len(ix)
    fitted = a[ix, :5].copy()
    # Measurement error is heteroscedastic. Estimate centre and half-extent
    # in each axis separately. Crop-truncated sides get less weight.
    if geometry:
        sigma = (0.030 + 1.12 / np.maximum(1, pixel[take])) * (
            1.0 + np.maximum(pixel[take] - 165, 0) / 430
        )
        weight = (q[take] ** 2) * (sim**1.5) / (sigma**2)
        mass = np.bincount(group, weight, minlength=n).clip(1.0e-10)
        for j in (0, 1):
            wc = (
                np.bincount(
                    group, (vote[:, j] + 0.5 * vote[:, 2 + j]) * weight, minlength=n
                )
                / mass
            )
            w = np.exp(
                np.bincount(group, np.log(vote[:, 2 + j]) * weight, minlength=n) / mass
            )
            fitted[:, j] = wc - 0.5 * w
            fitted[:, j + 2] = w
    if ranking:
        top = np.zeros(n)
        np.maximum.at(top, group, q[take])
        support = np.bincount(group, q[take] * np.minimum(sim / 0.65, 1.0), minlength=n)
        score = top + (1 - top) * (-np.expm1(-0.73 * np.maximum(support - top, 0.0)))
        fitted[:, 4] = score
    return order(fitted)


def predict(rows, width, height, arm):
    if arm == "nms":
        return order(rows[seeds(rows, rows[:, 4])])
    if arm in ("vote", "location"):
        from experiments.frontier.pyramid import vote

        return (
            vote(
                [rows[rows[:, 5] == i, :5] for i in np.unique(rows[:, 5])],
                boost=arm == "vote",
            )
            if len(rows)
            else np.empty((0, 5), "f")
        )
    if arm == "dynamic":
        return dynamic(rows, width, height)
    if arm == "geometry":
        return dynamic(rows, width, height, ranking=False)
    if arm == "ranking":
        return dynamic(rows, width, height, geometry=False)
    if arm == "consensus":
        from ..consensus.fusion import fuse

        return fuse(rows, width, height)
    raise ValueError(arm)
