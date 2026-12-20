"""Apply one frozen four-dimensional delta to a decoded operator output.

Only NumPy is needed. Box format x, y, width, height, then optional unchanged
columns. The translation units must match the calibration pixel convention.
"""

import json
from pathlib import Path

import numpy as np


def load_delta(corrections, key):
    rule = json.loads(Path(corrections).read_text())["models"][key]
    data = np.asarray(rule["coeff"]["constant4_plain"], dtype=float)
    if data.shape != (4, 4) or not np.all(data == data[0]):
        raise ValueError("Expected a single constant correction")
    return data[0].copy()


def transform(delta):
    d = np.asarray(delta, dtype=float)
    if d.shape != (4,) or not np.isfinite(d).all():
        raise ValueError("Need [dx,dy,dlogw,dlogh]")
    with np.errstate(over="raise", under="raise"):
        scale = np.exp(d[2:])
    a = np.eye(4)
    a[[0, 1], [2, 3]] = (1.0 - scale) * 0.5
    a[[2, 3], [2, 3]] = scale
    return a, np.r_[d[:2], 0.0, 0.0]


def apply(rows, delta):
    x = np.asarray(rows)
    if (
        x.ndim != 2
        or x.shape[1] < 4
        or not np.issubdtype(x.dtype, np.floating)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected finite floating xywh rows")
    a, c = transform(delta)
    y = x.copy()
    y[:, :4] = x[:, :4] @ a.T + c
    if not np.isfinite(y).all():
        raise FloatingPointError("Out of range output")
    return y


def fold_xywh(matrix, bias, delta):
    """Exact for an affine map ending in decoded xywh, before FP rounding.

    This cannot move the operation through non-linear decoding, clipping
    or suppression. Do not use raw anchor or DFL rows as decoded boxes.
    """
    w, b = np.asarray(matrix, float), np.asarray(bias, float)
    if (
        w.ndim != 2
        or w.shape[0] != 4
        or b.shape != (4,)
        or not np.isfinite(w).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Expected four output channels with an existing bias")
    a, c = transform(delta)
    return a @ w, a @ b + c
