"""Fold the common solver into an existing affine output map, with no new inference ops."""

from __future__ import annotations

import numpy as np

from .solver import solve


def fold(
    matrix, bias, samples, residuals, *, weights=None, damping=0.0, radius_floor=0.0
):
    """Use F(x)=x @ matrix.T + bias. Each output has an independent ambiguity ball.

    matrix has shape (outputs,inputs), samples (n,inputs) and desired minus
    current outputs (scenarios,n,outputs). Floating-point casts are the caller's
    responsibility. This also describes 1x1 pointwise convolution on a list of
    spatial samples when the operator already has a bias.
    """
    w, b, x, r = [np.asarray(v, float) for v in (matrix, bias, samples, residuals)]
    if (
        w.ndim != 2
        or b.shape != (w.shape[0],)
        or x.ndim != 2
        or x.shape[1] != w.shape[1]
    ):
        raise ValueError("Incompatible affine layer")
    if (
        r.ndim != 3
        or r.shape[1:] != (len(x), len(w))
        or not np.isfinite(w).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Invalid weights or output residuals")
    j = np.column_stack((x, np.ones(len(x))))
    steps = [
        solve(
            j, r[:, :, i], weights=weights, damping=damping, radius_floor=radius_floor
        )
        for i in range(len(w))
    ]
    diff = np.stack([a.delta for a in steps])
    return w + diff[:, :-1], b + diff[:, -1], steps
