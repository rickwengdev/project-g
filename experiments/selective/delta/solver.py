"""Closed-form robust step in the local curvature metric.

The first residual vector defines the reference. Additional rows represent
plausible alternatives. The resulting ball is a sensitivity set, not a
statistical confidence region. Operator and residual must share coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Step:
    delta: np.ndarray
    ordinary: np.ndarray
    signal: float
    radius: float
    factor: float
    bound: float
    worst_input_gain: float

    def receipt(self):
        return {
            "delta": self.delta.tolist(),
            "ordinary": self.ordinary.tolist(),
            "signal": self.signal,
            "radius": self.radius,
            "factor": self.factor,
            "bound": self.bound,
            "worst_input_gain": self.worst_input_gain,
        }


def solve(jacobian, residuals, *, weights=None, damping=0.0, radius_floor=0.0):
    """Maximize min_g' g'·d - d^T H d/2 in ||g'-g||_(H^-1) <= radius.

    Inputs are the local output Jacobian (n,p), scenario residuals (s,n)
    in desired-minus-current coordinates, and nonnegative sample weights.
    H=J.T W J + damping I must be positive definite. Weights are normalized.
    """
    j, r = np.asarray(jacobian, dtype=float), np.asarray(residuals, dtype=float)
    if j.ndim != 2 or r.ndim != 2 or 0 in j.shape + r.shape or j.shape[0] != r.shape[1]:
        raise ValueError("Expected nonempty J[n,p] and residuals[s,n]")
    w = np.ones(len(j)) if weights is None else np.asarray(weights, dtype=float)
    if (
        w.shape != (len(j),)
        or not all(np.isfinite(a).all() for a in (j, r, w, damping, radius_floor))
        or np.any(w < 0)
        or not np.isfinite(w.sum())
        or w.sum() <= 0
        or min(damping, radius_floor) < 0
    ):
        raise ValueError("Invalid observations or regularization")
    w = w / w.sum()
    root = np.sqrt(w)[:, None] * j
    if not damping and np.linalg.matrix_rank(root) < j.shape[1]:
        raise ValueError(
            "Unidentified parameters. Remove null directions or supply positive damping."
        )
    h = root.T @ root + damping * np.eye(j.shape[1])
    l = np.linalg.cholesky(h)
    gradients = (r * w) @ j
    whitened = np.linalg.solve(l, gradients.T).T
    q = whitened[0]
    signal = float(np.linalg.norm(q))
    radius = max(
        float(radius_floor), float(np.max(np.linalg.norm(whitened - q, axis=1)))
    )
    if not np.isfinite([signal, radius]).all():
        raise FloatingPointError("Non-finite curvature geometry")
    factor = max(0.0, 1.0 - radius / signal) if signal > 0 else 0.0
    ordinary = np.linalg.solve(l.T, q)
    delta = factor * ordinary
    bound = 0.5 * max(0.0, signal - radius) ** 2
    gain = float((gradients @ delta).min() - 0.5 * (delta @ h @ delta))
    if not np.isfinite([bound, gain]).all() or gain < bound - 1.0e-9 * max(1.0, bound):
        raise ArithmeticError("Could not reproduce the quadratic guarantee")
    return Step(delta, ordinary, signal, radius, factor, bound, gain)
