"""Fit an effective feature covariance from an activation and channel statistics.

For standardized Gaussian channels with correlation R the k-th orthonormal
Hermite coefficient multiplies R**k elementwise. Truncation keeps every term
positive semidefinite. This is a structural prior, not an assertion that the
actual input distribution is Gaussian.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import ndtr, roots_hermitenorm


def activation(t, name):
    if name == "identity":
        return t
    if name == "relu":
        return np.maximum(t, 0.0)
    if name == "gelu":
        return t * ndtr(t)
    if name == "hardswish":
        return t * np.clip(t + 3.0, 0.0, 6.0) / 6.0
    if name == "silu":
        return t / (1.0 + np.exp(-np.clip(t, -500.0, 500.0)))
    raise ValueError("Unknown nonlinearity")


def coefficients(mean, scale, kind, *, order=8, nodes=160):
    mu = np.asarray(mean, dtype="d")
    s = np.asarray(scale, dtype="d")
    if (
        mu.ndim != 1
        or s.shape != mu.shape
        or not len(s)
        or not np.isfinite(mu).all()
        or not np.isfinite(s).all()
    ):
        raise ValueError("Finite channel mean and signed scale vectors required")
    if not 0 <= order < nodes or nodes > 1024:
        raise ValueError("Quadrature order")
    x, w = roots_hermitenorm(nodes)
    phi = activation(mu[:, None] + s[:, None] * x, kind)
    hermite = [np.ones_like(x)]
    for j in range(order):
        prev = hermite[j - 1] if j else 0.0
        hermite.append((x * hermite[j] - np.sqrt(j) * prev) / np.sqrt(j + 1))
    H = np.stack(hermite, axis=1)
    return phi @ (w[:, None] * H / np.sqrt(2 * np.pi))


def moment(
    kernel, mean, scale, kind, *, order=8, pooling=1.0, centered=False, nodes=160
):
    a = np.asarray(kernel, dtype="d")
    h = coefficients(mean, scale, kind, order=order, nodes=nodes)
    if (
        a.ndim != 2
        or not a.size
        or len(a) != len(h)
        or not np.isfinite(a).all()
        or not 1 <= pooling < np.inf
    ):
        raise ValueError(
            "Need one finite filter per channel and a positive pooling count"
        )
    length = np.linalg.norm(a, axis=1)
    if np.any(length == 0.0):
        if np.any(np.asarray(scale)[length == 0.0] != 0.0):
            raise ValueError("A zero filter has no varying activation")
        length = length.clip(1.0e-12)
    normalized = a / length[:, None]
    corr = normalized @ normalized.T
    outer = np.zeros_like(corr)
    rho = np.ones_like(corr)
    for j in range(1, h.shape[1]):
        rho *= corr
        outer += np.outer(h[:, j], h[:, j]) * rho
    outer /= pooling
    if not centered:
        outer += np.outer(h[:, 0], h[:, 0])
    return (outer + outer.T) * 0.5


def trace_matched(observed, prior, fraction):
    a, b = np.asarray(observed, "d"), np.asarray(prior, "d")
    if (
        a.ndim != 2
        or a.shape[0] != a.shape[1]
        or b.shape != a.shape
        or not 0 <= fraction <= 1
        or not b.trace() > 0
    ):
        raise ValueError("Invalid moment mixing")
    return (1 - fraction) * a + fraction * (a.trace() / b.trace()) * b


def projection(moment, weight, keep, *, ridge=0.001):
    """W_keep + D solves the corresponding quadratic reconstruction problem."""
    m, w, j = np.asarray(moment, "d"), np.asarray(weight, "d"), np.asarray(keep)
    if (
        w.ndim != 2
        or m.shape != (len(w), len(w))
        or not np.isfinite(m).all()
        or not np.isfinite(w).all()
        or not np.allclose(m, m.T)
        or not 0 <= ridge < np.inf
        or j.ndim != 1
        or j.dtype.kind not in "iu"
        or len(j) == 0
        or j.min() < 0
        or j.max() >= len(w)
        or len(np.unique(j)) != len(j)
    ):
        raise ValueError("Invalid covariance, weights or index subset")
    missing = np.setdiff1d(np.arange(len(w)), j)
    h = m[np.ix_(j, j)]
    g = m[np.ix_(j, missing)] @ w[missing]
    h.flat[:: len(h) + 1] += ridge * max(1.0e-16, float(h.trace()) / len(h))
    return w[j] + cho_solve(cho_factor(h), g)


def select(score, count):
    a = np.asarray(score, "d")
    if a.ndim != 1 or not 0 < count <= len(a) or not np.isfinite(a).all():
        raise ValueError("Invalid channel scores")
    return np.sort(np.argsort(-a, kind="stable")[:count])


def eliminate(moment, weights, count, *, ridge=0.01, block=16):
    """Batched OBS baseline: charge conditional, not marginal, importance.

    Retain original coordinates in increasing order. The block decisions
    are recomputed after every removal, not a global optimality guarantee.
    """
    M, W = np.asarray(moment, "d"), np.asarray(weights, "d")
    size = len(W)
    if (
        M.shape != (size, size)
        or W.ndim != 2
        or not 0 < count < size
        or block < 1
        or not 0 < ridge < np.inf
    ):
        raise ValueError("Unexpected OBS problem")
    ix = np.arange(size)
    h = M + np.eye(size) * ridge * M.trace() / size
    K = cho_solve(cho_factor(h), np.eye(size))
    while len(ix) > count:
        cost = np.sum(W * W, axis=1) / np.diag(K)
        remove = np.argsort(cost, kind="stable")[: min(block, len(ix) - count)]
        retain = np.setdiff1d(np.arange(len(ix)), remove, assume_unique=True)
        cross = K[np.ix_(retain, remove)]
        factor = cho_factor(K[np.ix_(remove, remove)])
        W = W[retain] - cross @ cho_solve(factor, W[remove])
        K = K[np.ix_(retain, retain)] - cross @ cho_solve(factor, cross.T)
        ix = ix[retain]
    return ix
