"""What size common error makes a useful operator update unidentifiable?

For D in R^(p x c), the objective is
 min_i (<G_i,D> - 1/2 <D,H_i D>) - r ||D||_M.
The uncertainty term is the exact support function for a common additive
gradient error measured in the inverse M norm. It is an input assumption,
never estimated from inter-teacher agreement alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import brentq, minimize

if __package__:
    from . import solver
else:
    import solver


@dataclass(frozen=True)
class Support:
    lower: float
    upper: float
    weights: np.ndarray
    direction: np.ndarray
    cancelling_error: np.ndarray


@dataclass(frozen=True)
class Robust:
    delta: np.ndarray
    status: str
    lower: float
    upper: float
    gains: np.ndarray
    weights: np.ndarray
    error: np.ndarray
    threshold: Support

    @property
    def gap(self):
        return max(0.0, self.upper - self.lower)


def critical(metric, g):
    """Bracket the phase boundary with two witnesses independent of curvature."""
    m, g, vector = solver.validate(metric, g)
    if len(m) != 1:
        raise ValueError("A common uncertainty metric is required")
    sol = solver.solve(m, g)
    avg = np.einsum("i,ijk->jk", sol.weights, g)
    v = cho_solve(cho_factor(m[0]), avg)
    bound = float(np.linalg.norm(np.linalg.solve(np.linalg.cholesky(m[0]), avg)))
    test = v / bound if bound > 0 else np.zeros_like(v)
    lower = float(np.einsum("ijk,jk->i", g, test).min())
    if vector:
        avg, test = avg[:, 0], test[:, 0]
    return Support(max(0.0, min(lower, bound)), bound, sol.weights, test, -avg)


def aggregate(h, g, L, r):
    """Solve a single ellipsoidal norm-penalized quadratic in whitened space.

    The returned error is explicitly feasible and supplies a separate dual
    upper bound, even if the scalar root is only approximate.
    """
    z = np.linalg.solve(L, g)
    if np.linalg.norm(z) <= r:
        return np.zeros_like(g), -g, 0.0
    if r == 0.0:
        d = cho_solve(cho_factor(h), g)
        return d, np.zeros_like(g), float(0.5 * np.sum(g * d))
    K = np.linalg.solve(L, np.linalg.solve(L, h).T).T
    eig, V = np.linalg.eigh(0.5 * (K + K.T))
    if eig.min() <= 0.0:
        raise ArithmeticError("Insufficient numerical conditioning")
    c = np.sqrt(eig.min()) * np.sqrt(eig.max())
    p = V.T @ z

    def secular(t):
        ratio = t * c / ((1 - t) * eig + t * c)
        return float(np.linalg.norm(p * ratio[:, None]) - r)

    t = brentq(secular, 0.0, 1.0, xtol=5.0e-16, rtol=1.0e-15)
    y = V @ (p * ((1.0 - t) / ((1.0 - t) * eig + t * c))[:, None])
    if not np.any(y):
        # Limit at rounding to the endpoint. The norm ball still gives
        # an explicitly feasible error aligned with the whitened gradient.
        e = -r * z / np.linalg.norm(z)
    else:
        e = -r * y / np.linalg.norm(y)
    err = L @ e
    d = np.linalg.solve(L.T, y)
    rhs = g + err
    upper = 0.5 * float(np.sum(rhs * cho_solve(cho_factor(h), rhs)))
    return d, err, upper


def solve(h, g, metric, radius, *, rtol=1.0e-7, atol=1.0e-12, maxiter=200):
    """Maximize the common penalized gain. Unresolved proposals are refused."""
    if not (
        0 <= radius < np.inf and 0 < rtol < 1 and 0 <= atol < np.inf and maxiter >= 1
    ):
        raise ValueError("Invalid radius or tolerances")
    support = critical(metric, g)
    h, g, vector = solver.validate(h, g)
    L = np.linalg.cholesky(np.asarray(metric, "d").reshape(g.shape[1], g.shape[1]))
    h = np.broadcast_to(h, (len(g), len(L), len(L)))
    if support.upper <= radius:
        return Robust(
            np.zeros_like(support.direction),
            "common_error_can_cancel",
            0.0,
            0.0,
            np.zeros(len(g)),
            support.weights,
            support.cancelling_error,
            support,
        )

    def trial(weights):
        H = np.einsum("i,ijk->jk", weights, h)
        G = np.einsum("i,ijk->jk", weights, g)
        d, adverse, upper = aggregate(H, G, L, radius)
        gain = solver.gains(h, g, d) - radius * float(np.linalg.norm(L.T @ d))
        return gain, d, adverse, upper

    n = len(g)
    scale = max([atol, 1.0e-99, *[trial(p)[3] for p in np.eye(n)]])
    tol = atol + rtol * scale

    def objective(w):
        # SLSQP can evaluate the unconstrained origin on a trial line.
        if not np.any(w > 0):
            return 1.0e4, np.zeros_like(w)
        gains, _, _, _ = trial(w / w.sum())
        mean = w @ gains / w.sum()
        return mean / scale, (gains - mean) / (scale * w.sum())

    weights = support.weights.copy()
    bounds = [(0.0, 1.0)] * n
    if n > 1:
        ans = minimize(
            objective,
            weights,
            jac=True,
            method="SLSQP",
            bounds=bounds,
            constraints={
                "type": "eq",
                "fun": lambda w: float(w.sum() - 1),
                "jac": lambda w: np.ones_like(w),
            },
            options={"maxiter": maxiter, "ftol": 1.0e-14},
        )
        if np.isfinite(ans.x).all() and np.maximum(ans.x, 0.0).sum() > 0:
            weights = np.maximum(ans.x, 0.0)
            weights /= weights.sum()
        # Pairwise dual descent. The dual is convex on this segment.
        for _ in range(maxiter):
            gain, _, _, ub = trial(weights)
            if ub - min(gain) <= tol:
                break
            a = int(np.argmax(np.where(weights > 0, gain, -np.inf)))
            b = int(np.argmin(gain))
            if a == b:
                break
            ray = np.eye(n)[b] - np.eye(n)[a]
            end = float(weights[a])

            def deriv(t, ray=ray, weights=weights):
                return float(ray @ trial(weights + t * ray)[0])

            if deriv(0.0) >= 0.0:
                break
            t = end if deriv(end) <= 0.0 else brentq(deriv, 0.0, end)
            if not t:
                break
            weights = np.maximum(weights + t * ray, 0.0)
            weights /= weights.sum()
    gains, d, err, upper = trial(weights)
    lower = float(gains.min())
    if not np.isfinite([*gains, upper]).all() or lower > upper + tol:
        raise ArithmeticError("Invalid support bound")
    status = "accepted"
    if lower <= atol or upper - lower > tol:
        status = "unresolved"
        d = np.zeros_like(d)
        gains = np.zeros_like(gains)
        lower = 0.0
    return Robust(
        d[:, 0] if vector else d,
        status,
        lower,
        upper,
        gains,
        weights,
        err[:, 0] if vector else err,
        support,
    )


def response_radius(reference, original, candidate):
    """Tight Euclidean target perturbation radius for an actual fitted response.

    If positive, every perturbation *strictly smaller* preserves a strict
    reduction of squared error. At equality, a perturbation giving a tie
    is returned. A negative margin indicates a nominal regression.
    """
    y, u, v = (np.asarray(q, "d") for q in (reference, original, candidate))
    if (
        y.shape != u.shape
        or y.shape != v.shape
        or not u.size
        or any(not np.isfinite(q).all() for q in (y, u, v))
    ):
        raise ValueError("Mismatched or invalid responses")
    change = v - u
    norm = float(np.linalg.norm(change))
    if not norm:
        return 0.0, np.zeros_like(u)
    radius = float(np.sum((y - u - 0.5 * change) * change) / norm)
    return radius, (-radius / norm) * change
