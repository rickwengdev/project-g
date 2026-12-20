"""Common parameter corrections for a finite collection of quadratic gains.

For scenario i, gain_i(D) = <G_i,D> - tr(D.T H_i D)/2. All H_i must
be positive definite. The primal direction and the simplex dual supply
independent bounds. An uncertain solution cannot silently become a certificate.
Relates to multiple-gradient descent when H is shared across scenarios.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


@dataclass(frozen=True)
class Result:
    delta: np.ndarray
    weights: np.ndarray
    gains: np.ndarray
    lower: float
    upper: float
    gap: float
    iterations: int
    status: str

    def audit(self):
        return {
            "weights": self.weights.tolist(),
            "gains": self.gains.tolist(),
            "lower": self.lower,
            "upper": self.upper,
            "gap": self.gap,
            "iterations": self.iterations,
            "status": self.status,
            "norm": float(np.linalg.norm(self.delta)),
        }


def validate(h, g):
    h = np.asarray(h, "d")
    g = np.asarray(g, "d")
    if g.ndim not in (2, 3) or 0 in g.shape or not np.isfinite(g).all():
        raise ValueError(
            "Expected finite gradients with shape (scenarios, parameters[, outputs])"
        )
    vector = g.ndim == 2
    if vector:
        g = g[:, :, None]
    n, p, _ = g.shape
    if h.shape == (p, p):
        h = h[None]
    if h.shape not in ((1, p, p), (n, p, p)) or not np.isfinite(h).all():
        raise ValueError("Expected a matching Hessian or a stack of Hessians")
    if not np.allclose(h, h.transpose(0, 2, 1), rtol=1.0e-10, atol=1.0e-13):
        raise ValueError("Asymmetric curvature")
    h = 0.5 * (h + h.transpose(0, 2, 1))
    try:
        np.linalg.cholesky(h)
    except np.linalg.LinAlgError:
        raise ValueError(
            "Unidentified directions. Reduce the basis or supply positive damping."
        ) from None
    return h, g, vector


def gains(h, g, d):
    """Gain in every scenario. The returned certificate is for these data only."""
    if d.ndim == 1:
        d = d[:, None]
    if g.ndim == 2:
        g = g[:, :, None]
    return np.einsum("sik,ik->s", g - 0.5 * (h @ d), d)


def _blend(h, g, u):
    H = h[0] if len(h) == 1 else np.einsum("i,ijk->jk", u, h)
    G = np.einsum("i,ijk->jk", u, g)
    return cho_solve(cho_factor(H, check_finite=False), G, check_finite=False)


def _ball(h, g):
    """Reference is the equally weighted mean, using the mean Hessian."""
    avg = h.mean(0)
    grad = g.mean(0)
    diff = g - grad
    L = np.linalg.cholesky(avg)
    y = np.linalg.solve(L, grad)
    norms = np.linalg.norm(np.linalg.solve(L[None], diff), axis=(1, 2))
    s = np.linalg.norm(y)
    alpha = max(0.0, 1.0 - float(norms.max()) / s) if s > 0 else 0.0
    return np.linalg.solve(L.T, y) * alpha


def reference(h, g, method="mean"):
    """Plain regression, mean-curvature ball, or skip. Ball is a control only."""
    h, g, vector = validate(h, g)
    if method == "mean":
        d = _blend(h, g, np.full(len(g), 1.0 / len(g)))
    elif method == "ball":
        d = _ball(h, g)
    elif method == "skip":
        d = np.zeros_like(g[0])
    else:
        raise ValueError(method)
    return d[:, 0] if vector else d


def solve(h, g, *, rtol=1.0e-8, atol=1.0e-13, maxiter=250, minimum_gain=0.0):
    """Solve max_D min_i gain_i(D) by minimizing the simplex dual.

    Return the candidate only if its direct primal lower bound is positive
    and the duality gap is small. A rejected update is an exact zero.
    """
    h, g, vector = validate(h, g)
    if (
        not np.isfinite([rtol, atol, minimum_gain]).all()
        or min(rtol, atol, minimum_gain) < 0
        or maxiter < 1
    ):
        raise ValueError("Invalid tolerances")
    n = len(g)
    u = np.full(n, 1.0 / n)
    if len(h) == 1:
        L = np.linalg.cholesky(h[0])
        x = np.linalg.solve(L[None], g).reshape(n, -1)
        gram = x @ x.T

        def evaluate(w):
            v = gram @ w
            return float(0.5 * (w @ v)), v
    else:

        def evaluate(w):
            d = _blend(h, g, w)
            v = gains(h, g, d)
            return float(w @ v), v

    scale = max(atol, max(evaluate(x)[0] for x in np.eye(n)), 1.0e-280)

    def value(w):
        y, v = evaluate(w)
        return y / scale, v / scale

    tol = atol + rtol * scale
    it = 0
    if n > 1 and scale > atol:
        # One-dimensional line search fallback below also checks the
        # SLSQP solution rather than relying on its solver status code.
        res = minimize(
            value,
            u,
            jac=True,
            method="SLSQP",
            constraints={
                "type": "eq",
                "fun": lambda w: w.sum() - 1,
                "jac": lambda w: np.ones_like(w),
            },
            bounds=[(0.0, 1.0)] * n,
            options={"maxiter": maxiter, "ftol": 2.0e-14},
        )
        if np.isfinite(res.x).all() and np.maximum(res.x, 0).sum() > 0:
            u = np.maximum(res.x, 0)
            u /= u.sum()
        it = int(res.nit)
        for _ in range(maxiter):
            _, v = evaluate(u)
            if u @ v - v.min() <= tol:
                break
            # Pairwise Frank-Wolfe repair, transferring mass along an
            # actual descent edge and locating its one-dimensional optimum.
            high = int(np.argmax(np.where(u > 0, v, -np.inf)))
            low = int(np.argmin(v))
            if high == low:
                break
            direction = np.eye(n)[low] - np.eye(n)[high]
            a, b = 0.0, float(u[high])
            if len(h) == 1:
                c = float(direction @ gram @ direction)
                alpha = min(b, max(0.0, (v[high] - v[low]) / c)) if c > 0 else b
            elif evaluate(u + b * direction)[1] @ direction <= 0:
                alpha = b
            else:
                for _bisect in range(36):
                    mid = (a + b) * 0.5
                    if evaluate(u + mid * direction)[1] @ direction < 0:
                        a = mid
                    else:
                        b = mid
                alpha = 0.5 * (a + b)
            if alpha <= 0:
                break
            u += alpha * direction
            u = np.maximum(u, 0.0)
            u /= u.sum()
            it += 1
    d = _blend(h, g, u)
    v = gains(h, g, d)
    upper = float(0.5 * np.sum(d * np.einsum("i,ijk->jk", u, g)))
    if not np.isfinite(d).all() or not np.isfinite([*v, upper]).all() or upper < -tol:
        raise ArithmeticError("Non-finite or infeasible dual")
    upper = max(upper, 0.0)
    lower = float(v.min())
    if lower > upper + tol:
        raise ArithmeticError("Primal exceeds dual")
    status = "accepted"
    if upper <= max(atol, minimum_gain):
        status = "no_supported_gain"
    elif min(upper - lower, upper) > tol or lower <= 0:
        status = "uncertified"
    elif lower <= minimum_gain:
        status = "below_floor"
    if status != "accepted":
        d = np.zeros_like(d)
        v = np.zeros_like(v)
        lower = 0.0
    if vector:
        d = d[:, 0]
    return Result(d, u, v, lower, upper, max(0.0, upper - lower), it, status)


def moments(designs, residuals, *, damping=1.0e-3, relative=False):
    """Compute H_i and G_i without storing any full-network Jacobian.

    Damping is relative to the mean diagonal of the unregularized H.
    A relative objective normalizes by the initial Frobenius error.
    """
    hs, gs = [], []
    if not np.isfinite(damping) or damping < 0:
        raise ValueError("Non-negative damping required")
    for x, y in zip(designs, residuals, strict=True):
        x, y = np.asarray(x, "d"), np.asarray(y, "d")
        if x.ndim != 2 or y.ndim not in (1, 2) or len(x) != len(y) or not len(x):
            raise ValueError("Incompatible design")
        normalizer = max(1.0e-15, float(np.sum(y * y))) if relative else float(len(x))
        h = (x.T @ x) / normalizer
        h.flat[:: len(h) + 1] += damping * max(1.0e-12, float(h.trace()) / len(h))
        hs.append(h)
        gs.append((x.T @ y) / normalizer)
    if not hs:
        raise ValueError("No scenarios")
    return np.stack(hs), np.stack(gs)
