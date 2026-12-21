"""One common direction with quadratic safeguards on collateral changes.

Maximize t subject to q_i(d)>=t and c_j(d)>=-budget_j. Each q and c is
a linear gain minus a nonnegative quadratic loss. We return the feasible
value and a dual upper bound, even if numerical convergence was imperfect.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from .solver import validate


@dataclass(frozen=True)
class Bounded:
    delta: np.ndarray
    mix: np.ndarray
    multipliers: np.ndarray
    gain: np.ndarray
    slack: np.ndarray
    lower: float
    upper: float
    status: str
    steps: int

    def audit(self):
        return {
            "mix": self.mix.tolist(),
            "multipliers": self.multipliers.tolist(),
            "gain": self.gain.tolist(),
            "slack": self.slack.tolist(),
            "lower": self.lower,
            "upper": self.upper,
            "gap": max(0.0, self.upper - self.lower),
            "status": self.status,
            "steps": self.steps,
        }


def utility(d, h, g):
    return g @ d - 0.5 * np.sum(d * (h @ d), axis=1)


def radius(d, b, a, allow):
    """Largest t in [0,1] such that t*d obeys all quadratic constraints."""
    if not np.any(d):
        return 1.0
    curvature = 0.5 * np.sum(d * (b @ d), axis=1)
    linear = a @ d
    cap = 1.0
    for u, v, k in zip(curvature, linear, allow, strict=True):
        if u - v <= k:
            continue
        z = np.sqrt(max(0.0, v * v + 4 * u * k))
        root = 2 * k / (z - v) if v < 0 else (z + v) / (2 * u)
        cap = min(cap, root)
    return float(max(0.0, cap))


def solve(h, g, b, a, budget, *, maxiter=400, atol=1.0e-8):
    h, g, vector = validate(h, g)
    if not vector:
        raise ValueError("Use vectorized parameters for task constraints")
    g = g[:, :, 0]
    n, p = g.shape
    h = np.broadcast_to(h, (n, p, p))
    b = np.array(b, dtype=float)
    a = np.array(a, dtype=float)
    if a.ndim != 2 or a.shape[1] != p or not len(a) or b.shape != (len(a), p, p):
        raise ValueError("Constraint shape mismatch")
    m = len(a)
    k = np.broadcast_to(np.array(budget, dtype=float), (m,)).copy()
    if (
        not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or not np.isfinite(k).all()
        or np.min(k) <= 0
        or not np.allclose(b, b.transpose(0, 2, 1))
        or maxiter <= 0
    ):
        raise ValueError("Require finite positive budgets and symmetric costs")
    b = (b + b.transpose(0, 2, 1)) * 0.5
    if np.any(np.linalg.eigvalsh(b)[:, 0] < -1.0e-10):
        raise ValueError("Nonconvex cost")
    # Scale the dual variables. The returned multipliers always use the
    # original units. The primal is not rescaled by this substitution.
    norm = (
        np.trace(h, axis1=1, axis2=2).mean()
        / np.trace(b, axis1=1, axis2=2).clip(1.0e-12)
    ).clip(1.0e-8, 1.0e8)
    # Purely linear constraints have zero trace. Bound their scale by
    # the gradient norm instead of allowing an enormous dual variable.
    floor = np.linalg.norm(g, axis=1).mean()
    norm = np.minimum(norm, max(floor, 1.0) / np.linalg.norm(a, axis=1).clip(1.0e-10))
    hs = np.concatenate([h, b * norm[:, None, None]])
    gs = np.vstack([g, a * norm[:, None]])
    penalty = np.r_[np.zeros(n), norm * k]

    def point(w):
        H = np.einsum("i,ijk->jk", w, hs)
        return cho_solve(cho_factor(H, check_finite=False), w @ gs, check_finite=False)

    def dual(w):
        d = point(w)
        return float(0.5 * ((w @ gs) @ d) + w @ penalty), utility(d, hs, gs) + penalty

    u = np.r_[np.full(n, 1.0 / n), np.ones(m) / m]
    constraints = {
        "type": "eq",
        "fun": lambda w: float(w[:n].sum() - 1),
        "jac": lambda w: np.r_[np.ones(n), np.zeros(m)],
    }
    opt = minimize(
        dual,
        u,
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * n + [(0.0, None)] * m,
        constraints=constraints,
        options={"maxiter": maxiter, "ftol": 1.0e-12},
    )
    w = np.maximum(opt.x, 0)
    if not np.isfinite(w).all() or not w[:n].sum():
        raise ArithmeticError("No dual point")
    w[:n] /= w[:n].sum()
    upper = float(dual(w)[0])
    d = point(w)
    d *= radius(d, b, a, k)
    lower = utility(d, h, g).min()
    slack = utility(d, b, a) + k
    if (
        not np.isfinite([upper, lower, *slack]).all()
        or upper < lower - atol
        or min(slack) < -atol
    ):
        raise ArithmeticError("Invalid primal, dual or constraint result")
    status = "optimal"
    if lower <= 0:
        d = np.zeros_like(d)
        status = "abstain"
    elif upper - lower > atol:
        status = "feasible"
    gains = utility(d, h, g)
    slack = utility(d, b, a) + k
    return Bounded(
        d,
        w[:n],
        w[n:] * norm,
        gains,
        slack,
        float(min(gains)),
        max(0.0, upper),
        status,
        int(opt.nit),
    )


def constraints(anchors, errors, output):
    """Return quadratic gains relative to the OLS layer SSE for each domain.

    anchors has matrices of the retained input features projected on the
    small correction basis. Shape the perturbation in C row-major order.
    """
    h, g = [], []
    for x, e in zip(anchors, errors, strict=True):
        x = np.asarray(x, dtype=float)
        e = np.asarray(e, dtype=float)
        if (
            e.shape != (len(x), output)
            or not np.isfinite(x).all()
            or not np.isfinite(e).all()
        ):
            raise ValueError("Invalid layer shapes")
        factor = 2.0 / max(np.sum(e**2), 1.0e-16)
        h.append(np.kron((x.T @ x) * factor, np.eye(output)))
        g.append((factor * (x.T @ e)).ravel())
    return np.array(h), np.array(g)
