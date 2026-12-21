"""Recover one positive definite input covariance from stored filter variances.

If a convolution directly precedes batch normalization, each running
variance is a noisy directional observation of the filter input covariance.
A log-determinant penalty resolves invisible directions towards isotropy.
The result is one regularized completion, not identification from weights.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def infer(filters, variance, *, strength=100.0, tolerance=1.0e-7, steps=60):
    """Minimize tr(C)-logdet(C)-d + k/2 ||diag(U C U')-1||^2.

    Whiten the observations by the reported variances and a common robust
    scalar. Solve in the measurement space. Positive definite line search,
    projected uncertainty and an independent primal-dual gap are explicit.
    """
    F, v = np.asarray(filters, "d"), np.asarray(variance, "d")
    if (
        F.ndim != 2
        or v.shape != (len(F),)
        or not F.size
        or not np.isfinite(v).all()
        or not np.isfinite(F).all()
        or not np.all(v > 0.0)
        or not 0 < strength < np.inf
        or not 0 < tolerance < 1
        or steps < 1
    ):
        raise ValueError("Invalid observations or solve settings")
    n, d = F.shape
    energy = np.sum(F * F, axis=1)
    if energy.min() <= 0:
        raise ValueError("Zero filter cannot explain a positive variance")
    scale = np.median(v / energy)
    U = F * np.sqrt(scale / v)[:, None]
    k = strength * d / n
    eye = np.eye(d)
    weights = np.zeros(n)

    def state(q, full):
        c = eye + U.T @ (q[:, None] * U)
        L = np.linalg.cholesky(0.5 * (c + c.T))
        value = float(-2 * np.log(L.diagonal()).sum() + q.sum() + 0.5 * (q @ q) / k)
        if not full:
            return value
        C = cho_solve((L, True), eye)
        z = U @ C
        residual = np.sum(z * U, axis=1) - 1.0
        grad = q / k - residual
        gap = float(k * 0.5 * (grad @ grad))
        second = z @ U.T
        second **= 2
        second.flat[:: n + 1] += 1.0 / k
        return value, gap, grad, second, C

    for i in range(steps):
        dual, gap, g, h, C = state(weights, True)
        if gap <= tolerance * max(1.0, abs(dual)):
            break
        ray = -cho_solve(cho_factor(h), g)
        slope = 1.0e-4 * (g @ ray)
        rate = 1.0
        while rate > 1.0e-11:
            try:
                if state(weights + rate * ray, False) <= dual + rate * slope:
                    weights += rate * ray
                    break
            except np.linalg.LinAlgError:
                pass
            rate *= 0.5
        if rate <= 1.0e-11:
            break
    dual, gap, _, _, C = state(weights, True)
    deviation = np.sum((U @ C) * U, axis=1) - 1.0
    before = np.sum(U * U, axis=1) - 1.0
    primal = float(
        np.trace(C) - np.linalg.slogdet(C)[1] - d + 0.5 * k * (deviation @ deviation)
    )
    if abs(primal + dual - gap) > 1.0e-6 * max(1.0, primal) or gap > tolerance * max(
        1.0, abs(dual)
    ):
        raise ArithmeticError(("Unresolved covariance", gap, primal, dual))
    return scale * C, {
        "relative_rmse_before": float(np.sqrt(np.mean(before**2))),
        "relative_rmse_after": float(np.sqrt(np.mean(deviation**2))),
        "scale": float(scale),
        "gap": gap,
        "primal": primal,
        "lower": -dual,
        "steps": i + 1,
    }


def lift(filters, variance, *, strength=100.0):
    S, audit = infer(filters, variance, strength=strength)
    return filters @ np.linalg.cholesky(S), audit
