"""Linear channel controls and conditional-moment uncertainty, without images.

The UDFC comparison is an equation-level adaptation to a common fixed
mask. No claim of reproducing its original end-to-end pruning procedure.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

if __package__:
    from ... import ambiguity, prior, solver
else:
    import ambiguity
    import prior
    import solver


def udfc_map(filters, scale, offset, keep, *, alpha=0.01, ridge=0.0):
    """Solve Bai et al., ICCV 2023, eqs. 12/17/20 for each dropped row.

    B_i = W_i gamma_i/sigma_i. Scale the j-th objective by
    (gamma_j/sigma_j)^2. The new intercept penalty is alpha times that
    quantity. A rank-one correction handles all lost rows at once. For
    rank deficiency we explicitly take the minimum-norm solution.
    """
    f, b, c, idx = (
        np.asarray(filters, "d"),
        np.asarray(scale, "d"),
        np.asarray(offset, "d"),
        np.asarray(keep),
    )
    if (
        not np.isfinite(f).all()
        or not np.isfinite(b).all()
        or not np.isfinite(c).all()
        or f.ndim != 2
        or not f.size
        or b.shape != c.shape
        or b.shape != (len(f),)
        or idx.ndim != 1
        or len(idx) == 0
        or idx.dtype.kind not in "iu"
        or len(np.unique(idx)) != len(idx)
        or idx.min() < 0
        or idx.max() >= len(f)
        or not 0 <= alpha < np.inf
        or not 0 <= ridge < np.inf
    ):
        raise ValueError("Invalid channel reconstruction problem")
    lose = np.setdiff1d(np.arange(len(b)), idx)
    B = f * b[:, None]
    x = B[idx]
    z = B[lose]
    q = c[idx]
    penalty = alpha * b[lose] ** 2
    H = x @ x.T
    if ridge > 0.0:
        H.flat[:: len(H) + 1] += ridge * max(H.diagonal().mean(), 1.0e-20)
        factor = cho_factor(H)
        base = cho_solve(factor, x @ z.T)
        ray = cho_solve(factor, q)
    else:
        eig, V = np.linalg.eigh((H + H.T) / 2.0)
        retain = eig > max(1.0e-18, eig[-1] * 1.0e-12)
        U = V[:, retain]
        inv = U / eig[retain]
        base = inv @ (U.T @ (x @ z.T))
        perp = q - U @ (U.T @ q)
        if np.linalg.norm(perp) > max(1.0e-11, 1.0e-8 * np.linalg.norm(q)):
            v = (c[lose] - q @ base) * (penalty > 0.0)
            return base + np.outer(perp / (perp @ perp), v)
        ray = inv @ (U.T @ q)
    residual = c[lose] - q @ base
    return base + np.outer(ray, penalty * residual / (1.0 + penalty * (q @ ray)))


def cosine_map(filters, scale, keep):
    """Nearest direction, positive-part scale, no data or calibration."""
    effective = filters * scale[:, None]
    norm = np.linalg.norm(effective, axis=1).clip(1.0e-15)
    other = np.setdiff1d(np.arange(len(filters)), keep)
    correlation = (effective[keep] / norm[keep, None]) @ (
        effective[other] / norm[other, None]
    ).T
    match = np.argmax(correlation, axis=0)
    matrix = np.zeros_like(correlation)
    columns = np.arange(len(other))
    matrix[match, columns] = (
        correlation[match, columns].clip(0.0) * norm[other] / norm[keep[match]]
    )
    return matrix


def apply_map(mapping, w, keep):
    other = np.setdiff1d(np.arange(len(w)), keep)
    return w[keep] + mapping @ w[other]


def reduced(hypotheses, w, keep, steps, ridge=0.001):
    """Quadratic gains in the span of three complete weight corrections."""
    rays = np.stack([a - w[keep] for a in steps])
    b = rays.reshape(len(rays), -1)
    other = np.setdiff1d(np.arange(len(w)), keep)
    H, G = [], []
    for mat in hypotheses:
        cost = max(
            1.0e-20, float((w[other] * (mat[np.ix_(other, other)] @ w[other])).sum())
        )
        h = mat[np.ix_(keep, keep)]
        h.flat[:: len(h) + 1] += ridge * float(h.trace()) / len(h)
        g = mat[np.ix_(keep, other)] @ w[other]
        projected = b @ (h @ rays).reshape(len(rays), -1).T / cost
        # Small fixed coefficient penalty handles coincident directions.
        H.append(0.5 * (projected + projected.T) + 1.0e-7 * np.eye(len(b)))
        G.append(b @ g.ravel() / cost)
    h, g = np.stack(H), np.stack(G)
    joint = solver.solve(h, g)
    M = h.mean(0)
    delta = np.linalg.solve(np.linalg.cholesky(M), (g - g.mean(0)).T)
    rho = 0.5 * float(np.median(np.linalg.norm(delta, axis=0)))
    robust = ambiguity.solve(h, g, M, rho)
    coefficients = {
        "mean": solver.reference(h, g),
        "joint": joint.delta,
        "uncertain": robust.delta,
    }
    params = {
        k: w[keep] + np.einsum("i,ijk->jk", v, rays) for k, v in coefficients.items()
    }
    audit = {
        "coefficients": {k: v.tolist() for k, v in coefficients.items()},
        "lower": joint.lower,
        "upper": joint.upper,
        "radius": rho,
        "threshold": [robust.threshold.lower, robust.threshold.upper],
        "robust_status": robust.status,
        "robust_lower": robust.lower,
    }
    return params, audit


def fit(
    F, mu, scale, act, pool, w, *, mean_in=None, var_in=None, epsilon=0.0, width=None
):
    """Width count and ranking are identical to the analytical main comparison."""
    ids = prior.select(
        scale**2 * np.sum(w * w, axis=1), len(F) // 2 if width is None else width
    )
    if var_in is not None:
        factor = scale / np.sqrt(var_in + epsilon)
        intercept = mu - factor * mean_in
        label = "batchnorm"
    else:
        # Layer-normalized MLP extension. F and mu already contain the folded
        # normalized affine map. There is no stored BN variance here.
        factor = np.ones(len(F))
        intercept = mu
        label = "affine_only"
    y = {}
    y["neighbor"] = apply_map(cosine_map(F, factor, ids), w, ids)
    for a, ridge in (("udfc", 0.0), ("udfc_ridge", 0.001)):
        y[a] = apply_map(udfc_map(F, factor, intercept, ids, ridge=ridge), w, ids)
    moments = [
        prior.moment(F, mu, scale, act, pooling=pool, order=i) for i in (1, 2, 8)
    ]
    steps = [prior.projection(m, w, ids) for m in moments]
    y["linear"], y["quadratic"], y["analytic"] = steps
    alt, proof = reduced(moments, w, ids, steps)
    y.update(alt)
    if not all(np.isfinite(q).all() for q in y.values()):
        raise ValueError("Non-finite coefficients")
    return {a: (ids, v.astype("f")) for a, v in y.items()}, {
        "input_type": label,
        **proof,
    }
