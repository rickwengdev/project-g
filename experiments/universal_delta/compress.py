"""Fit one update to compensate channel loss in a real narrow affine operator.

All designs are post-nonlinearity features, channel last. The original
operator provides the target. No task labels go into this fit.
"""

from __future__ import annotations

import numpy as np

if __package__:
    from . import solver
else:
    import solver

METHODS = ("naive", "clean", "ols", "mean", "ball", "hull", "joint")


def choose(x, w, remain, block=1):
    a = np.asarray(x, float)
    if (
        a.ndim != 2
        or w.ndim != 2
        or a.shape[1] != len(w)
        or not np.isfinite(a).all()
        or not np.isfinite(w).all()
    ):
        raise ValueError("Malformed activations")
    if block < 1 or len(w) % block or not 0 < remain < len(w) or remain % block:
        raise ValueError("Bad channel budget")
    score = (a * a).mean(0) * np.sum(w.astype(float) ** 2, axis=1)
    rank = score.reshape(-1, block).sum(1)
    indices = np.sort(np.argsort(-rank, kind="stable")[: remain // block])
    return (indices[:, None] * block + np.arange(block)).reshape(-1)


def build(scenarios, weight, remain, *, block=1, damping=1.0e-3):
    w = np.asarray(weight, "d")
    keep = choose(scenarios[0], w, remain, block)
    erased = np.setdiff1d(np.arange(len(w)), keep)
    designs = []
    residual = []
    for x in scenarios:
        x = np.asarray(x, "d")
        designs.append(x[:, keep])
        residual.append(x[:, erased] @ w[erased])
    # One reference basis for all variants, including the naive drop.
    h, g = solver.moments(designs, residual, damping=damping, relative=True)
    a = solver.solve(h.mean(0), g)
    b = solver.solve(h, g)
    raw = solver.reference(h, g)
    ball = solver.reference(h, g, "ball")
    # QR-based least squares for a matched, unregularized pooled control.
    ols = np.linalg.lstsq(
        np.concatenate(designs), np.concatenate(residual), rcond=1.0e-8
    )[0]
    steps = {
        "naive": np.zeros_like(raw),
        "clean": np.linalg.solve(h[0], g[0]),
        "ols": ols,
        "mean": raw,
        "ball": ball,
        "hull": a.delta,
        "joint": b.delta,
    }
    delta = {m: (w[keep] + v).astype("f") for m, v in steps.items()}
    record = {
        "keep": keep.tolist(),
        "hull": a.audit(),
        "joint": b.audit(),
        "nominal_gain": {m: solver.gains(h, g, d).tolist() for m, d in steps.items()},
        "float32_gain": {
            m: solver.gains(h, g, d.astype("d") - w[keep]).tolist()
            for m, d in delta.items()
        },
    }
    if record["joint"]["status"] == "accepted":
        others = max(min(v) for v in record["nominal_gain"].values())
        if others > b.upper + 1.0e-8 or min(record["float32_gain"]["joint"]) < -1.0e-7:
            raise ValueError("Invalid primal bound or rounded update")
    return keep, delta, record


def measurement(x, w, keep, weights):
    x = np.asarray(x, "d")
    old = x @ np.asarray(w, "d")
    kept = x[:, keep]
    err = {}
    for name, m in weights.items():
        diff = old - kept @ m
        err[name] = float(np.sum(diff * diff))
    if not np.isfinite(list(err.values())).all() or err["naive"] <= 1.0e-15:
        raise ValueError("Degenerate compression error")
    return {m: v / err["naive"] for m, v in err.items()}
