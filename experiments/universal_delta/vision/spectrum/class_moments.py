"""Probe a class-sensitive prior on the already-examined MobileNetV3 operator."""

from __future__ import annotations

import numpy as np
from scipy.special import roots_hermitenorm

from ... import prior, variance
from ...common import digest, save
from ..analytic import controls
from . import collect, operator
from . import run as study


def selectivity(mean, cov, w, b, readout):
    """Average the Hardswish derivative, then form standardized class tilts."""
    z, v = roots_hermitenorm(160)
    offset = mean @ w + b
    std = np.sqrt(np.sum(w * (cov @ w), axis=0).clip(0.0))
    u = offset[:, None] + std[:, None] * z
    derivative = np.where(u <= -3, 0.0, np.where(u >= 3, 1.0, 0.5 + u / 3))
    scale = derivative @ (v / np.sqrt(2 * np.pi))
    jac = w @ (scale[:, None] * (readout - readout.mean(1, keepdims=True)))
    changes = cov @ jac
    sd = np.sqrt(np.sum(jac * changes, axis=0).clip(1.0e-20))
    return changes / sd


def fit():
    with np.load(collect.ROOT / "calibration.npz") as z:
        p = {k: z[k].astype("d") for k in z.files if k not in ("stl", "mix")}
    W = p["hidden_w"]
    ids = prior.select(p["scale"] ** 2 * np.sum(W * W, axis=1), operator.WIDTH)
    F = p["in_weight"]
    b = p["bn_bias"]
    gain = p["scale"]
    A, proof = variance.lift(F, p["bn_var"], strength=100.0)
    u, _ = controls.fit(
        F,
        b,
        gain,
        "hardswish",
        49.0,
        W,
        mean_in=p["bn_mean"],
        var_in=p["bn_var"],
        epsilon=float(p["epsilon"]),
    )
    known = {a: v[1].astype("d") for a, v in u.items()}
    reference = known["udfc"]
    solutions = {"baseline": reference}
    for name in ("quadratic", "mean", "analytic", "linear"):
        solutions["mid_" + name] = 0.5 * (known[name] + reference)
    mean = prior.coefficients(b, gain, "hardswish", order=0).flatten()
    for level, features in (("identity", F), ("completion", A)):
        cov = prior.moment(features, b, gain, "hardswish", pooling=49.0, centered=True)
        term = np.outer(mean, mean)
        rays = selectivity(mean, cov, W, p["hidden_b"], p["class_w"])
        gram = rays @ rays.T / rays.shape[1]
        for t in (0.0, 0.5, 0.9):
            shape = prior.trace_matched(cov, gram, t)
            estimate = prior.projection(shape + term, W, ids)
            solutions[level + str(t)] = estimate
            solutions[level + str(t) + "_mid"] = 0.5 * (reference + estimate)
        for strength in (2.0, 5.0, 10.0):
            z = np.maximum(mean[:, None] + strength * rays, -0.375)
            moment = (z @ z.T) / z.shape[1]
            estimate = prior.projection(
                prior.trace_matched(cov + term, moment, 0.5), W, ids
            )
            solutions[level + "_tilt" + str(strength)] = estimate
    return (
        {k: v.astype("f") for k, v in p.items()},
        ids,
        {k: q.astype("f") for k, q in solutions.items()},
        proof,
    )


def main():
    p, keep, solutions, proof = fit()
    with np.load(collect.ROOT / "validation.npz") as z:
        x, y = z["z"], z["y"]
    teacher = operator.head(p, x, p["hidden_w"])
    values = {}
    for k, m in solutions.items():
        v = study.logit_measure(p, x, y, keep, m, teacher)
        scores = {
            "top1": float(100 * v[:, 0].mean()),
            "agreement": float(100 * v[:, 1].mean()),
            "mse": float(v[:, 2].mean()),
        }
        values[k] = scores
        print(k, *[round(i, 5) for i in scores.values()], flush=True)
    save(
        collect.REPORT / "class_moments.json",
        {
            "scope": "Exploratory weight-only controls on previously read test outcomes. Fixed mask and half averaging coefficient. No confirmation claim.",
            "code": digest(__file__),
            "audit": proof,
            "data": values,
        },
        once=True,
    )


if __name__ == "__main__":
    main()
