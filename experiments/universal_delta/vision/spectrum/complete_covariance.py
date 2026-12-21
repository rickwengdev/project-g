"""Exploratory activation recovery with a log-determinant covariance prior."""

from __future__ import annotations

import numpy as np

from ... import prior, variance
from ...common import digest, read, save
from . import collect
from . import operator as op
from . import run as study


def fit():
    path = collect.ROOT / "calibration.npz"
    # Only pretrained model tensors, no STL10 or other image responses.
    with np.load(path) as z:
        p = {k: z[k] for k in z.files if k not in ("stl", "mix")}
    W = p["hidden_w"].astype("d")
    F = p["in_weight"].astype("d")
    v = p["bn_var"].astype("d")
    kept = prior.select(p["scale"] ** 2 * np.sum(W * W, axis=1), op.WIDTH)
    variants = {"isotropic": F}
    certificates = {}
    for level in (1.0, 10.0, 100.0, 1000.0):
        name = "variance" + str(int(level))
        variants[name], certificates[name] = variance.lift(F, v, strength=level)
        print(name, certificates[name], flush=True)
    solutions = {}
    for name, B in variants.items():
        M = prior.moment(B, p["bn_bias"], p["scale"], "hardswish", pooling=49.0)
        solutions[name] = prior.projection(M, W, kept, ridge=0.001).astype("f")
    for name, order in [("constant", 0), ("linear", 1), ("quadratic", 2), ("cubic", 3)]:
        M = prior.moment(
            F, p["bn_bias"], p["scale"], "hardswish", order=order, pooling=49.0
        )
        solutions[name] = prior.projection(M, W, kept, ridge=0.001).astype("f")
    solutions["naive"] = W[kept].astype("f")
    return p, kept, solutions, certificates


def evaluate():
    p, keep, solutions, proofs = fit()
    test = collect.ROOT / "validation.npz"
    if digest(test) != read(collect.REPORT / "features.json")["receipt"]["test"]:
        raise ValueError("Inconsistent images")
    with np.load(test) as z:
        x, y = z["z"], z["y"]
    full = op.head(p, x, p["hidden_w"])
    metrics = {}
    scores = {}
    for key, t in solutions.items():
        r = study.logit_measure(p, x, y, keep, t, full)
        metrics[key] = r[:, 0]
        scores[key] = {
            "top1": 100 * r[:, 0].mean(),
            "agreement": 100 * r[:, 1].mean(),
            "logit_mse": r[:, 2].mean(),
        }
        print(key, scores[key], flush=True)
    rng = np.random.default_rng(21456)
    for key, values in metrics.items():
        d = values - metrics["isotropic"]
        z, n = np.unique(d, return_counts=True)
        samples = rng.multinomial(len(x), n / len(x), 10000) @ z
        scores[key]["vs_isotropic_pp"] = 100 * d.mean()
        scores[key]["ci95"] = np.quantile(
            100 * samples / len(x), [0.025, 0.975]
        ).tolist()
    save(
        collect.REPORT / "covariance.json",
        {
            "projection": digest(variance.__file__),
            "audit": digest(__file__),
            "scope": "Transfer control after earlier checks on V2 MatchedFrequency. Same gamma-selected 480 channels. The analytic update only sees the checkpoint. A lower variance residual is not a task-level guarantee.",
            "certificates": proofs,
            "scores": scores,
        },
        once=True,
    )


if __name__ == "__main__":
    evaluate()
