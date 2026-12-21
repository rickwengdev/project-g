"""Exploratory pretraining-only channel retention with normalized class directions."""

from __future__ import annotations

import numpy as np

from ... import prior
from ...common import digest, save
from ..analytic import controls
from . import class_moments as cm
from . import collect
from . import run as study


def fair_channels(importance, n):
    # Maximize the sum of the logs of per-class retained importance.
    # Diminishing gains penalize choosing many redundant specialist channels.
    coverage = np.sum(importance, axis=0)
    proportional = importance / coverage.clip(1.0e-20)
    total = np.full(len(coverage), 0.001, dtype="d")
    chosen = np.zeros(len(importance), bool)
    for _ in range(n):
        utility = np.log1p(proportional / total).sum(1)
        best = np.argmax(np.where(chosen, -np.inf, utility))
        chosen[best] = True
        total += proportional[best]
    return np.flatnonzero(chosen)


def fit():
    with np.load(collect.ROOT / "calibration.npz") as z:
        p = {k: z[k].astype("d") for k in z.files if k not in ("stl", "mix")}
    W = p["hidden_w"]
    F = p["in_weight"]
    b = p["bn_bias"]
    gain = p["scale"]
    scale = gain / np.sqrt(p["bn_var"] + p["epsilon"])
    bias = b - scale * p["bn_mean"]
    mean = prior.coefficients(b, gain, "hardswish", order=0).flatten()
    cov = prior.moment(F, b, gain, "hardswish", pooling=49.0, centered=True)
    delta = cm.selectivity(mean, cov, W, p["hidden_b"], p["class_w"])
    gram = delta @ delta.T / delta.shape[1]
    moment = prior.trace_matched(cov, gram, 0.9) + np.outer(mean, mean)
    proj = p["class_w"] - p["class_w"].mean(1, keepdims=True)
    classes = W @ proj
    grad = classes**2 * gain[:, None] ** 2
    norm = np.sum(W**2, axis=1)
    proxy = grad / grad.sum(0).clip(1.0e-10)
    prior_cost = gain**2 * norm
    masks = {
        "gamma": prior.select(prior_cost, 480),
        "mass": prior.select(grad.sum(1), 480),
        "total": prior.select(proxy.sum(1), 480),
        "physical": prior.select((classes**2).sum(1) * scale**2, 480),
        "fair": fair_channels(grad, 480),
        "fair_physical": fair_channels(classes**2 * scale[:, None] ** 2, 480),
        "selective": prior.select(np.diag(gram) * norm, 480),
        "obs": prior.eliminate(moment, W, 480),
        "balanced": prior.select(
            (prior_cost / np.mean(prior_cost)) * (proxy.sum(1) / np.mean(proxy.sum(1))),
            480,
        ),
    }
    result = {}
    for k, ix in masks.items():
        reference = controls.apply_map(controls.udfc_map(F, scale, bias, ix), W, ix)
        other = prior.projection(moment, W, ix)
        result[k] = {
            a: (ix, t.astype("f"))
            for a, t in [
                ("naive", W[ix]),
                ("udfc", reference),
                ("semantic", other),
                ("average", 0.5 * (other + reference)),
            ]
        }
    return {k: q.astype("f") for k, q in p.items()}, result


def main():
    p, masks = fit()
    with np.load(collect.ROOT / "validation.npz") as z:
        x, y = z["z"], z["y"]
    teacher = cm.operator.head(p, x, p["hidden_w"])
    out = {}
    for key, choices in masks.items():
        rows = {}
        for name, (ix, w) in choices.items():
            v = study.logit_measure(p, x, y, ix, w, teacher)
            rows[name] = {
                "top1": float(100 * v[:, 0].mean()),
                "agreement": float(100 * v[:, 1].mean()),
                "mse": float(v[:, 2].mean()),
            }
        out[key] = rows
        print(key, [round(d["top1"], 3) for d in rows.values()], flush=True)
    save(
        collect.REPORT / "balancing.json",
        {
            "code": digest(__file__),
            "scores": out,
            "scope": "Both earlier class-direction probes and UDFC comparison were examined on the same images. Exploratory only; percentages are top-1, not a claim of better accuracy than the unpruned release.",
        },
        once=True,
    )


if __name__ == "__main__":
    main()
