"""Signed, regularized translation learned directly against the IoU boundary."""

import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .center import choose, project, scale
from .dataset import LOCAL, OUT
from .head import fold, layout, load_graph
from .learn import channels
from .margin import crossing


def fit(d, a, use):
    base = d[:, 2 + 4 * a : 6 + 4 * a]
    target = base + d[:, 31:35]
    extent = (base[:, :2] + base[:, 2:] + d[:, 40:41]).mean(1, keepdims=True).clip(0.5)
    w = (0.35 + expit(d[:, a : a + 1])) / len(d)
    z = d[:, use]
    mean = z.mean(0)
    std = z.std(0).clip(0.2)
    phi = np.column_stack([(z - mean) / std, np.ones(len(d))])

    def objective(flat):
        motion = phi @ flat.reshape(-1, 2)
        delta = np.column_stack([-motion, motion])
        hit, grad = crossing(delta, base, target, d[:, 40:41])
        loss = w * (2 * (motion / extent) ** 2).sum(1, keepdims=True) - w * hit
        grad_motion = grad[:, 2:] - grad[:, :2]
        derivative = phi.T @ (w * (4 * motion / extent**2 - grad_motion))
        return float(loss.sum() + 0.02 * flat @ flat), derivative.ravel() + 0.04 * flat

    zeros = np.zeros(phi.shape[1] * 2)
    optimum = minimize(
        objective, zeros, method="L-BFGS-B", jac=True, options={"maxiter": 60, "ftol": 1e-10}
    )
    if not np.isfinite(optimum.fun) or optimum.fun > objective(zeros)[0]:
        raise ValueError(optimum.message)
    coef = np.zeros((31, 2))
    intercept = optimum.x[-2:]
    coef[use] = optimum.x[:-2].reshape(-1, 2) / std[:, None]
    coef[-1] = intercept - mean @ coef[use]
    return coef, intercept


def train(key, samples, variant):
    heads, _ = layout(load_graph(key))
    blocks = {}
    for group in dict.fromkeys(heads):
        op = np.zeros((31, 10))
        bias = np.zeros_like(op)
        keep = np.isin(samples[:, 35], [i for i, h in enumerate(heads) if h == group])
        for a in (0, 1):
            r = samples[
                keep
                & (samples[:, 36] == a)
                & (samples[:, 39] > 0)
                & (samples[:, 38] > 0)
                & (samples[:, 37] > 0.25)
                & (samples[:, 41] >= 10)
            ]
            if len(r) < 120:
                continue
            use = {"bias": [], "logits": [0, 1]}.get(variant, channels(variant, a))
            coef, intercept = fit(r.astype("d"), a, use)
            start = 2 + 4 * a
            op[:, start : start + 4] = np.column_stack([-coef, coef])
            bias[-1, start : start + 4] = np.r_[-intercept, intercept]
        blocks[group] = np.stack([op, bias]).astype("f")
    return np.stack([blocks[h] for h in heads], axis=1)


def run(key):
    data = np.load(LOCAL / f"{key}_extended.npy")
    op, mean = train(key, data, "full")
    best, grid = choose(key, op)
    x, y = best["x"], best["y"]
    print(key, "operator", best, flush=True)
    const, _ = train(key, data, "bias")
    simple, control = choose(key, const)
    print(key, "constant", simple, flush=True)
    arms = {
        "original": scale(op, 0, 0),
        "selected": scale(op, x, y),
        "bias": scale(const, x, y),
        "tuned_bias": scale(const, simple["x"], simple["y"]),
        "mean_only": scale(mean, x, y),
        "local_only": scale(op - mean, x, y),
        "horizontal": scale(op, x, 0),
        "vertical": scale(op, 0, y),
        "unit": scale(op, 1, 1),
        "ridge": scale(project(key, data, "unrestricted"), x, y),
    }
    for variant in ("own", "without_landmarks", "logits"):
        arm, _ = train(key, data, variant)
        arms[variant] = scale(arm, x, y)
    with np.load(LOCAL / f"{key}_center_maps.npz") as other:
        arms["prior_free"] = other["unrestricted"]
        arms["prior_bias"] = other["bias"]
    np.savez(LOCAL / f"{key}_directional_maps.npz", **arms)
    (LOCAL / f"{key}_directional.onnx").write_bytes(fold(key, arms["selected"]).SerializeToString())
    (OUT / f"{key}_directional_selection.json").write_text(
        json.dumps(
            {"selection": best, "grid": grid, "tuned_bias": simple, "bias_grid": control}, indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    import sys

    for key in sys.argv[1:]:
        run(key)
