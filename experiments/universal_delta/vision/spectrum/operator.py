"""Equal-size channel replacement, holding activation selection and recovery apart."""

from __future__ import annotations

import numpy as np

from ... import prior, solver

WIDTH = 480
COUNT = 768


def distribution(parameters, pooling=49.0):
    p = parameters
    return prior.moment(
        p["in_weight"], p["bn_bias"], p["scale"], "hardswish", pooling=pooling
    )


def gram(values):
    v = values.astype("d").reshape(-1, values.shape[-1])
    return v.T @ v / len(v)


def masks(x, p, energy, pooled, local):
    out = p["hidden_w"].astype("d")
    norm = np.sum(out * out, axis=1)
    original = gram(x[0])
    combined = prior.trace_matched(energy, pooled, 0.5)
    return {
        "energy": prior.select(norm * original.diagonal(), WIDTH),
        "random": np.sort(
            np.random.default_rng(31107).choice(len(out), WIDTH, replace=False)
        ),
        "outgoing": prior.select(norm, WIDTH),
        "gamma": prior.select(norm * p["scale"] ** 2, WIDTH),
        "per_token": prior.select(norm * local.diagonal(), WIDTH),
        "prior_energy": prior.select(norm * pooled.diagonal(), WIDTH),
        "mix_energy": prior.select(norm * combined.diagonal(), WIDTH),
        "obs": prior.eliminate(energy, out, WIDTH),
        "prior_obs": prior.eliminate(pooled, out, WIDTH),
        "mix_obs": prior.eliminate(combined, out, WIDTH),
    }


def head(p, x, w):
    z = x @ w + p["hidden_b"]
    return prior.activation(z, "hardswish") @ p["class_w"] + p["class_b"]


def quadratic(mat, w, ids):
    drop = np.setdiff1d(np.arange(len(w)), ids)
    expected = np.sum(w[drop] * (mat[np.ix_(drop, drop)] @ w[drop]))
    h = mat[np.ix_(ids, ids)]
    h.flat[:: len(h) + 1] += 0.001 * np.trace(h) / len(h)
    g = mat[np.ix_(ids, drop)] @ w[drop]
    return h / expected, g / expected


def corrections(p, energy, pool, local, ids):
    w = p["hidden_w"].astype("d")
    half = prior.trace_matched(energy, pool, 0.5)
    h, g = map(
        np.stack, zip(*(quadratic(m, w, ids) for m in (energy, pool)), strict=True)
    )
    robust = solver.solve(h, g)

    def estimate(m, reg=0.001):
        return prior.projection(m, w, ids, ridge=reg)

    result = {
        "naive": w[ids],
        "ols": estimate(energy, 1.0e-10),
        "ridge": estimate(energy),
        "ridge10": estimate(energy, 0.1),
        "ridge100": estimate(energy, 1.0),
        "gaussian": estimate(local),
        "pooled_gaussian": estimate(pool),
        "diag_blend": estimate(
            prior.trace_matched(energy, np.diag(pool.diagonal()), 0.5)
        ),
        "uncentered_blend": estimate(prior.trace_matched(energy, local, 0.5)),
        "blend": estimate(half),
        "mean": w[ids] + solver.reference(h, g),
        "joint": w[ids] + robust.delta,
    }
    return {a: y.astype("f") for a, y in result.items()}, robust.audit()


def check(p, views, ids, choices):
    ref = head(p, views, p["hidden_w"])
    selected = views[:, :, ids]
    losses = {}
    for a, v in choices.items():
        error = head(p, selected, v) - ref
        t = error - error.mean(2, keepdims=True)
        losses[a] = np.mean(t.astype("d") ** 2, axis=(1, 2))
    return {a: (x / losses["naive"].clip(1.0e-20)).tolist() for a, x in losses.items()}


def pick(p, x, ids, choices):
    selection = check(p, x[:, COUNT:896], ids, choices)
    k = min(selection, key=lambda a: max(selection[a]))
    audit = check(p, x[:, 896:], ids, {"naive": choices["naive"], k: choices[k]})
    chosen = k if max(audit[k]) < 1.0 - 1.0e-7 else "naive"
    return chosen, {
        "proposed": k,
        "applied": chosen,
        "selection": selection,
        "witness": audit,
    }
