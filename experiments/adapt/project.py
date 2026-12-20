"""Fold geometry in decoder space by quadrature and paired-edge projection.

No image, activation dump, detection score or per-checkpoint fit is required.
Synthetic priors and validation regimes are specified in reports/adapt/project.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import onnx
from scipy.special import expit, softmax

from experiments.l4 import anchors, distance, distribution, exponential
from experiments.l4.convert import transform
from experiments.l4.recipes import recipe
from experiments.l4.registry import ADAPTERS, FILES

K = np.arange(16, dtype="d")
NODES, WEIGHTS = np.polynomial.legendre.leggauss(12)


def _rule(theta):
    t = np.asarray(theta, dtype="d")
    if t.shape != (3, 5) or not np.isfinite(t).all() or (t[:, 4] <= -1).any():
        raise ValueError("Expected a finite 3 by 5 operator with positive score slopes")
    return t


def _solve(x, objective, w, init):
    """Nonlinear least squares on a deterministic product quadrature.

    The old tangent is included as iteration zero. Accept only a decrease in
    integrated squared error. Optimize all axes, levels and anchors together.
    """
    xt = x.T
    a = init.copy()
    r, _ = objective(x @ a)
    loss = (w * r**2).sum(0)
    for _ in range(7):
        r, j = objective(x @ a)
        h = np.einsum("ij,ik,il->jkl", w * j * j, x, x)
        rhs = (xt @ (w * r * j)).T
        step = np.linalg.solve(h + 1.0e-10 * np.eye(x.shape[1]), rhs[:, :, None])[
            :, :, 0
        ].T
        for frac in (1.0, 0.25):
            b = a - frac * step
            rb, _ = objective(x @ b)
            value = (w * rb**2).sum(0)
            good = value < loss
            a[:, good] = b[:, good]
            loss[good] = value[good]
            if good.all():
                break
    return a


def _anchor_projection(q, u):
    """Fit center slope, cross term, intercept, then size slope and intercept."""
    q, u = np.broadcast_arrays(np.atleast_1d(q), np.atleast_1d(u))
    q, u = q.ravel(), u.ravel()
    if np.any(np.abs(q) >= 1) or np.any(np.exp(0.5 * u) >= 2):
        raise ValueError("Outside the anchor reference support")
    c = np.repeat(NODES * 1.4, 12)
    w = np.tile(NODES * 1.1, 12)
    area = np.outer(WEIGHTS, WEIGHTS).ravel()
    size = (2 * expit(w)) ** 2
    features = np.column_stack((c, w, np.ones_like(c)))
    target = 2 * expit(c[:, None]) + size[:, None] * q

    def center(a):
        p = expit(a)
        return 2 * p - target, 2 * p * (1 - p)

    slope = 1 / (1 - q * q)
    init = np.vstack((slope, 2 * q * slope, np.log1p(q) - np.log1p(-q)))
    center_fit = _solve(features, center, (area / size.clip(0.25) ** 2)[:, None], init)
    wt = NODES * 1.1
    log_target = 2 * np.log(expit(wt[:, None])) + u

    def width(a):
        p = expit(a)
        return 2 * np.log(p.clip(1.0e-18)) - log_target, 2 * (1 - p)

    f = np.exp(0.5 * u)
    width_fit = _solve(
        np.column_stack((wt, np.ones_like(wt))),
        width,
        WEIGHTS[:, None],
        np.vstack([1 / (2 - f), np.log(f / (2 - f))]),
    )
    return center_fit, width_fit


@lru_cache(maxsize=512)
def _anchor_map(key, raw):
    t = np.frombuffer(raw, "d").reshape(3, 5)
    gain, bias, cross = anchors.tangent(t, key)
    q = (
        t[:, None, :2]
        * anchors.anchors_for(key).astype("d")
        / anchors.SCALE[:, None, None]
    )
    c, w = _anchor_projection(q, t[:, None, 2:4])
    gain[:, :, :2], cross, bias[:, :, :2] = c.reshape(3, *q.shape)
    gain[:, :, 2:4], bias[:, :, 2:4] = w.reshape(2, *q.shape)
    return gain, bias, cross


def _dfl_prior(rng, n):
    """Variable-width synthetic log-probability profiles, not network activations."""
    midpoint = np.exp(rng.uniform(np.log(0.6), np.log(12), size=(n, 1)))
    frac = rng.uniform(-0.55, 0.55, size=(n, 1))
    mu = (midpoint * np.column_stack((1 + frac, 1 - frac))).clip(0.15, 14.85)
    sigma = np.exp(rng.uniform(np.log(0.35), np.log(2.25), size=(n, 2)))
    power = rng.choice([1.0, 2.0], size=(n, 2))
    z = (
        -(np.abs((K - mu[:, :, None]) / sigma[:, :, None]) ** power[:, :, None])
        / power[:, :, None]
    )
    z = z.clip(-16, 0) + rng.normal(0, 0.13, z.shape)
    return z


@lru_cache(maxsize=1)
def _basis():
    """Project the ideal displacement onto an existing pair of DFL readouts.

    For z=(left logits, right logits) regress g^T(M z + b)/(left+right)
    against one. Here g=softmax(z_left)*(bins-left). Apply the same solution
    with exchanged inputs to the opposite edge. Row sums vanish in each
    block, hence uniform logit shifts cannot steer the output.
    """
    z = _dfl_prior(np.random.default_rng(730301), 8192)
    p = softmax(z, axis=2)
    means = p @ K
    grad = p[:, 0] * (K - means[:, :1]) / means.sum(1, keepdims=True).clip(0.5)
    z = z - z.mean(2, keepdims=True)
    feats = np.column_stack(
        ((grad[:, :, None] * z.reshape(-1, 1, 32)).reshape(len(z), -1), grad)
    )
    # Penalize broad mixing of unrelated bins and rely on a weak bias penalty.
    dist = np.abs(K[:, None] - K[None, :])
    reg = np.r_[np.tile(1.0 + dist**2, (1, 2)).ravel() * 0.00012, np.full(16, 0.00001)]
    gram = feats.T @ feats / len(z)
    coef = np.linalg.solve(gram + np.diag(reg), feats.mean(0))
    blocks = coef[:-16].reshape(16, 2, 16)
    blocks -= blocks.mean(2, keepdims=True)
    return blocks[:, 0], blocks[:, 1], coef[-16:]


def _dfl_transform(level):
    a, b, bias = _basis()
    shift = level[:2]
    half = np.expm1(level[2:4]) * 0.5
    gains = np.r_[half - shift, half + shift]
    mat = np.eye(64)
    for side, gain in enumerate(gains):
        rows = slice(side * 16, (side + 1) * 16)
        other = (side + 2) % 4
        mat[rows, rows] += gain * a
        mat[rows, other * 16 : (other + 1) * 16] += gain * b
    return mat, (gains[:, None] * bias).ravel()


@lru_cache(maxsize=512)
def _dfl_map(raw):
    t = np.frombuffer(raw, "d").reshape(3, 5)
    return tuple(_dfl_transform(row) for row in t)


@lru_cache(maxsize=2)
def _exp_projection(key):
    """Project unit relative shift onto the available exponential-head rows."""
    if key == "retina50":
        r = NODES * 0.7
        x = np.column_stack([np.ones_like(r), r])
    elif key == "yunet":
        r = 0.5 * np.log(8) * (NODES + 1)
        x = np.ones((len(r), 1))
    else:
        raise KeyError(key)
    basis = x / np.exp(r[:, None])
    a = np.linalg.solve(basis.T @ (WEIGHTS[:, None] * basis), basis.T @ WEIGHTS)
    return (a[0], a[1]) if key == "retina50" else (a[0], 0.0)


def make_ops(m, key, theta):
    """Existing layer names, row offsets, matrices and biases for l4.convert.transform."""
    t = _rule(theta)
    module = ADAPTERS[key]
    if module is distance:
        return recipe(m, key, t)
    if module is exponential:
        a, b = _exp_projection(key)
        u = t.copy()
        u[:, :2] *= a if key == "retina50" else 0.5 * a
        ops = recipe(m, key, u)
        if key == "retina50":
            for i, (dx, dy, *_) in enumerate(t):
                for name in m.graph.node[196 + 10 * i].input[1:]:
                    mat = ops[name][0]["matrix"]
                    for j in (0, 4):
                        mat[j][j + 2] = 2 * dx * b
                        mat[j + 1][j + 3] = 2 * dy * b
        return ops
    ops = recipe(m, key, t)
    if module is anchors:
        gain, bias, cross = _anchor_map(key, t.tobytes())
        params = {v.name: v for v in m.graph.initializer}
        for level in range(3):
            for layer, start, anchor, scale in anchors._branches(
                key, params, f"model.{anchors.HEAD[key]}", level
            ):
                mat = np.diag(gain[level, anchor])
                mat[0, 2], mat[1, 3] = cross[level, anchor] * scale[2:4] / scale[:2]
                for suffix in ["weight", "bias"]:
                    section = next(
                        v for v in ops[layer + "." + suffix] if v["start"] == start
                    )
                    section["matrix"] = mat.tolist()
                    if suffix == "bias":
                        section["add"] = (bias[level, anchor] / scale).tolist()
    elif module is distribution:
        prefix = distribution.ASSETS[key][2]
        for i, (mat, bias) in enumerate(_dfl_map(t.tobytes())):
            for suffix in ["weight", "bias"]:
                ops[f"{prefix}.cv2.{i}.2.{suffix}"] = [
                    {
                        "start": 0,
                        "matrix": mat.tolist(),
                        "add": (np.zeros(64) if suffix == "weight" else bias).tolist(),
                    }
                ]
    else:
        raise KeyError(key)
    return ops


def compile_model(key, theta, dest):
    dest = Path(dest)
    if dest.resolve() in {p.resolve() for p in FILES.values()}:
        raise ValueError("Refuse to overwrite an original model")
    m = onnx.load(FILES[key], load_external_data=False)
    transform(m, make_ops(m, key, theta))
    onnx.checker.check_model(m)
    dest.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, dest)
    return dest


def replay(key, cache, theta):
    """Recompute new head responses from a preexisting, sparse raw logit cache."""
    t = _rule(theta)
    module = ADAPTERS[key]
    if module is distance or not t[:, :4].any() or not len(cache):
        return module.replay(key, cache, t)
    a = np.asarray(cache, dtype="f")
    lvl = a[:, 0].astype(int)
    if module is anchors:
        gain, bias, cross = _anchor_map(key, t.tobytes())
        ids = a[:, 1].astype(int)
        z = a[:, 7:]
        data = a.copy()
        u = z[:, :5] * gain[lvl, ids] + bias[lvl, ids]
        u[:, :2] += cross[lvl, ids] * z[:, 2:4]
        data[:, 7:12] = u
        return module.replay(key, data, np.zeros((3, 5)))
    scores = np.zeros_like(t)
    scores[:, 4] = t[:, 4]
    if module is exponential:
        coef, slope = _exp_projection(key)
        data = a.copy()
        fac = 0.2 if key == "retina50" else 1.0
        data[:, 5:7] += (
            t[lvl, :2]
            * (coef + slope * fac * a[:, 7:9])
            / (0.1 if key == "retina50" else 1.0)
        )
        data[:, 7:9] += t[lvl, 2:4] / fac
    elif module is distribution:
        if a.shape[1] != 71:
            raise ValueError("DFL requires raw bin logits when geometry is nonzero")
        data = a.copy()
        for i, (mat, bias) in enumerate(_dfl_map(t.tobytes())):
            idx = np.flatnonzero(a[:, 5] == i)
            if not len(idx):
                continue
            raw = a[idx, 7:].astype("d")
            new = (raw @ mat.T + bias).reshape(-1, 4, 16)
            change = (
                softmax(new, axis=2) - softmax(raw.reshape(-1, 4, 16), axis=2)
            ) @ K
            diff = change * a[idx, 6:7]
            data[idx, :2] -= diff[:, :2]
            data[idx, 2:4] += diff[:, :2] + diff[:, 2:]
    else:
        raise KeyError(key)
    return module.replay(key, data, scores)
