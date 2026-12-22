"""Synthetic corpus, the fixed convolution map and the metrics built from it.

Everything here is computed once from noise. The only exception is `real_rows`, the
reference arm B12, which uses the 35 development tasks.
"""

from .settings import CACHE, FLOOR, LENGTH, SEED  # sets the thread limits first

from itertools import combinations

import numpy as np
from numba import njit
from scipy.linalg import eigh

from experiments.operator_routes.common import series

GROUPS, PER_GROUP, LEVELS = 28, 60, 8
DILATIONS = np.array((1, 2, 4, 8, 16, 28))
TRIPLES = np.array(list(combinations(range(9), 3)))
QUANTILES = np.sort((np.arange(1, LEVELS + 1) * 0.6180339887) % 1)


def corpus(exponent=None):
    """28 x 60 z-scored series with amplitude f^-u; u ~ U(0, 2.5) per group unless given."""
    rng = np.random.default_rng(SEED)
    f = np.arange(1, LENGTH // 2 + 1)
    phase = 2 * np.pi * np.outer(f, np.arange(LENGTH)) / LENGTH
    groups = []
    for _ in range(GROUPS):
        drawn = rng.uniform(0, 2.5)
        amplitude = f ** -(drawn if exponent is None else float(exponent))
        own = rng.standard_normal((2, PER_GROUP, len(f)))
        template = rng.standard_normal((2, 1, len(f)))
        a, b = (own + template) * amplitude
        groups.append(zscore(a @ np.cos(phase) + b @ np.sin(phase)))
    return np.stack(groups)


def zscore(x):
    x = x - x.mean(-1, keepdims=True)
    return (x / (x.std(-1, keepdims=True) + 1e-6)).astype("f4")


def resample(x, length=LENGTH):
    """Linear interpolation on pixel centres, x of shape (cases, time)."""
    t = x.shape[1]
    if t == length:
        return x
    at = np.clip((np.arange(length) + 0.5) * t / length - 0.5, 0, t - 1)
    low = np.minimum(at.astype(int), t - 2)
    w = (at - low).astype("f4")
    return x[:, low] * (1 - w) + x[:, low + 1] * w


@njit(cache=True)
def convolve(x, dilation, triples):
    """Outputs of the 84 kernels (six weights -1, three weights 2), zero padding 4d."""
    n, t = x.shape
    out = np.empty((n, len(triples), t), np.float32)
    shifted = np.zeros((9, t), np.float32)
    for i in range(n):
        shifted[:] = 0
        for j in range(9):
            move = (j - 4) * dilation
            for s in range(max(0, -move), min(t, t - move)):
                shifted[j, s] = x[i, s + move]
        total = np.zeros(t, np.float32)
        for j in range(9):
            total += shifted[j]
        for k in range(len(triples)):
            a, b, c = triples[k]
            out[i, k] = 3 * (shifted[a] + shifted[b] + shifted[c]) - total
    return out


@njit(cache=True)
def shares(c, thresholds):
    """Share of time points above each threshold: (cases, kernels, levels)."""
    n, kernels, t = c.shape
    levels = thresholds.shape[1]
    out = np.empty((n, kernels, levels), np.float32)
    for i in range(n):
        for k in range(kernels):
            for q in range(levels):
                bound, count = thresholds[k, q], 0
                for s in range(t):
                    count += c[i, k, s] > bound
                out[i, k, q] = count / t
    return out


def feature_map(x, thresholds, chunk=256):
    """4,032 features, ordered dilation, kernel, level."""
    blocks = []
    for start in range(0, len(x), chunk):
        part = x[start:start + chunk]
        blocks.append(np.concatenate(
            [shares(convolve(part, d, TRIPLES), th).reshape(len(part), -1)
             for d, th in zip(DILATIONS, thresholds)], 1))
    return np.concatenate(blocks)


def bins(f):
    """B7: share above the lowest threshold and shares between adjacent thresholds."""
    f = f.reshape(-1, LEVELS)
    return np.concatenate([f[:, :1], f[:, :-1] - f[:, 1:]], 1).reshape(-1, len(DILATIONS) * 84 * LEVELS)


def within_sd(f):
    """Root mean within-group variance of (groups x cases, features), floored."""
    g = f.reshape(GROUPS, PER_GROUP, -1)
    return np.sqrt(g.var(1, ddof=1).mean(0)).clip(FLOOR).astype("f4")


def group_rows(groups, s0):
    """U: centred, scaled group matrices of Frobenius norm 1, stacked and divided by sqrt(groups)."""
    rows = [(g - g.mean(0, dtype="f8")) / s0 for g in groups]
    return np.concatenate([r / np.linalg.norm(r) for r in rows]) / len(rows) ** 0.5


def spectral(u):
    """Eigenvalues e and rows w with U'U = w' w and w w' = diag(e), in double precision."""
    e, v = eigh(u @ u.T)
    return e.clip(0), v.T @ u


def damping(e, beta):
    """(I + beta U'U)^-1 = I - w' diag(damping) w."""
    return 1 / (1 / beta + e)


def metric_diagonal(e, w, beta):
    return 1 - damping(e, beta) @ w**2


def build():
    """All noise constants, cached as one file."""
    x = corpus()
    flat = x.reshape(-1, LENGTH)
    th = np.stack([np.quantile(convolve(flat, d, TRIPLES).transpose(1, 0, 2).reshape(84, -1),
                               QUANTILES, axis=1).T for d in DILATIONS]).astype("f4")
    rng = np.random.default_rng(SEED + 1)
    uniform = np.sort(rng.uniform(-1, 1, th.shape), -1).astype("f4")
    f = feature_map(flat, th)
    s0 = within_sd(f)
    out = dict(thresholds=th, uniform=uniform, s0=s0, bins_s0=within_sd(bins(f)),
               uni_s0=within_sd(feature_map(flat, uniform)))
    u = group_rows(f.reshape(GROUPS, PER_GROUP, -1), s0)
    sources = {"noise": u, "permuted": u[:, rng.permutation(u.shape[1])]}
    for name, exponent in (("white", 0), ("walk", 2)):
        g = feature_map(corpus(exponent).reshape(-1, LENGTH), th)
        sources[name] = group_rows(g.reshape(GROUPS, PER_GROUP, -1), s0)
    for name, rows in sources.items():
        out[name + "_e"], out[name + "_w"] = spectral(rows)
    np.savez(CACHE / "constants.npz", **out)


def real_rows(const):
    """B12: up to 60 training series of each development task, one group per task."""
    groups = []
    for name in series.DEV:
        x = series.load(name)[0][..., 0]
        keep = np.random.default_rng(SEED).permutation(len(x))[:PER_GROUP]
        groups.append(feature_map(zscore(resample(x[keep])), const["thresholds"]))
    return groups


def real_metric(const, without=None):
    """Spectral form of the development-task covariance, optionally leaving one task out."""
    path = CACHE / f"real_{without or 'all'}.npz"
    if not path.exists():
        groups = [g for n, g in zip(series.DEV, real_rows(const)) if n != without]
        e, w = spectral(group_rows(groups, const["s0"]))
        if without:
            return e, w
        np.savez(path, e=e, w=w)
    with np.load(path) as z:
        return z["e"], z["w"]


def constants():
    if not (CACHE / "constants.npz").exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        build()
    with np.load(CACHE / "constants.npz") as z:
        return dict(z)


if __name__ == "__main__":
    c = constants()
    print({k: v.shape for k, v in c.items()})
    print("features at the sd floor", int((c["s0"] <= FLOOR).sum()), "s0 median", float(np.median(c["s0"])))
    real_metric(c)
