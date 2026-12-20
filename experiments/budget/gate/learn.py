"""Conditional and matched-pair quality regression on fit-only NMS survivors."""

import numpy as np
from scipy.special import expit, logit

from .replay import PANELS, ROOT


def samples():
    rows = []
    for d in PANELS:
        with np.load(ROOT / f"{d}_examples.npz") as f:
            rows.append([f[k] for k in ("x", "g", "s", "y")])
    domain = np.repeat(np.arange(2), [len(a[1]) for a in rows])
    x, g, s, y = (np.concatenate(v) for v in zip(*rows, strict=True))
    return x, g, s, y, domain


def fit(x, g, s, y, domain, method, keep_class=False):
    # Learn within-score differences. Avoid treating confidence itself as a
    # quality cue or confusing nominally equal scores from distinct domains.
    bins = domain * 100 + np.floor((s + 3) * 5).astype(int)
    design = np.zeros((len(y), 9, 19))
    maps = np.zeros((9, 19, 19))
    for a in range(9):
        idx = g == a
        values = x[idx]
        mu = values.mean(0)
        sd = np.maximum(values.std(0), 0.1)
        sd[5::6] = np.maximum(values.std(0)[5::6], 0.01)
        mat = np.diag(1 / sd)
        mat[-1, :] = -mu / sd
        mat[-1, -1] = 1
        if not keep_class:
            mat[:, 5::6] = 0
        mat[:, a % 3 * 6 + 4] = 0
        maps[a] = mat
        design[idx, a] = values @ mat
    design = design.reshape(len(y), -1)
    rng = np.random.default_rng(50822)
    if method == "pair":
        pairs = []
        for k in np.unique(bins):
            pos = np.flatnonzero((bins == k) & (y == 1))
            neg = np.flatnonzero((bins == k) & (y == 0))
            if not len(pos) or not len(neg):
                continue
            n = 2 * min(len(pos), len(neg))
            pairs.append(np.column_stack((rng.choice(pos, n), rng.choice(neg, n))))
        i, j = np.vstack(pairs).T
        A = design[i] - design[j]
        b = np.ones(len(i))
        offset = np.zeros(len(i))
        d = domain[i]
        weights = 1 + 0.5 * expit(s[i])
    else:
        freq = np.bincount(bins)
        positive = np.bincount(bins, weights=y)
        p = (positive[bins] + 0.5) / (freq[bins] + 1)
        offset = logit(p)
        A, b, d = design, y, domain
        weights = 1 + 2 * expit(s) if method == "hard" else np.ones(len(y))
    weights *= np.where(d == 1, 0.35 / (d == 1).mean(), 0.65 / (d == 0).mean())
    weights /= weights.mean()
    beta = np.zeros(A.shape[1])
    ridge = 0.003 * len(weights)
    for _ in range(6):
        p = expit(A @ beta + offset)
        h = A.T @ (A * (weights * p * (1 - p))[:, None]) + ridge * np.eye(len(beta))
        beta += np.linalg.solve(h, A.T @ (weights * (b - p)) - ridge * beta)
    filt = np.einsum("aij,aj->ai", maps, beta.reshape(9, 19))
    # Center the quality correction at 75th percentile, then scale to about
    # one logit of within-score standard deviation across the full fit sample.
    q = np.einsum("ij,ij->i", x, filt[g])
    filt[:, -1] -= np.quantile(q, 0.75)
    filt /= max(np.std(q), 1e-5)
    return filt


def train():
    x, g, s, y, domain = samples()
    models = {}
    for method, c in (("pair", False), ("hard", False), ("conditional", False), ("pair", True)):
        name = method + ("_cls" if c else "")
        f = fit(x, g, s, y, domain, method, c)
        models[name] = f.astype("f")
        q = np.einsum("ij,ij->i", x, f[g])
        print(
            name,
            [(q[(y == i) & (domain == d)].mean()).round(3) for d in range(2) for i in range(2)],
            flush=True,
        )
    np.savez(ROOT / "methods.npz", **models)


if __name__ == "__main__":
    train()
