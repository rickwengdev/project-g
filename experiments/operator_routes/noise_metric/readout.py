"""Double-precision centred kernel ridge over the penalty grid, Ledoit-Wolf whitening and 1-NN distances."""

from .settings import PENALTIES  # sets the thread limits first

import numpy as np
from numba import njit
from scipy.linalg import cho_factor, eigh, solve_triangular


def ridge(k_ss, k_ts, y, classes):
    """Class scores for every penalty (relative to the mean diagonal) and leave-one-out errors."""
    k_ss, k_ts = k_ss.astype("f8"), k_ts.astype("f8")
    k_ts -= k_ts.mean(1, keepdims=True)
    n = len(y)
    target = np.eye(classes)[y]
    mean_y = target.mean(0)
    column = k_ss.mean(0)
    centred = k_ss - column - column[:, None] + column.mean()
    column -= column.mean()
    scale = np.trace(centred) / n + 1e-12
    e, v = eigh(centred, overwrite_a=True, check_finite=False, driver="evd")
    e = e.clip(0)
    projected = v.T @ (target - mean_y)
    query = (k_ts - column) @ v
    square = v**2
    scores, errors = [], []
    for penalty in PENALTIES:
        a = penalty * scale
        inverse = 1 / (e + a)
        coefficient = inverse[:, None] * projected
        scores.append(mean_y + query @ coefficient)
        slack = np.maximum(a * (square @ inverse) - 1 / n, 1e-12)
        errors.append(float((((a * (v @ coefficient)) / slack[:, None]) ** 2).mean()))
    return np.stack(scores), np.array(errors)


def accuracies(k_ss, k_ts, y, yt, classes):
    """Percent correct per penalty, then with the leave-one-out penalty; and the chosen index."""
    scores, errors = ridge(k_ss, k_ts, y, classes)
    acc = 100 * (scores.argmax(2) == yt).mean(1)
    # Relative tolerance: ties (two support cases) go to the larger penalty.
    best = int(np.flatnonzero(errors <= errors.min() * (1 + 1e-9))[-1])
    return np.append(acc, acc[best]), best


def grams(x, z, centre=0.0, scale=1.0, block=2048):
    """Kernels x x' and z x' of (features - centre) / scale, summed over blocks of features."""
    width = x.shape[1]
    centre, scale = (np.broadcast_to(m, width).astype("f8") for m in (centre, scale))
    ss, ts = np.zeros((len(x), len(x))), np.zeros((len(z), len(x)))
    for start in range(0, width, block):
        s = slice(start, start + block)
        a, b = ((m[:, s] - centre[s]) / scale[s] for m in (x, z))
        ss += a @ a.T
        ts += b @ a.T
    return ss, ts


def ledoit_wolf_beta(gram, features):
    """beta with (shrunk covariance)^-1 proportional to (I + beta R'R)^-1, from the Gram R R'."""
    n = len(gram)
    size = np.diag(gram)
    if size.sum() <= 1e-9:
        return 0.0
    mu = size.sum() / n / features
    norm = (gram**2).sum() / n**2
    distance = norm / features - mu**2
    noise = ((size**2).mean() - norm) / n / features
    shrink = min(max(noise, 0), distance) / distance if distance > 0 else 1.0
    return (1 - shrink) / (max(shrink, 1e-8) * mu * n)


def whitened(x, z, residual_of):
    """Kernels x M x' and z M x' with M = (I + beta R'R)^-1, R = residual_of(x), Ledoit-Wolf beta.

    The square root of M is applied to the features, because x x' - x R'(...)R x' cancels badly.
    """
    r = residual_of(x)
    n, p = r.shape
    inner = r @ r.T
    beta = ledoit_wolf_beta(inner, p)
    if beta == 0:
        return x @ x.T, z @ x.T
    if n > p:
        chol = cho_factor(np.eye(p) + beta * (r.T @ r), lower=True)[0]
        a, b = (solve_triangular(chol, m.T, lower=True).T for m in (x, z))
    else:
        e, v = eigh(inner, driver="evd")
        e = e.clip(0)
        root = np.sqrt(1 + beta * e)
        side = v.T @ r
        shrink = beta / (root * (1 + root))  # (1 - 1 / root) / e without dividing by e
        a, b = (m - ((m @ side.T) * shrink) @ side for m in (x, z))
    return a @ a.T, b @ a.T


def class_residual(y):
    """Subtract class means; single cases of a class give zero rows."""
    order = np.eye(y.max() + 1)[y]
    share = order / np.maximum(order.sum(0), 1)
    return lambda x: x - order @ (share.T @ x)


def pool_residual(x):
    return x - x.mean(0)


@njit(cache=True)
def dtw(a, b, window):
    """Squared dynamic time warping distances, (n, time, channels) against (m, time, channels)."""
    n, t, channels = a.shape
    out = np.empty((n, len(b)), np.float32)
    for i in range(n):
        for j in range(len(b)):
            before = np.full(t + 1, np.inf, np.float32)
            before[0] = 0
            for r in range(t):
                now = np.full(t + 1, np.inf, np.float32)
                for s in range(max(0, r - window), min(t, r + window + 1)):
                    cost = np.float32(0)
                    for c in range(channels):
                        cost += (a[i, r, c] - b[j, s, c]) ** 2
                    now[s + 1] = cost + min(before[s], before[s + 1], now[s])
                before = now
            out[i, j] = before[t]
    return out


def euclidean(a, b):
    """Squared distances between flattened cases."""
    a, b = (m.reshape(len(m), -1).astype("f8") for m in (a, b))
    return ((a**2).sum(1)[:, None] + (b**2).sum(1) - 2 * a @ b.T).clip(0)


def rbf(d_ss, d_ts, y, yt, classes):
    """B17: bandwidth and penalty by leave-one-out inside the support set."""
    off = np.sqrt(d_ss[~np.eye(len(y), dtype=bool)])
    middle = np.median(off[off > 0]) if (off > 0).any() else 1.0
    best = None
    for factor in (0.25, 0.5, 1, 2, 4):
        g = (factor / middle) ** 2
        scores, errors = ridge(np.exp(-g * d_ss), np.exp(-g * d_ts), y, classes)
        k = int(errors.argmin())
        if best is None or errors[k] < best[0]:
            best = errors[k], 100 * (scores[k].argmax(1) == yt).mean(), PENALTIES[k]
    return best[1], best[2]
