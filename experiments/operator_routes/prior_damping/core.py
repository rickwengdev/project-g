"""The repair C = S + a Sw + lam tm(A), its cross-validation, and every comparison arm.

A layer object supplies: W (units x outputs), b, keep_count, has_positions,
features(rows), kl(outputs, rows) and calibrate(rows) -> Calibration.
"""

from . import threads  # noqa: F401  (must precede numpy)

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky, eigh, solve_triangular

from experiments.universal_delta import prior

LAMS = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
ALPHAS = (0.0, 1.0, 3.0)
RIDGE = 1e-4
FOLDS = 4
ORDER = 8
TARGET = {
    "A2": "identity", "A3": "identity", "A4": "identity", "A5": "diagonal", "A6": "linear",
    "A7": "first", "A12": "pushed", "A13": "permuted", "A14": "prior",
}
ARMS = tuple(f"A{i}" for i in range(1, 16))
SIMPLE = ("A1", "A2", "A3", "A4", "A5", "A9", "A10", "A11", "A12")


@dataclass
class Calibration:
    """Statistics of one set of inputs. Sw and view_Sw are already trace-matched to S."""

    m: np.ndarray
    S: np.ndarray
    Sw: np.ndarray | None = None
    view_m: np.ndarray | None = None
    view_S: np.ndarray | None = None
    view_Sw: np.ndarray | None = None
    targets: dict = field(default_factory=dict)


def trace_match(G, t):
    return G * (t / np.trace(G))


def covariance(X):
    m = X.mean(0)
    Xc = X - m
    return m, Xc.T @ Xc / len(X)


def hermite(mean, cov, act, order=ORDER):
    """Covariance of act(N(mean, cov)) from Hermite orders 1..order."""
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    c = prior.coefficients(mean, sd, act, order=order).astype(cov.dtype)
    out, power = np.zeros_like(corr), np.ones_like(corr)
    for j in range(1, order + 1):
        power *= corr
        out += np.outer(c[:, j], c[:, j]) * power
    return (out + out.T) / 2


def permuted(T):
    ix = np.random.default_rng(5).permutation(len(T))
    return T[np.ix_(ix, ix)]


def common_targets(S, Sw, T, first, linear):
    p = len(S)
    return {
        "identity": np.eye(p),
        "diagonal": np.diag(np.diag(S if Sw is None else S + Sw)),
        "linear": linear,
        "first": first,
        "permuted": permuted(T),
        "prior": T,
    }


class Path:
    """Repairs for B + lam A at every lam > 0 from one simultaneous diagonalisation."""

    def __init__(self, B, A, W, keep):
        Bk, Bg = normal(B, W, keep)
        Ak, Ag = normal(A, W, keep)
        L = cholesky(Ak, lower=True)
        M = solve_triangular(L, Bk, lower=True)
        M = solve_triangular(L, M.T, lower=True)
        self.e, U = eigh((M + M.T) / 2)
        self.Q = solve_triangular(L, U, lower=True, trans=1)
        self.B, self.A = self.Q.T @ Bg, self.Q.T @ Ag

    def coordinates(self, lam):
        return (self.B + lam * self.A) / (self.e + lam)[:, None]


def normal(C, W, keep):
    """Ridged kept block and right-hand side. The ridge is linear in C, so Path is exact."""
    drop = np.setdiff1d(np.arange(len(C)), keep)
    K = C[np.ix_(keep, keep)].copy()
    K.flat[:: len(K) + 1] += RIDGE * np.trace(K) / len(K)
    return K, C[np.ix_(keep, drop)] @ W[drop]


def direct(C, W, keep):
    K, G = normal(C, W, keep)
    return cho_solve(cho_factor(K), G)


def base(cal, arm, a):
    S, Sw = (cal.view_S, cal.view_Sw) if arm == "A4" else (cal.S, cal.Sw)
    return S if a == 0 else S + a * Sw


def alphas(layer, arm):
    return ALPHAS if layer.has_positions and arm != "A2" else (0.0,)


def mask(cal, W, count):
    p = len(W)
    M = cal.S + np.eye(p) * np.trace(cal.S) / p
    if cal.Sw is not None:
        M = M + cal.Sw
    return np.sort(prior.eliminate(M, W, count, ridge=RIDGE, block=64))


def cross_validate(layer, folds, keep, arms):
    """folds: [(calibration on the rest, held-out rows)]. Summed held-out KL per arm, a and lam."""
    score = {k: np.zeros((len(alphas(layer, k)), len(LAMS))) for k in arms}
    W, WK = layer.W, layer.W[keep]
    for cal, held in folds:
        X = layer.features(held)[:, keep]
        done = {}
        for arm in arms:
            m = mean_of(cal, arm)
            Xc = X - m[keep]
            start = (layer.b + m @ W + Xc @ WK).astype("f")
            view = arm == "A4"
            for i, a in enumerate(alphas(layer, arm)):
                key = (view, a, TARGET[arm])
                if key not in done:
                    B = base(cal, arm, a)
                    zero = (view, a, None)
                    if zero not in done:
                        out = start + (Xc @ direct(B, W, keep)).astype("f")
                        done[zero] = layer.kl(out, held).sum()
                    A = trace_match(cal.targets[TARGET[arm]], np.trace(base(cal, arm, 0)))
                    path = Path(B, A, W, keep)
                    XQ = (Xc @ path.Q).astype("f")
                    done[key] = [done[zero]] + [
                        layer.kl(start + XQ @ path.coordinates(v).astype("f"), held).sum()
                        for v in LAMS[1:]
                    ]
                score[arm][i] += done[key]
    return score


def mean_of(cal, arm):
    return cal.view_m if arm == "A4" else cal.m


def arms_for(layer):
    skip = set()
    if not layer.has_views:
        skip.add("A4")
    if not layer.has_pushed:
        skip.add("A12")
    return tuple(k for k in ARMS if k not in skip)


def repair_all(layer, rows, groups=None):
    """rows: calibration inputs in random order. Returns keep and {arm: (weights, bias, a, lam)}."""
    groups = np.arange(len(rows)) if groups is None else groups
    part = groups % FOLDS
    cal = layer.calibrate(rows)
    keep = mask(cal, layer.W, layer.keep_count)
    folds = [(layer.calibrate(rows[part != k]), rows[part == k]) for k in range(FOLDS)]
    arms = arms_for(layer)
    score = cross_validate(layer, folds, keep, [k for k in arms if k in TARGET])
    W, t = layer.W, np.trace(cal.S)
    T = trace_match(cal.targets["prior"], t)
    out = {}

    def fit(C, m, a, lam, ridge=RIDGE):
        w = W[keep] if C is None else prior.projection(C, W, keep, ridge=ridge)
        return w, layer.b + m @ W - m[keep] @ w, a, lam

    for arm in arms:
        if arm == "A1":
            out[arm] = fit(None, cal.m, 0, 0)
        elif arm in TARGET:
            i, j = np.unravel_index(score[arm].argmin(), score[arm].shape)
            a, lam = alphas(layer, arm)[i], LAMS[j]
            A = trace_match(cal.targets[TARGET[arm]], np.trace(base(cal, arm, 0)))
            out[arm] = fit(base(cal, arm, a) + lam * A, mean_of(cal, arm), a, lam)
        elif arm == "A8":
            out[arm] = fit(T, cal.m, 0, np.inf)
        elif arm == "A9":
            out[arm] = fit(prior.trace_matched(cal.S, T, 0.5), cal.m, 0, 1)
        elif arm == "A10":
            out[arm] = fit(cal.S, cal.m, 0, 0, 1e-3)
        elif arm == "A11":
            w = prior.projection(cal.S + np.outer(cal.m, cal.m), W, keep, ridge=1e-3)
            out[arm] = w, layer.b, 0, 0
        elif arm == "A15":
            a, lam = float(layer.has_positions), 256 / len(rows)
            out[arm] = fit(base(cal, arm, a) + lam * T, cal.m, a, lam)
    return keep, out


def log_softmax(x):
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def divergence(ref_log, logits):
    return (np.exp(ref_log) * (ref_log - log_softmax(logits))).sum(1)


def compare(ref, logits):
    """Per input: KL, top-1 agreement, squared centred logit error, squared centred reference."""
    a, b = (v - v.mean(1, keepdims=True) for v in (ref, logits))
    return np.stack([
        divergence(log_softmax(ref), logits), a.argmax(1) == b.argmax(1),
        ((a - b) ** 2).sum(1), (a**2).sum(1),
    ])
