"""Unit tests: weight prior against Monte Carlo, the one-factorisation path, moments, splits and surgery."""

from . import threads  # noqa: F401

import numpy as np
import torch

from experiments.operator_routes.common import mobilenet, series
from experiments.universal_delta import prior

from . import core, photos, report

SAMPLES = 200_000


def monte_carlo(sampler, p):
    """Covariance of sampler(count) rows accumulated in blocks."""
    total, second = np.zeros(p), np.zeros((p, p))
    for _ in range(SAMPLES // 10_000):
        h = sampler(10_000)
        total += h.sum(0)
        second += h.T @ h
    m = total / SAMPLES
    return second / SAMPLES - np.outer(m, m)


def relative(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def errors(T, sampler):
    """Plain error against one 200,000-sample run, and the error with the sampling noise removed.

    For independent runs A and B, <T-A, T-B> is an unbiased estimate of |T - truth|^2.
    """
    A, B = (monte_carlo(sampler, len(T)) for _ in range(2))
    clean = max(0.0, float(((T - A) * (T - B)).sum())) ** 0.5 / np.linalg.norm((A + B) / 2)
    return relative(T, A), clean, relative(A, B) / 2**0.5


def prior_against_samples():
    rng = np.random.default_rng(0)
    t = photos.Tail("large")
    f = t.filters / np.linalg.norm(t.filters, axis=1, keepdims=True)
    draw = lambda n: photos.hardswish(rng.standard_normal((n, f.shape[1])) @ f.T * t.gain + t.shift)  # noqa: E731
    out = {"pooled layer, white input": errors(t.T0, draw)}
    q = len(t.W1)
    root = rng.standard_normal((q, 3 * q)) * np.linspace(0.05, 0.3, q)[:, None] / np.sqrt(3 * q)
    mu = rng.uniform(0, 0.4, q)
    T = core.hermite(mu @ t.W1 + t.b1, t.W1.T @ (root @ root.T) @ t.W1, "hardswish")
    L = np.linalg.cholesky(root @ root.T)
    draw = lambda n: photos.hardswish((mu + rng.standard_normal((n, q)) @ L.T) @ t.W1 + t.b1)  # noqa: E731
    out["hidden layer, correlated input"] = errors(T, draw)
    A, b = rng.standard_normal((48, 120)) * 0.15, rng.standard_normal(48) * 0.5
    draw = lambda n: prior.activation(rng.standard_normal((n, 120)) @ A.T + b, "gelu")  # noqa: E731
    out["GELU layer"] = errors(core.hermite(b, A @ A.T, "gelu"), draw)
    white = core.hermite(t.shift, np.outer(t.gain, t.gain) * photos.unit_gram(t.filters), "hardswish")
    assert np.allclose(white, t.T0, atol=1e-10 * np.trace(t.T0))
    return out


def path_against_direct():
    rng = np.random.default_rng(1)
    p, k = 200, 90
    X = rng.standard_normal((30, p)) @ rng.standard_normal((p, p)) / 14
    _, B = core.covariance(X)
    F = rng.standard_normal((p, 60))
    A, W = F @ F.T / 60, rng.standard_normal((p, 40))
    keep = np.sort(rng.permutation(p)[:k])
    path, worst = core.Path(B, A, W, keep), 0
    for lam in core.LAMS[1:]:
        want = prior.projection(B + lam * A, W, keep, ridge=core.RIDGE) - W[keep]
        worst = max(worst, relative(path.Q @ path.coordinates(lam), want))
    assert worst < 1e-6
    assert relative(core.direct(B, W, keep), prior.projection(B, W, keep, ridge=core.RIDGE) - W[keep]) < 1e-9
    return worst


class Toy:
    """Small random layer with positions, for the comparison with the formulas of the plan."""

    has_positions, has_views, has_pushed, keep_count = True, False, False, 20

    def __init__(self, rng, inputs=24, p=40, positions=5):
        mixing = rng.standard_normal((p, p))
        self.h = rng.standard_normal((inputs, positions, p)) @ mixing / 6 + rng.standard_normal((inputs, 1, p))
        self.X, self.W, self.b = self.h.mean(1), rng.standard_normal((p, 7)) / 3, rng.standard_normal(7)
        self.T = {k: (F := rng.standard_normal((p, 60))) @ F.T for k in ("prior", "first", "linear")}
        self.ref = core.log_softmax(self.X @ self.W + self.b)

    def features(self, rows):
        return self.X[rows]

    def kl(self, Y, rows):
        return core.divergence(self.ref[rows], Y)

    def statistics(self, rows):
        d = (self.h[rows] - self.X[rows][:, None]).reshape(-1, len(self.W))
        S = np.cov(self.X[rows].T, bias=True)
        Sw = d.T @ d
        return self.X[rows].mean(0), S, Sw * np.trace(S) / np.trace(Sw)

    def calibrate(self, rows):
        m, S, Sw = self.statistics(rows)
        return core.Calibration(m, S, Sw, targets=core.common_targets(S, Sw, *self.T.values()))


def arms_against_plan():
    """repair_all against the formulas of the plan written out by brute force."""
    layer = Toy(np.random.default_rng(3))
    rows = np.random.default_rng(4).permutation(24)
    keep, fits = core.repair_all(layer, rows)
    drop = np.setdiff1d(np.arange(40), keep)

    def repair(some, a, lam, A):
        m, S, Sw = layer.statistics(some)
        C = S + a * Sw + lam * A * np.trace(S) / np.trace(A)
        kk = C[np.ix_(keep, keep)]
        D = np.linalg.solve(kk + 1e-4 * np.trace(kk) / 20 * np.eye(20), C[np.ix_(keep, drop)] @ layer.W[drop])
        w = layer.W[keep] + D
        return w, layer.b + m @ layer.W - m[keep] @ w

    def held_out(a, lam, A):
        total = 0
        for k in range(4):
            held = rows[k::4]
            w, b = repair(np.setdiff1d(rows, held), a, lam, A)
            total += layer.kl(layer.X[held][:, keep] @ w + b, held).sum()
        return total

    for arm, a_grid, A in (("A2", (0,), np.eye(40)), ("A3", (0, 1, 3), np.eye(40)), ("A14", (0, 1, 3), layer.T["prior"])):
        grid = [(a, lam) for a in a_grid for lam in core.LAMS]
        best = min(grid, key=lambda g: held_out(*g, A))
        w, b, a, lam = fits[arm]
        assert (a, lam) == best, (arm, best, a, lam)
        want = repair(rows, a, lam, A)
        assert np.allclose(w, want[0], atol=1e-8) and np.allclose(b, want[1], atol=1e-8)
    Z = layer.X[:, keep] - layer.X[:, keep].mean(0)
    ridge = 1e-3 * (Z**2).mean(0).mean() * np.eye(20)
    want = np.linalg.solve(Z.T @ Z / 24 + ridge, Z.T @ (layer.X[:, drop] @ layer.W[drop]) / 24) + layer.W[keep]
    assert np.allclose(fits["A10"][0], want, atol=1e-8)


def bootstrap():
    """resampled() equals explicit redrawing, and its spread is that of the crossed design."""
    K = np.random.default_rng(6).exponential(size=(5, 3, 40))
    got, rng = report.resampled(K, np.random.default_rng(7)), np.random.default_rng(7)
    rows, cols = (rng.multinomial(k, np.full(k, 1 / k), report.RESAMPLES) for k in (5, 40))
    for i in (0, 77):
        redrawn = np.repeat(np.repeat(K, rows[i], 0), cols[i], 2)
        assert redrawn.shape == K.shape and np.allclose(redrawn.mean((0, 2)), got[i])


def surgery(size):
    """The formulas applied to cached features equal a network whose layers were really cut."""
    net = mobilenet.load(size)
    x = torch.randn(4, 3, 224, 224, generator=torch.Generator().manual_seed(0))
    t, rng = photos.Tail(size), np.random.default_rng(2)
    with torch.inference_mode():
        u = net.features[:-1](x)
        h = net.features[-1](u)
        ours = t.positions(u.flatten(2).transpose(1, 2).numpy())
        assert np.allclose(ours, h.flatten(2).transpose(1, 2).numpy(), atol=1e-4)
        wide, hidden = t.W1.shape
        keep = np.sort(rng.permutation(wide)[: wide // 2])
        w, b = rng.standard_normal((wide // 2, hidden)) * 0.02, rng.standard_normal(hidden)
        fc = torch.nn.Linear(wide // 2, hidden)
        fc.weight.copy_(torch.from_numpy(w.T))
        fc.bias.copy_(torch.from_numpy(b))
        real = net.classifier[1:](fc(h.mean((2, 3))[:, keep])).numpy()
    X = ours.mean(1).astype("d")
    assert np.allclose(photos.hardswish(X[:, keep] @ w + b) @ t.W2 + t.b2, real, atol=1e-3)


def main():
    parts = {k: set(photos.photo_split(k)) for k in ("dev_pool", "dev_evaluation", "pool", "evaluation")}
    assert not (parts["dev_pool"] | parts["dev_evaluation"]) & (parts["pool"] | parts["evaluation"])
    assert len(parts["pool"]) == len(parts["evaluation"]) == 1000 and not set(series.DEV) & set(series.CONFIRM)
    print("splits disjoint")
    print("path against direct solve, worst relative error", path_against_direct())
    arms_against_plan()
    print("arms equal the formulas of the plan, same cross-validated knobs")
    bootstrap()
    print("bootstrap equals explicit redrawing")
    for size in ("large", "small"):
        surgery(size)
    print("cut formulas equal the cut network, large and small")
    for k, (plain, clean, noise) in prior_against_samples().items():
        print(k, "relative Frobenius error: plain", round(plain, 5), "noise removed", round(clean, 5),
              "sampling noise", round(noise, 5), "plain below .03:", plain < 0.03)
        assert clean < 0.03


if __name__ == "__main__":
    main()
