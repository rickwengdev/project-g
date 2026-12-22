"""Unit checks: python -B -m experiments.operator_routes.noise_metric.checks"""

from .settings import LENGTH, PENALTIES, SHOTS  # sets the thread limits first

import numpy as np
from aeon.distances import dtw_distance
from aeon.transformations.collection.convolution_based import MiniRocket
from aeon.transformations.collection.convolution_based._minirocket import _static_transform_uni
from sklearn.covariance import ledoit_wolf
from sklearn.linear_model import Ridge

from . import analyse, noise, readout, run


def check_map(const):
    x = noise.zscore(np.random.default_rng(0).standard_normal((3, LENGTH)).cumsum(1))
    for d in (1, 28):
        c = noise.convolve(x, d, noise.TRIPLES)
        for k in (0, 40, 83):
            weights = np.full(9, -1.0)
            weights[noise.TRIPLES[k]] = 2
            wide = np.zeros(8 * d + 1)
            wide[::d] = weights
            direct = np.correlate(np.pad(x[1], 4 * d), wide, "valid")
            assert np.allclose(c[1, k], direct, atol=1e-4)
    f = noise.feature_map(x, const["thresholds"]).reshape(3, 6, 84, 8)
    parameters = (None, None, noise.DILATIONS.astype("i4"), np.full(6, 8, "i4"), const["thresholds"].ravel())
    parameters = (np.ones(504, "i4"), np.zeros(504, "i4"), *parameters[2:])
    g = _static_transform_uni(x, parameters, MiniRocket._indices).reshape(3, 6, 84, 8)
    padded = (np.arange(6)[:, None] + np.arange(84)) % 2 == 0
    gap = np.abs(f - g)[:, padded].max()
    print("largest gap to the aeon transform on zero-padded kernels", gap)
    assert gap <= 2.01 / LENGTH
    b = noise.bins(f.reshape(3, -1)).reshape(f.shape)
    assert np.allclose(b[..., 0], f[..., 0]) and np.allclose(b[..., 0] - b[..., 1:].sum(-1), f[..., -1], atol=1e-5)


def check_metric(const):
    x = noise.corpus()
    assert x.shape == (28, 60, 256) and abs(x.std(-1) - 1).max() < 1e-3
    f = noise.feature_map(x.reshape(-1, LENGTH), const["thresholds"])
    u = noise.group_rows(f.reshape(28, 60, -1), const["s0"])
    assert abs(np.linalg.norm(u) - 1) < 1e-4
    dense = np.linalg.inv(np.eye(u.shape[1]) + 300 * u.T @ u)
    e, w = const["noise_e"], const["noise_w"]
    low = np.eye(len(dense)) - (w.T * noise.damping(e, 300)) @ w
    print("largest gap of low-rank and dense metric", abs(low - dense).max())
    assert abs(low - dense).max() < 1e-9
    assert abs(noise.metric_diagonal(e, w, 300) - np.diag(dense)).max() < 1e-9


def check_ridge():
    rng = np.random.default_rng(1)
    x, z = rng.normal(size=(20, 50)) + 3, rng.normal(size=(9, 50)) + 3
    y = np.arange(20) % 4
    scores, errors = readout.ridge(x @ x.T, z @ x.T, y, 4)
    target = np.eye(4)[y]
    scale = ((x - x.mean(0)) ** 2).sum() / 20
    for i in (3, 6, 8):
        a = PENALTIES[i] * scale
        assert np.allclose(Ridge(alpha=a).fit(x, target).predict(z), scores[i])
        out = [Ridge(alpha=a).fit(np.delete(x, j, 0), np.delete(target, j, 0)).predict(x[j:j + 1])[0]
               for j in range(20)]
        assert np.isclose(((out - target) ** 2).mean(), errors[i])
    shifted = readout.ridge((x - 1) @ (x - 1).T, (z - 1) @ (x - 1).T, y, 4)[0]
    assert np.allclose(shifted, scores)


def check_ledoit_wolf():
    rng = np.random.default_rng(2)
    for n, p in ((15, 40), (60, 40)):
        x, z = (rng.normal(size=(m, p)) * np.linspace(0.2, 3, p) for m in (n, 7))
        y = np.arange(n) % 3
        for residual in (readout.class_residual(y), readout.pool_residual):
            r = residual(x)
            covariance, shrink = ledoit_wolf(r, assume_centered=True)
            metric = np.linalg.inv(covariance) * shrink * (r**2).sum() / n / p
            ss, ts = readout.whitened(x, z, residual)
            assert np.allclose(ss, x @ metric @ x.T, rtol=1e-8)
            assert np.allclose(ts, z @ metric @ x.T, rtol=1e-8)
    assert np.allclose(readout.whitened(x[:3], z, readout.class_residual(np.arange(3)))[1], z @ x[:3].T)


def check_precision(const):
    """Whitening a kernel with its own training Gram must not change the unpenalised interpolant.

    Exact algebra: x' G^-1 y with and without M = (I + beta R'R)^-1. Lost in single precision.
    """
    x, y, z, yt = run.task("Trace")
    n = len(x)
    f = noise.feature_map(noise.zscore(noise.resample(np.concatenate([x, z])[..., 0])), const["thresholds"])
    a = (f - f[:n].mean(0, dtype="f8")) / const["s0"]
    small = PENALTIES[0]
    plain = readout.ridge(a[:n] @ a[:n].T, a[n:] @ a[:n].T, y, 4)[0][PENALTIES.index(small)]
    white = readout.ridge(*readout.whitened(a[:n], a[n:], readout.pool_residual), y, 4)[0][PENALTIES.index(small)]
    print("Trace interpolant gap, plain against pool-whitened", abs(plain - white).max())
    assert abs(plain - white).max() < 0.05
    grams = readout.grams(a[:n], a[n:], 0.3, const["s0"], 1000)
    b = (a - 0.3) / const["s0"]
    assert np.allclose(grams[0], b[:n] @ b[:n].T) and np.allclose(grams[1], b[n:] @ b[:n].T)


def check_distances():
    x = np.random.default_rng(3).normal(size=(4, 50, 2)).astype("f4")
    d = readout.dtw(x, x, 5)
    assert np.allclose(readout.dtw(x, x, 0), readout.euclidean(x, x), rtol=1e-3, atol=1e-3)
    assert np.isclose(d[0, 1], dtw_distance(x[0].T.astype("f8"), x[1].T.astype("f8"), window=0.1), rtol=1e-4)


def check_cell(const):
    """One stored development cell of B1, B2, B6 and B8 rebuilt with dense matrices and sklearn."""
    x, y, z, yt = run.task("CBF")
    shot, draw, idx = run.cells(y)[2 * run.DRAWS + 3]
    with np.load(run.CACHE / "dev/CBF.npz") as saved:
        names, stored = list(saved["variants"]), saved["acc"][:, 2 * run.DRAWS + 3]
    support, test = (noise.zscore(noise.resample(m[..., 0])) for m in (x[idx], z))
    a, b = (noise.feature_map(m, const["thresholds"]) / const["s0"] for m in (support, test))
    target = np.eye(3)[y[idx]]
    for variant, source in (("B1|noise", None), ("B2|300", "noise"), ("B6|1000", "permuted"), ("B8|none", None)):
        p, q = (a, b) if variant != "B8|none" else run.mini(support, draw, support, test)
        if source:
            w = const[source + "_w"]
            root = np.linalg.cholesky(np.linalg.inv(np.eye(w.shape[1]) + int(variant[3:]) * w.T @ w))
            p, q = p @ root, q @ root
        penalty = 0.01 * ((p - p.mean(0)) ** 2).sum() / len(idx)
        fit = Ridge(alpha=penalty, solver="cholesky").fit(p.astype("f8"), target)
        accuracy = 100 * (fit.predict(q.astype("f8")).argmax(1) == yt).mean()
        print(variant, "shot", shot, "rebuilt", accuracy, "stored", stored[names.index(variant), PENALTIES.index(0.01)])
        assert abs(accuracy - stored[names.index(variant), PENALTIES.index(0.01)]) < 1e-4


def check_statistics():
    d = np.random.default_rng(4).normal(1, 2, 40)
    row = analyse.interval(d)
    half = 1.96 * d.std() / 40**0.5
    assert np.isclose(row["mean"], d.mean()) and abs(row["low"] - d.mean() + half) < 0.1
    cell = dict(variants=np.array(["B1|noise"]), acc=np.arange(810.0).reshape(1, 81, 10), direct=np.full((3, 81), np.nan),
                shot=np.array([s for s in SHOTS for _ in range(20)] + [0]), draw=np.tile(np.arange(20), 5)[:81])
    rows = analyse.rows_of({"t": cell}, {"penalties": {"B1": [PENALTIES[i] for i in (0, 1, 2, 3, 8)]}})
    assert list(rows["accuracy"][[0, 20, 40, 60, 80]]) == [0, 201, 402, 603, 808] and rows["accuracy_loo"][80] == 809


def check_supports():
    y = np.repeat([0, 1, 2], (1, 4, 30))
    a, b = run.cells(y), run.cells(y)
    assert len(a) == 81 and all((p[2] == q[2]).all() for p, q in zip(a, b))
    for shot, _, idx in a[:-1]:
        assert len(set(idx)) == len(idx)
        assert list(np.bincount(y[idx])) == [1, min(shot, 4), shot]
    assert len(run.STAGE1) == 32 and len(run.STAGE2) == 14 and SHOTS == (1, 3, 5, 10)


if __name__ == "__main__":
    constants = noise.constants()
    check_map(constants)
    check_metric(constants)
    check_ridge()
    check_ledoit_wolf()
    check_precision(constants)
    check_distances()
    check_supports()
    if (run.CACHE / "dev/CBF.npz").exists():
        check_cell(constants)
    check_statistics()
    run.rocket(constants)
    print("all checks passed")
