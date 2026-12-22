"""Unit checks: recorded arms, intercepts, ridge, sensitivity, teacher matching, physical networks."""

import os

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")

import numpy as np
import torch
from torch import nn

from experiments.universal_delta import bench, projection as proj, robust

from . import fits, score, study, teacher


def physical(net, layer, keep, repair):
    """A really narrowed network that carries the intercept as a bias parameter."""
    small = bench.narrow(net, layer, keep).requires_grad_(False)
    bench.put(small, layer, repair[0].numpy())
    target = bench.projection(small, layer)
    old = 0 if target.bias is None else target.bias
    target.bias = nn.Parameter(old + repair[1], requires_grad=False)
    return small


def main():
    for kind in bench.NETWORKS:
        torch.manual_seed(19)
        x, y = torch.randn(48, 56, 3), torch.arange(48) % 4
        net = bench.train("check", 5, kind, x, y).requires_grad_(False)
        inputs = bench.scenarios(x, 55)
        for layer in bench.LAYERS:
            keep, old, _ = robust.weights(net, layer, inputs, 23)
            c = fits.cut(net, layer, inputs, 23, keep)
            z, r = c.rows()

            # The generalised procedure started from OLS without intercept is the recorded one.
            plain, zero = fits.ols(c, intercept=False)
            again, _ = fits.guarded(c, plain, zero)
            assert np.array_equal(plain.astype("f"), old["ols"].numpy())
            for arm in again:
                assert np.array_equal(again[arm][0].astype("f"), old[arm].numpy()), arm

            # OLS with intercept: zero mean residual, orthogonal to features, never worse.
            weight, shift = fits.ols(c)
            left = r - z @ (weight - c.kept) - shift
            assert abs(left.mean(0)).max() < 1e-8 and abs(z.T @ left).max() / len(z) < 1e-8
            assert (left**2).sum() <= ((r - z @ (plain - c.kept)) ** 2).sum() + 1e-9
            assert np.allclose(fits.bias_only(c)[1], r.mean(0))

            # Ridge: tiny strength is OLS, huge strength is the bias refit, errors match a direct loop.
            for strength, target in ((1e-12, (weight, shift)), (1e12, fits.bias_only(c))):
                got = fits.ridge(c, [strength])[0]
                assert all(np.allclose(a, b, atol=1e-5) for a, b in zip(got, target, strict=True))
            fold = np.random.default_rng(c.seed + 4441).permutation(48) % 4
            direct = []
            for strength in (1e-2, 1.0):
                error = 0
                for k in range(4):
                    a, b = (v[:, fold != k].reshape(-1, v.shape[3]) for v in (c.thin, c.lost))
                    mean, var = a.mean(0), a.var(0).mean()
                    d = np.linalg.solve(np.cov(a.T, bias=True) + strength * var * np.eye(len(keep)),
                                        (a - mean).T @ (b - b.mean(0)) / len(a))
                    e = c.lost[:, fold == k] - c.thin[:, fold == k] @ d - (b.mean(0) - mean @ d)
                    error += (e**2).sum()
                direct.append(error)
            relative = fits.ridge(c, [1e-2, 1.0])[1]["cv_error"]
            assert np.allclose(relative, np.array(direct) / min(direct), rtol=1e-8)

            # Sensitivity against finite differences of the uncut network at one token.
            s = fits.sensitivity(c)
            assert np.isclose(s.mean(), 1) and s.min() >= 0
            assert np.array_equal(np.sort(fits.shuffled(c, s)), np.sort(s))
            full = proj.middle(net, layer, c.skip[0], c.feats[0], torch.from_numpy(c.weight.astype("f")))
            twin = bench.deepcopy(net).double()
            norms = []
            for token in np.argsort(-s[:56])[:2]:
                total = 0.0
                for j in range(24):
                    step = torch.zeros(1, 56, 24, dtype=torch.float64)
                    step[0, token, j] = 1e-6
                    up, down = (proj.center(proj.suffix(twin, layer, full[:1].double() + e * step))
                                for e in (1, -1))
                    total += float(((up - down) / 2e-6).square().sum())
                norms.append(total)
            assert np.isclose(norms[0] / norms[1], np.divide(*np.sort(s[:56])[::-1][:2]), rtol=1e-2)
            assert np.allclose(fits.ols(c, True, np.ones(len(z)))[0], weight)

            # Test regression in QR chunks is the same regression.
            view = score.features(net, layer, x)
            gone = np.setdiff1d(np.arange(len(c.weight)), keep)
            chunked = fits.test_regression((keep, c.kept), (gone, c.weight[gone]), view, chunk=700)
            a, b = view[1].double().numpy()[:, :, keep], view[1].double().numpy()[:, :, gone] @ c.weight[gone]
            direct = fits.least_squares(a.reshape(-1, len(keep)), b.reshape(-1, 24), True)
            assert np.allclose(chunked[0], c.kept + direct[0], atol=1e-8) and np.allclose(chunked[1], direct[1])

            # Teacher matching lowers its own loss; the reported end is the deployed repair.
            start = fits.single(weight, shift)
            gold = proj.suffix(net, layer, view[2])
            fit, stop = teacher.thirds(48, 3)
            assert not set(fit) & set(stop) and len(fit) + len(stop) == 48
            for tag, options in study.OPTIMISERS.items():
                repair, log = teacher.match(net, layer, view[0], view[1][:, :, keep], gold, start, fit,
                                            stop, teacher.Options(**options))
                assert log["stop_end"] <= log["stop_start"] and log["fit_last"] < log["fit_start"], tag
                rows = score.compare(net, layer, view, y, keep, {"m": repair, "0": None})
                assert np.isclose(rows["m"][stop, 4].mean(), log["stop_end"], rtol=2e-2, atol=1e-6), tag
                assert np.isclose(rows["m"][fit, 4].mean(), log["fit_end"], rtol=2e-2, atol=1e-6), tag
                assert not rows["0"][:, 2:].any()

            # The scored repair equals a really narrowed network with a bias.
            for pair in (start, repair):
                assert torch.allclose(
                    physical(net, layer, keep, pair)(x),
                    proj.suffix(net, layer, proj.middle(net, layer, view[0], view[1][:, :, keep], pair[0])
                                + pair[1]), rtol=1e-4, atol=3e-4)
            print(kind, layer, "ok")


if __name__ == "__main__":
    main()
