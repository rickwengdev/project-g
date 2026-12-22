"""The readout hidden layer (120 to 48) of the series backbones, cut and repaired.

usage: series_cut {dev|confirm} keep index count
"""

from . import threads  # noqa: F401

import sys

import numpy as np
from sklearn.covariance import ledoit_wolf

from experiments.universal_delta import prior

from . import core, files, freeze, nets

OUT = nets.CACHE.parent / "series"
SIZES, DRAWS = (8, 16, 32), 5


class Readout:
    has_positions = has_views = has_pushed = False

    def __init__(self, file, keep_count):
        with np.load(file) as z:
            d = {k: z[k].astype("d") for k in ("train", "test", "W1", "b1", "W2", "b2", "logits")}
            self.y = z["yt"]
        self.X, self.W1, self.b1, self.W, self.b = d["train"], d["W1"], d["b1"], d["W2"], d["b2"]
        self.keep_count = keep_count
        self.Z, self.Z_eval = (prior.activation(d[k] @ self.W1 + self.b1, "gelu") for k in ("train", "test"))
        self.linear = self.W1.T @ self.W1
        self.ref = core.log_softmax(self.Z @ self.W + self.b)
        self.uncut = self.Z_eval @ self.W + self.b
        assert np.allclose(self.uncut, d["logits"], atol=1e-3 * (1 + abs(d["logits"]).max()))

    def features(self, rows):
        return self.Z[rows]

    def kl(self, Y, rows):
        return core.divergence(self.ref[rows], Y)

    def calibrate(self, rows):
        X = self.X[rows]
        m, S = core.covariance(self.Z[rows])
        Sig = ledoit_wolf(X)[0]
        a, V = X.mean(0) @ self.W1 + self.b1, self.W1.T @ Sig @ self.W1
        T, first = (core.hermite(a, V, "gelu", k) for k in (core.ORDER, 1))
        return core.Calibration(m, S, targets=core.common_targets(S, None, T, first, self.linear))


def metrics(layer, logits):
    kl, same, err, size = core.compare(layer.uncut, logits)
    return kl.mean(), 100 * same.mean(), err.sum() / size.sum(), 100 * (logits.argmax(1) == layer.y).mean()


def run(job, keep_count):
    """values[size, draw, 0 = uncut or 1 + arm, metric] with KL, agreement, logit error, accuracy."""
    layer = Readout(nets.path(*job), keep_count)
    values = np.full((len(SIZES), DRAWS, 1 + len(core.ARMS), 4), np.nan)
    knobs = np.full((len(SIZES), DRAWS, len(core.ARMS)), np.nan)
    for s in range(DRAWS):
        order = np.random.default_rng([job[2], s]).permutation(len(layer.X))
        for i, n in enumerate(SIZES):
            values[i, s, 0] = metrics(layer, layer.uncut)
            keep, fits = core.repair_all(layer, order[:n])
            for arm, (w, b, _, lam) in fits.items():
                j = core.ARMS.index(arm)
                values[i, s, 1 + j] = metrics(layer, layer.Z_eval[:, keep] @ w + b)
                knobs[i, s, j] = lam
    return values, knobs


def main(group, keep_count, index, count):
    freeze.require(group)
    jobs = [(t, k, s) for t in nets.GROUPS[group] for k in nets.KINDS for s in nets.SEEDS]
    for job in jobs[index::count]:
        file = OUT / f"{group}_{keep_count}_{'_'.join(map(str, job))}.npz"
        if not file.exists():
            values, knobs = run(job, keep_count)
            files.save_arrays(file, values=values, knobs=knobs)
            print(*job, keep_count, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:5]))
