"""Evaluate all arms on development or confirmation tasks, one resumable NPZ per task.

python -B -m experiments.operator_routes.noise_metric.run {dev|confirm} <shard> <shards>
"""

from .settings import BETAS, CACHE, DRAWS, FLOOR, FULL, LENGTH, MAX_TEST, REPORT, ROOT, SEED, SHOTS

import json
import sys
import time

import numpy as np
from aeon.transformations.collection.convolution_based import MiniRocket, Rocket

from experiments.operator_routes.common import series

from . import noise, readout

CROSS = ("speech", "activity")
STAGE1 = tuple(k for k in series.CONFIRM if series.load(k)[0].shape[2] == 1)
STAGE2 = tuple(k for k in series.CONFIRM if k not in STAGE1) + CROSS
METRICS = {"B2": "noise", "B3": "noise", "B4": "white", "B5": "walk", "B6": "permuted", "B12": "real"}
OPTIONS = {
    "B1": ("noise",), "B7": ("noise", "none"), "B11": ("noise", "none"),
    "B8": ("none", "sd", "floor"), "B9": ("none", "sd", "floor"), "B10": ("none", "noise", "sd", "floor"),
    "B13": ("lw",), "B14": ("lw",), **{arm: BETAS for arm in METRICS},
}
DIRECT = ("B15", "B16", "B17")  # no frozen penalty


def load(name):
    if name not in CROSS:
        return series.load(name)
    with np.load(ROOT / f"data/cross/input_{name}.npz") as z:
        return z["train"], z["y"], z["test"], z["labels"]


def task(name):
    x, y, z, yt = load(name)
    if len(z) > MAX_TEST:
        keep = np.sort(np.random.default_rng(SEED).permutation(len(z))[:MAX_TEST])
        z, yt = z[keep], yt[keep]
    return x, y, z, yt


def cells(y):
    """(shot, draw, support indices); the same list for every arm."""
    out = []
    for shot in SHOTS:
        for draw in range(DRAWS):
            rng = np.random.default_rng([SEED, shot, draw])
            pick = [rng.permutation(np.flatnonzero(y == c))[:shot] for c in np.unique(y)]
            out.append((shot, draw, np.concatenate(pick)))
    return out + [(FULL, 0, np.arange(len(y)))]


def scale(reference, option):
    if option == "none":
        return 1.0
    sd = reference.std(0, dtype="f8")
    return np.where(sd < 1e-6, 1, sd) if option == "sd" else sd.clip(FLOOR)


def rocket(const):
    """Original ROCKET, 10,000 kernels for length 256, with its noise-corpus sd."""
    net = Rocket(n_kernels=10_000, normalise=False, random_state=SEED % 2**31)
    net.fit(np.zeros((2, 1, LENGTH), "f4"))
    path = CACHE / "rocket_noise.npz"
    if not path.exists():
        f = net.transform(noise.corpus().reshape(-1, 1, LENGTH))
        np.savez(path, s0=noise.within_sd(f))
    with np.load(path) as z:
        return net, z["s0"]


class Kernels:
    """Double-precision kernel pairs summed over channels; large ones are f4 scratch files.

    Every feature is centred on the training pool or the support set first, so storing the finished
    kernel in f4 costs about 1e-7 of its diagonal, far below the smallest penalty.
    """

    def __init__(self, folder):
        self.pairs, self.folder = {}, folder

    def add(self, key, ss, ts):
        if key not in self.pairs:
            self.pairs[key] = [self.zeros(m.shape) for m in (ss, ts)]
        for total, part in zip(self.pairs[key], (ss, ts)):
            total += part

    def zeros(self, shape):
        if shape[0] * shape[1] < 1e7:
            return np.zeros(shape)
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{len(list(self.folder.iterdir()))}.bin"
        return np.memmap(path, "f4", "w+", shape=shape)

    def close(self):
        self.pairs.clear()
        if self.folder.exists():
            for path in self.folder.iterdir():
                path.unlink()
            self.folder.rmdir()


def fixed_arms(kernels, options, f, n, const, real):
    """Arms on the fixed map whose kernel does not depend on the support set."""
    a = (f - f[:n].mean(0, dtype="f8")) / const["s0"]
    plain = a[:n] @ a[:n].T, a[n:] @ a[:n].T
    kernels.add(("B1", "noise"), *plain)
    projected = {}
    for arm, source in METRICS.items():
        e, w = real if source == "real" else (const[source + "_e"], const[source + "_w"])
        for beta in options[arm]:
            if arm == "B3":
                kernels.add((arm, beta), *readout.grams(a[:n], a[n:], 0, noise.metric_diagonal(e, w, beta) ** -0.5))
                continue
            if source not in projected:
                projected[source] = a @ w.T
            p = projected[source]
            q = (p[:n] * noise.damping(e, beta)).T
            kernels.add((arm, beta), plain[0] - p[:n] @ q, plain[1] - p[n:] @ q)
    pool_arm(kernels, "B7", options["B7"], noise.bins(f), n, const["bins_s0"])
    kernels.add(("B14", "lw"), *readout.whitened(a[:n], a[n:], readout.pool_residual))
    return a


def pool_arm(kernels, arm, options, f, n, noise_sd):
    """Kernels of features f centred on the training pool; scaled by the noise corpus, the pool or not at all."""
    for option in options:
        s = noise_sd if option == "noise" else scale(f[:n], option)
        kernels.add((arm, option), *readout.grams(f[:n], f[n:], f[:n].mean(0, dtype="f8"), s))


def support_arm(kernels, arm, options, x, z, key):
    """Kernels of features x (support) and z (test) with support-derived centre and scale."""
    for option in options:
        kernels.add((arm, option, *key), *readout.grams(x, z, x.mean(0, dtype="f8"), scale(x, option)))


def mini(fit_on, seed, *parts):
    net = MiniRocket(random_state=seed).fit(fit_on[:, None])
    return [net.transform(p[:, None]) for p in parts]


def evaluate(name, options, const, real, net):
    x, y, z, yt = task(name)
    n, classes, channels, plan = len(x), int(y.max()) + 1, x.shape[2], cells(y)
    kernels = Kernels(CACHE / "scratch" / name)
    rocket_net, rocket_s0 = net
    short = []
    for c in range(channels):
        both = np.concatenate([x[..., c], z[..., c]])
        short.append(noise.zscore(noise.resample(both, min(LENGTH, both.shape[1]))))
        both = noise.zscore(noise.resample(both))
        a = fixed_arms(kernels, options, noise.feature_map(both, const["thresholds"]), n, const, real)
        for shot, draw, idx in plan:
            residual = readout.class_residual(np.unique(y[idx], return_inverse=True)[1])
            kernels.add(("B13", "lw", shot, draw), *readout.whitened(a[idx], a[n:], residual))
        pool_arm(kernels, "B11", options["B11"], noise.feature_map(both, const["uniform"]), n, const["uni_s0"])
        for shot, draw, idx in plan:
            support_arm(kernels, "B8", options["B8"], *mini(both[idx], draw, both[idx], both[n:]), (shot, draw))
        pool_arm(kernels, "B9", options["B9"], mini(both[:n], 0, both)[0], n, None)
        g = rocket_net.transform(both[:, None])
        for option in options["B10"]:
            if option in ("none", "noise"):
                pool_arm(kernels, "B10", (option,), g, n, rocket_s0)
            else:
                for shot, draw, idx in plan:
                    support_arm(kernels, "B10", (option,), g[idx], g[n:], (shot, draw))
        del a, g
    built = time.time()

    variants = [(arm, option) for arm in options for option in options[arm]]
    acc = np.zeros((len(variants), len(plan), 10), "f4")
    chosen = np.zeros((len(variants), len(plan)), "i1")
    for i, variant in enumerate(variants):
        for j, (shot, draw, idx) in enumerate(plan):
            if variant in kernels.pairs:
                ss, ts = kernels.pairs[variant]
                pair = (ss, ts) if shot == FULL else (ss[np.ix_(idx, idx)], ts[:, idx])
            else:
                pair = kernels.pairs[(*variant, shot, draw)]
            acc[i, j], chosen[i, j] = readout.accuracies(*pair, y[idx], yt, classes)
    kernels.close()

    short = np.stack(short, -1)
    window = max(1, short.shape[1] // 10)
    near = {"B15": readout.euclidean(short[n:], short[:n]), "B16": readout.dtw(short[n:], short[:n], window)}
    direct = np.full((len(DIRECT), len(plan)), np.nan, "f4")
    if channels > 1:
        d_ss, d_ts = readout.euclidean(x, x), readout.euclidean(z, x)
    for j, (shot, draw, idx) in enumerate(plan):
        for i, arm in enumerate(("B15", "B16")):
            direct[i, j] = 100 * (y[idx][near[arm][:, idx].argmin(1)] == yt).mean()
        if channels > 1:
            direct[2, j] = readout.rbf(d_ss[np.ix_(idx, idx)], d_ts[:, idx], y[idx], yt, classes)[0]
    return built, dict(variants=np.array([f"{a}|{o}" for a, o in variants]), acc=acc, chosen=chosen, direct=direct,
                       shot=np.array([p[0] for p in plan]), draw=np.array([p[1] for p in plan]),
                       support=np.array([len(p[2]) for p in plan]), test=len(yt), classes=classes)


def main(mode, shard, shards):
    const = noise.constants()
    net = rocket(const)
    if mode == "dev":
        names, options = series.DEV, OPTIONS
    else:
        frozen = json.loads((REPORT / "freeze.json").read_text())["options"]
        names, options = STAGE1 + STAGE2, {arm: (frozen[arm],) for arm in OPTIONS}
    folder = CACHE / mode
    folder.mkdir(parents=True, exist_ok=True)
    for name in names[shard::shards]:
        path = folder / f"{name}.npz"
        if path.exists():
            continue
        start = time.time()
        real = noise.real_metric(const, without=name if mode == "dev" else None)
        built, out = evaluate(name, options, const, real, net)
        end = time.time()
        np.savez(path.with_suffix(".tmp.npz"), seconds=end - start, **out)
        path.with_suffix(".tmp.npz").rename(path)
        print(name, "kernels", round(built - start, 1), "readout", round(end - built, 1), "seconds", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
