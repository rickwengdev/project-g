"""Counterbalanced paired single-backbone end-to-end latency, with no evaluation jobs in parallel."""

import gc
import platform
from itertools import permutations
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np
import onnxruntime as ort

from dataset import decode
from experiments.l4.common import save
from experiments.robust.data import digest
from experiments.robust.timing import stats
from experiments.single.dataset import VAL, names

from .build import verify
from .core import DIRECT, FILES, LOCK, OUT, ROOT
from .deploy import detector

SEED = 813413
METHODS = ("base", *DIRECT)


def run():
    verify()
    rng = np.random.default_rng(SEED)
    n = 60
    ids = rng.choice(names("val"), n + 6, replace=False)
    with ZipFile(VAL) as z:
        images = [decode(z.read("WIDER_val/images/" + k)) for k in ids]
    scenarios = list(permutations(range(3)))
    order = rng.permutation(n)
    draws = rng.integers(0, n, (4000, n))
    results = {}
    times = {}
    for k in rng.permutation(sorted(FILES)).tolist():
        nets = [detector(k, method, True) for method in METHODS]
        for im in images[n:]:
            for net in nets:
                net(im)
        samples = np.zeros((3, n, 1))
        volume = np.zeros((3, n))
        for j, i in enumerate(order):
            x = images[i]
            for a in scenarios[j % 6]:
                f = nets[a]
                t = perf_counter_ns()
                data = f(x)
                samples[a, i, 0] = (perf_counter_ns() - t) * 1.0e-6
                volume[a, i] = len(data)
        times[k] = samples
        results[k] = {
            m: {
                **stats(samples[a], draws, samples[0]),
                "mean_kept": float(volume[a].mean()),
            }
            for a, m in enumerate(METHODS)
        }
        print(k, np.round(np.median(samples, axis=(1, 2)), 3), flush=True)
        del nets, net, f
        gc.collect()
    np.savez(ROOT / "timing.npz", **times, frames=ids[:n])
    save(
        OUT / "timing.json",
        {
            "models": results,
            "frames": n,
            "warmup": 6,
            "backend": "Core ML ALL with CPU fallback",
            "start": "decoded BGR",
            "stop": "final detections",
            "design": "3! orders, 10 matched frames each",
            "ort": ort.__version__,
            "platform": platform.platform(),
            "seed": SEED,
            "lock": digest(LOCK),
        },
    )


if __name__ == "__main__":
    run()
