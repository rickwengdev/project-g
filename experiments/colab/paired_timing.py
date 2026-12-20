"""Warm, paired Mac deployment benchmark for the same tensor and decode budget."""

import json
import platform
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np
import onnxruntime as ort

from dataset import decode
from experiments.robust.timing import stats
from experiments.single.dataset import VAL, names

from .audit import OUT
from .benchmark import net, verify
from .controls import detector as control


def run():
    verify()
    seed = 54972
    frames = 160
    rng = np.random.default_rng(seed)
    nameset = rng.choice(names("val"), frames + 10, replace=False)
    with ZipFile(VAL) as z:
        batch = [decode(z.read("WIDER_val/images/" + k)) for k in nameset]
    arms = ("motion", "balanced", "selected", "fixed", "nodistill", "guard")
    models = [control(k) if k in arms[3:] else net(k) for k in arms]
    for m in models:
        for im in batch[:10]:
            m(im)
    n = len(arms)
    rounds = 3
    orders = [rng.permutation(n) for _ in range(frames)]
    times = np.zeros((n, frames, rounds))
    counts = np.zeros_like(times)
    for r in range(rounds):
        for i in rng.permutation(frames):
            im = batch[i + 10]
            for j in np.roll(orders[i], 2 * r):
                detector = models[j]
                start = perf_counter_ns()
                rows = detector(im)
                times[j, i, r] = (perf_counter_ns() - start) * 1.0e-6
                counts[j, i, r] = len(rows)
        print("round", r + 1, flush=True)
    if np.ptp(counts, axis=2).any():
        raise ValueError("Detection count changed")
    draws = rng.integers(0, frames, (4000, frames))
    report = {
        "frames": frames,
        "seed": seed,
        "rounds": rounds,
        "warmup": 10,
        "platform": platform.platform(),
        "ort": ort.__version__,
        "provider": "Core ML ALL with CPU fallback",
    }
    for j, k in enumerate(arms):
        report[k] = {
            **stats(times[j], draws, times[0]),
            "vs_balanced": stats(times[j], draws, times[1]),
            "vs_fixed": stats(times[j], draws, times[3]),
            "mean_kept": float(counts[j].mean()),
        }
    (OUT / "timing.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
