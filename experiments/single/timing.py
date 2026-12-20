"""Matched wall time, including resize, neural forward, decoding, NMS and inverse transform."""

import json
import platform
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np
import onnxruntime as rt

from dataset import decode
from experiments.frontier.collect import Detector

from .dataset import OUT, VAL, names
from .deploy import artifact


def bench(key):
    seed = 54972
    rng = np.random.default_rng(seed)
    count, rounds, warm = 160, 4, 10
    selection = rng.choice(names("val"), count + warm, replace=False)
    with ZipFile(VAL) as z:
        frames = [decode(z.read("WIDER_val/images/" + n)) for n in selection]
    paths = ["original", "folded", "margin", "center"]
    if key == "scrfd34plain":
        paths = ["original", "center"]
    models = [Detector(key, file=None if p == "original" else artifact(key, p)) for p in paths]
    for frame in frames[:warm]:
        for model in models:
            model(frame)
    times = np.zeros((len(paths), count, rounds))
    counts = np.zeros_like(times)
    # A random order per frame, rotated through each position exactly once.
    orders = [rng.permutation(len(paths)) for _ in range(count)]
    for r in range(rounds):
        for idx in rng.permutation(count):
            frame = frames[warm + idx]
            for j in np.roll(orders[idx], r):
                model = models[j]
                start = perf_counter_ns()
                rows = model(frame)
                times[j, idx, r] = (perf_counter_ns() - start) / 1e6
                counts[j, idx, r] = len(rows)
                if not np.isfinite(rows).all():
                    raise ValueError("Invalid detections")
    if (np.ptp(counts, axis=2) > 0).any():
        raise ValueError("Inconsistent output counts")
    report = {
        "seed": seed,
        "frames": count,
        "rounds": rounds,
        "warmup": warm,
        "platform": platform.platform(),
        "ort": rt.__version__,
        "backend": "CoreML MLProgram ALL with CPU fallback, ORT 1 thread",
    }
    draws = rng.integers(0, count, (2000, count))
    control = np.median(times[0][draws], axis=(1, 2))
    for i, tag in enumerate(paths):
        dt = times[i]
        samples = np.median(dt[draws], axis=(1, 2))
        delta = float(100 * (np.median(dt) / np.median(times[0]) - 1))
        report[tag] = {
            "mean_ms": float(dt.mean()),
            "p50_ms": float(np.median(dt)),
            "p95_ms": float(np.percentile(dt, 95)),
            "mean_kept": float(counts[i].mean()),
            "delta_p50_pct": delta,
            "ci95_pct": np.percentile(100 * (samples / control - 1), [2.5, 97.5]).tolist(),
            "regression_over_3pct": delta > 3,
        }
    (OUT / f"{key}_timing.json").write_text(json.dumps(report, indent=2) + "\n")
    print(key, report, flush=True)


if __name__ == "__main__":
    import sys

    for key in sys.argv[1:]:
        bench(key)
