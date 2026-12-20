"""One warmed, paired run with every arm in each ordinal position."""

import json
import platform
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np
import onnxruntime as rt

from dataset import decode
from experiments.direction.followup import detector
from experiments.single.dataset import VAL, names

from .data import OUT
from .infer import model


def stats(times, draws, reference):
    median = float(np.median(times))
    delta = 100 * (median / float(np.median(reference)) - 1)
    ratios = np.median(times[draws], axis=(1, 2)) / np.median(reference[draws], axis=(1, 2))
    return {
        "p50_ms": median,
        "p95_ms": float(np.percentile(times, 95)),
        "change_pct": delta,
        "ci95_pct": np.percentile((ratios - 1) * 100, [2.5, 97.5]).tolist(),
        "over_3pct": bool(delta > 3),
    }


def run():
    seed = 54972
    frames = 160
    arms = ("stock", "balanced", "motion", "robust")
    if (OUT / "exploratory.json").exists():
        from time import sleep

        for _ in range(450):
            if (OUT / "extra.json").exists() and (OUT / "follow_wider.json").exists():
                break
            sleep(2)
        if not (OUT / "extra.json").exists():
            raise RuntimeError("Other workloads still active")
        arms += ("protected",)
    rounds = len(arms)
    rng = np.random.default_rng(seed)
    selected = rng.choice(names("val"), frames + 10, replace=False)
    with ZipFile(VAL) as z:
        images = [decode(z.read("WIDER_val/images/" + n)) for n in selected]
    from .follow import detector as protected

    nets = [
        protected() if k == "protected" else detector(k) if k == "balanced" else model(k) for k in arms
    ]
    for im in images[:10]:
        for net in nets:
            net(im)
    order = [rng.permutation(rounds) for _ in range(frames)]
    times = np.zeros((rounds, frames, rounds))
    counts = np.zeros_like(times)
    for r in range(rounds):
        for idx in rng.permutation(frames):
            im = images[10 + idx]
            for j in np.roll(order[idx], r):
                net = nets[j]
                begin = perf_counter_ns()
                rows = net(im)
                times[j, idx, r] = (perf_counter_ns() - begin) / 1e6
                counts[j, idx, r] = len(rows)
        print("round", r + 1, flush=True)
    if np.ptp(counts, axis=2).any():
        raise ValueError("Unstable results")
    draws = rng.integers(0, frames, (4000, frames))
    report = {
        "seed": seed,
        "frames": frames,
        "warm": 10,
        "rounds": rounds,
        "platform": platform.platform(),
        "onnxruntime": rt.__version__,
        "engine": "CoreML ALL, CPU fallback, ORT one thread",
    }
    for j, k in enumerate(arms):
        report[k] = {
            **stats(times[j], draws, times[0]),
            "mean_detections": float(counts[j].mean()),
            "vs_balanced": stats(times[j], draws, times[1]),
            "vs_motion": stats(times[j], draws, times[2]),
        }
    (OUT / "timing.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
