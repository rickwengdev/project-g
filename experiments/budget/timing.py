"""Paired batch-one timing on identical decoded frames, without concurrent jobs."""

import gc
import json
import platform
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np
import onnxruntime as ort

from dataset import decode
from experiments.robust.timing import stats
from experiments.single.dataset import VAL, names

from .run import MODELS, OUT, PARENTS, ROOT, detector
from .study import verify

SEED = 624781


def run(coreml, frames, rounds):
    rng = np.random.default_rng(SEED)
    warmup = 8 if coreml else 3
    keys = rng.choice(names("val"), frames + warmup, replace=False)
    with ZipFile(VAL) as z:
        batch = [decode(z.read("WIDER_val/images/" + k)) for k in keys]
    models = list(MODELS)
    nets = [detector(k, coreml) for k in models]
    times = np.zeros((len(nets), frames, rounds))
    counts = np.zeros_like(times)
    for im in batch[frames:]:
        for net in nets:
            net(im)
    orders = [rng.permutation(len(nets)) for _ in range(frames)]
    for r in range(rounds):
        for i in rng.permutation(frames):
            frame = batch[i]
            for j in orders[i] if r % 2 == 0 else orders[i][::-1]:
                net = nets[j]
                start = perf_counter_ns()
                prediction = net(frame)
                times[j, i, r] = (perf_counter_ns() - start) * 1.0e-6
                counts[j, i, r] = len(prediction)
        print(
            coreml,
            r + 1,
            np.round(np.median(times[:, :, : r + 1], axis=(1, 2)), 3),
            flush=True,
        )
    if np.ptp(counts, axis=2).any():
        raise ValueError("Repeated runs changed detection count")
    backend = "coreml" if coreml else "cpu"
    np.savez(
        ROOT / f"timing_{backend}.npz",
        names=keys[:frames],
        arms=models,
        times=times,
        counts=counts,
    )
    draws = rng.integers(0, frames, (4000, frames))
    report = {
        "seed": SEED,
        "frames": frames,
        "rounds": rounds,
        "warmup": warmup,
        "provider": "Core ML ALL with CPU fallback"
        if coreml
        else "CPUExecutionProvider, single thread",
        "ms": {},
    }
    for j, k in enumerate(models):
        parent = PARENTS.get(k, "yolo5m")
        report["ms"][k] = {
            **stats(times[j], draws, times[models.index(parent)]),
            "relative_to": parent,
            "mean_kept": float(counts[j].mean()),
        }
    return report


def main():
    verify()
    result = {
        "platform": platform.platform(),
        "ort": ort.__version__,
        "scope": "Decoded frame to final detections with letterbox, preprocessing, network, decoding and NMS, batch one",
    }
    result["coreml"] = run(True, 96, 2)
    gc.collect()
    result["cpu"] = run(False, 24, 1)
    (OUT / "timing.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
