"""Independent paired deployment check. Do not run alongside inference workloads."""

import gc
import platform
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np
import onnxruntime as ort

from dataset import decode
from experiments.robust.data import digest
from experiments.robust.timing import stats
from experiments.single.dataset import VAL, names

from .build import verify
from .common import OUT, ROOT, save
from .deploy import detector
from .registry import FILES, LOCK

SEED = 920705


def main():
    verify()
    rng = np.random.default_rng(SEED)
    n = 48
    ids = rng.choice(names("val"), n + 5, replace=False)
    with ZipFile(VAL) as z:
        imgs = [decode(z.read("WIDER_val/images/" + name)) for name in ids]
    order = rng.permutation(n)
    draws = rng.integers(0, n, (4000, n))
    result = {}
    raw = {}
    models = rng.permutation(sorted(FILES)).tolist()
    for key in models:
        nets = [detector(key, arm, True) for arm in ["base", "zero"]]
        values = np.empty((2, n, 1))
        counts = np.empty((2, n))
        for frame in imgs[n:]:
            for net in nets:
                net(frame)
        for i, index in enumerate(order):
            frame = imgs[index]
            for arm in [1, 0] if i % 2 else [0, 1]:
                run = nets[arm]
                start = perf_counter_ns()
                r = run(frame)
                values[arm, index, 0] = (perf_counter_ns() - start) * 1.0e-6
                counts[arm, index] = len(r)
        result[key] = {
            label: {
                **stats(values[i], draws, values[0]),
                "kept": float(counts[i].mean()),
            }
            for i, label in enumerate(["base", "zero"])
        }
        raw[key] = values
        del run, net, nets
        gc.collect()
        print(
            key,
            round(result[key]["base"]["p50_ms"], 3),
            round(result[key]["zero"]["p50_ms"], 3),
            flush=True,
        )
    np.savez(ROOT / "timing.npz", **raw, frames=ids[:n])
    save(
        OUT / "timing.json",
        {
            "backend": "CoreML ALL with CPU fallback",
            "os": platform.platform(),
            "ort": ort.__version__,
            "seed": SEED,
            "frames": n,
            "warmup": 5,
            "design": "AB/BA by frame. Batch one, letterbox through decoded detections, no image file reads.",
            "lock": digest(LOCK),
            "models": result,
        },
    )


if __name__ == "__main__":
    main()
