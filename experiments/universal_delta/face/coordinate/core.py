"""Real local detect call latency, using the deployed Core ML with fallback path."""

from __future__ import annotations

import gc
import subprocess
import sys
from itertools import islice
from time import perf_counter_ns

import cv2
import numpy as np

from app import DetectionOnly
from experiments.selective import responses

from ...common import digest, read, save
from . import prepare, timing, transfer

KEYS = ("yunet", "scrfd05", "yolo8n", "m6s", "scrfd34plain", "y7")
VARIANTS = ("delta-base", "delta-plain", "delta-folded", "delta-grid")
FILE = prepare.REPORT / "coreml.json"
ROOT = prepare.WORK / "coreml_release"


def one(k):
    cv2.setNumThreads(1)
    frames = [im for _, im in islice(responses.images("real"), 16)]
    nets = [DetectionOnly(k, v, 0.5, True) for v in VARIANTS]
    for im in frames[:3]:
        for net in nets:
            net.analyze(im)
    rng = np.random.default_rng(72072 + KEYS.index(k))
    schedule = []
    for r in range(3):
        for q in rng.permutation(16).reshape(4, 4):
            order = rng.permutation(4)[timing.SQUARE[rng.permutation(4)]]
            schedule.extend(
                (r, j, m.tolist()) for j, m in zip(q.tolist(), order, strict=True)
            )
    t = np.empty((len(schedule), 4))
    counts = np.zeros(t.shape, int)
    for i, (_, f, ids) in enumerate(schedule):
        for a in ids:
            before = perf_counter_ns()
            out = nets[a].analyze(frames[f])
            t[i, a] = (perf_counter_ns() - before) / 1.0e6
            counts[i, a] = len(out)
    if t.min() <= 0.0 or np.max(counts) <= 0:
        raise ValueError("Invalid measurements")
    assert all(
        np.array_equal(np.bincount([s[-1][j] for s in schedule]), np.full(4, 12))
        for j in range(4)
    )
    save(
        ROOT / (k + ".json"),
        {
            "version": digest(__file__),
            "schedule": schedule,
            "ms": t.tolist(),
            "detections": counts.tolist(),
            "input": digest(prepare.LOCK),
            "decoder": digest(transfer.__file__),
        },
        once=True,
    )
    print(k, np.median(t, axis=0).round(3), flush=True)
    gc.collect()


def main():
    results = {}
    for k in KEYS:
        path = ROOT / (k + ".json")
        if not path.is_file():
            subprocess.run(
                [sys.executable, "-B", "-u", "-m", __spec__.name, k], check=True
            )
        p = read(path)
        if (
            p["version"] != digest(__file__)
            or p["decoder"] != digest(transfer.__file__)
            or p["input"] != digest(prepare.LOCK)
        ):
            raise ValueError("Incomplete timing metadata")
        array = np.array(p["ms"])
        rank = np.argsort([t[1] for t in p["schedule"]]).reshape(16, 3)
        draw = np.random.default_rng(51024).integers(16, size=(4000, 16))
        results[k] = {}
        for i, arm in enumerate(VARIANTS):
            obs = array[:, i]
            fraction = obs / array[:, 0]
            b = np.median(fraction[rank[draw]], axis=(1, 2))
            results[k][arm] = {
                "p50": float(np.median(obs)),
                "p95": float(np.quantile(obs, 0.95)),
                "paired": float(np.median(fraction)),
                "interval": np.quantile(b, [0.025, 0.975]).tolist(),
                "rate_per_second": float(1000 / np.mean(obs)),
            }
    machine = timing.machine()
    machine.update(
        provider="Core ML with CPU fallback", seed=72072, code=digest(__file__)
    )
    save(
        FILE,
        {
            "machine": machine,
            "models": results,
            "scope": "Actual DetectionOnly.analyze calls on 16 reused WIDER fit images x 3. Randomized Williams square per four images. Excludes camera, model startup, I/O, presentation, identity and age. Reciprocal mean wall time is not measured camera frame rate.",
        },
        once=True,
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    elif sys.argv[1] in KEYS:
        one(sys.argv[1])
    else:
        raise ValueError("Unknown timing unit")
