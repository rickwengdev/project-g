"""Single-thread, block-counterbalanced 640 CPU latency. No gallery or camera."""

from __future__ import annotations

import gc
import platform
import subprocess
from itertools import islice
from time import perf_counter_ns

import cv2
import numpy as np
import onnxruntime as ort

from experiments.l4.common import finish
from experiments.selective import models, responses
from experiments.selective.delta.geometry import apply
from experiments.selective.public import pg_models as pg
from experiments.selective.public import pg_worker

from ...common import digest, read, save
from .. import build
from .. import calibrate as cal
from . import prepare, transfer

OUT = prepare.REPORT / "timing.json"
WORK = prepare.WORK / "timing"
SEED = 309457
SQUARE = np.array([[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]])
ARMS = ("base", "static_post", "folded", "relocated")
PARTS = ("preprocess", "network", "decode_nms", "total")


def machine():
    chip = platform.machine()
    if platform.system() == "Darwin":
        chip = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    return {
        "chip": chip,
        "os": platform.platform(),
        "onnxruntime": ort.__version__,
        "cv2": cv2.__version__,
        "provider": "CPUExecutionProvider",
        "cpu_threads": 1,
        "batch_size": 1,
        "side": 640,
        "warmup_per_arm": 3,
        "frames": 16,
        "repetitions": 3,
        "seed": SEED,
        "code": digest(__file__),
        "lock": digest(prepare.LOCK),
    }


def measure(k, frames, entry, metadata, seed):
    path = WORK / (k + ".json")
    if path.exists():
        a = read(path)
        if a["host"] != metadata:
            raise ArithmeticError("Timing provenance differs")
        return a
    files = {
        "base": models.FILES[k],
        "folded": build.physical(k, entry),
        "relocated": transfer.resolve(k),
    }
    conf = transfer.records()[k]
    fixed = transfer.layout.decoder(conf, conf["recipe"])
    nets = {}
    for a, p in files.items():
        expected = (
            conf["source"]
            if a == "base"
            else conf["output"]
            if a == "relocated"
            else entry["output"]["sha256"]
        )
        if digest(p) != expected:
            raise ValueError("Unmatched benchmark graph")
        if a == "relocated" and p == files["base"]:
            nets[a] = nets["base"]
        else:
            engine, provider = pg_worker.session(str(p), False)
            if provider["provider"] != "CPUExecutionProvider":
                raise ValueError("CPU benchmark only")
            nets[a] = (engine, engine.get_inputs()[0].name)
    nets["static_post"] = nets["base"]
    plain = entry["coeff"]["constant4"][0]

    def timed(im, arm):
        net, input_name = nets[arm]
        start = perf_counter_ns()
        canvas, geom = pg.center(im)
        x = pg.blob(canvas, conf["mode"], geom)
        before = perf_counter_ns()
        result = net.run(None, {input_name: x})
        done = perf_counter_ns()
        if arm == "relocated":
            geom = transfer.layout.geometry(geom, conf["recipe"])
            rows = pg.decode(fixed, result, geom)
        else:
            rows = pg.decode(conf, result, geom)
        output = finish(np.column_stack((rows, np.zeros(len(rows), "f"))))[:, :5]
        if arm == "static_post":
            output = apply(output, plain)
        end = perf_counter_ns()
        return np.array(
            [before - start, done - before, end - done, end - start]
        ) / 1.0e6, len(output)

    for im in frames[:3]:
        for a in ARMS:
            timed(im, a)
    rng = np.random.default_rng(seed)
    design = []
    for rep in range(3):
        order = rng.permutation(len(frames))
        for i in range(0, len(frames), 4):
            square = rng.permutation(4)[SQUARE[rng.permutation(4)]]
            design.extend(
                (rep, j, v.tolist())
                for j, v in zip(order[i : i + 4].tolist(), square, strict=True)
            )
    durations = np.zeros((len(design), len(ARMS), len(PARTS)))
    sizes = np.zeros((len(design), len(ARMS)), int)
    for i, (_, j, order) in enumerate(design):
        for a in order:
            durations[i, a], sizes[i, a] = timed(frames[j], ARMS[a])
    if not (durations > 0).all():
        raise ArithmeticError("Nonpositive measurement")
    result = {
        "host": metadata,
        "schedule": design,
        "ms": durations.tolist(),
        "outputs": sizes.tolist(),
    }
    save(path, result, once=True)
    return result


def analyze(raw):
    values = np.asarray(raw["ms"])
    n, arms, _ = values.shape
    order = np.argsort([x[1] for x in raw["schedule"]])
    if not all(
        np.array_equal(
            np.bincount([s[-1][i] for s in raw["schedule"]]), np.full(arms, n // arms)
        )
        for i in range(arms)
    ):
        raise ValueError("Position imbalance")
    units = order.reshape(16, 3)
    draw = np.random.default_rng(SEED + 38).integers(0, 16, size=(4000, 16))
    rows = {}
    for i, a in enumerate(ARMS):
        v = values[:, i]
        rates = v[:, -1] / values[:, 0, -1]
        estimates = np.median(rates[units[draw]], axis=(1, 2))
        rows[a] = {
            "median_ms": dict(zip(PARTS, np.median(v, axis=0).tolist(), strict=True)),
            "p95_ms": float(np.quantile(v[:, -1], 0.95)),
            "paired_ratio": float(np.median(rates)),
            "ratio_interval": np.quantile(estimates, [0.025, 0.975]).tolist(),
        }
    return rows


def main():
    cv2.setNumThreads(1)
    meta = machine()
    entries = read(cal.LOCK)["models"]
    keys = np.random.default_rng(SEED).permutation(sorted(entries)).tolist()
    frames = [im for _, im in islice(responses.images("real"), 16)]
    stats = {}
    for i, k in enumerate(keys):
        record = measure(k, frames, entries[k], meta, SEED + i + 1)
        stats[k] = analyze(record)
        print(
            k, [round(stats[k][a]["median_ms"]["total"], 2) for a in ARMS], flush=True
        )
        gc.collect()
    central = {
        a: np.quantile(
            [s[a]["paired_ratio"] for s in stats.values()], [0, 0.25, 0.5, 0.75, 1]
        ).tolist()
        for a in ARMS
    }
    save(
        OUT,
        {
            "host": meta,
            "models": stats,
            "ratios": central,
            "scope": "Interleaved four-condition Williams squares. Clock covers center resize through NMS, excluding file loading, compilation and camera. Medians of paired latency ratios, not a throughput guarantee. Percentile intervals over 16 repeated calibration frames only.",
        },
        once=True,
    )


if __name__ == "__main__":
    main()
