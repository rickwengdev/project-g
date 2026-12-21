"""Batch-one local inference. Never imports any evaluation annotations."""

from __future__ import annotations

import sys
from time import perf_counter

import numpy as np
import onnx
import onnxruntime as ort

from .sources import DATA, digest, sources

SIDES = {"xnano": 416, "xtiny": 416, "ytiny": 640}


def session(k, apple):
    src = DATA / (k + ".onnx")
    if digest(src) != sources()["models"][k]["sha256"]:
        raise ValueError("Weight mismatch")
    m = onnx.load(src, load_external_data=False)
    if (
        m.functions
        or len(m.graph.input) != 1
        or any(v.external_data for v in m.graph.initializer)
    ):
        raise ValueError("Unexpected external operator")
    onnx.checker.check_model(m)
    side = SIDES.get(k, 640)
    for i, v in enumerate(m.graph.input[0].type.tensor_type.shape.dim):
        want = (1, 3, side, side)[i]
        if v.dim_value and v.dim_value != want:
            raise ValueError("Not the pinned size")
        v.dim_value = want
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    opts.use_deterministic_compute = True
    providers = ["CPUExecutionProvider"]
    if apple:
        providers.insert(
            0,
            (
                "CoreMLExecutionProvider",
                {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"},
            ),
        )
    net = ort.InferenceSession(m.SerializeToString(), opts, providers=providers)
    if net.get_providers()[0] != (
        "CoreMLExecutionProvider" if apple else "CPUExecutionProvider"
    ):
        raise RuntimeError("Requested backend unavailable")
    net.disable_fallback()
    return net


def probe(k):
    side = SIDES.get(k, 640)
    a = np.random.default_rng(71).random((1, 3, side, side), dtype=np.float32)
    if k.startswith("x"):
        a *= 255.0

    def run(apple):
        net = session(k, apple)
        inp = {net.get_inputs()[0].name: a}
        values = net.run(None, inp)
        start = perf_counter()
        for _ in range(4):
            net.run(None, inp)
        if not all(np.isfinite(u).all() for u in values):
            raise ArithmeticError(k)
        print(
            k,
            apple,
            round((perf_counter() - start) * 250.0, 2),
            [u.shape for u in values],
            values[0][0, :2, :6].round(3).tolist(),
            flush=True,
        )
        return values

    cpu = run(False)
    apple = run(True)
    print(
        k,
        "peak",
        [float(np.max(abs(a - b))) for a, b in zip(cpu, apple, strict=True)],
        flush=True,
    )


if __name__ == "__main__":
    probe(sys.argv[1])
