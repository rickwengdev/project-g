"""Synthetic decode, direct graph, DFL transport, CPU and Core ML parity."""

from __future__ import annotations

import argparse
import gc
import platform
import plistlib
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from scipy.special import softmax

from engine import letterbox
from experiments.adapt import project
from experiments.l4.build import audit
from experiments.selective.common import digest, save
from experiments.selective.fields import generate
from experiments.selective.public.pg_models import decode as public_decode

from . import models as m

THETA = np.array(
    [
        [0.008, -0.013, 0.027, -0.016, -0.03],
        [-0.012, 0.004, -0.014, 0.021, 0],
        [0.011, 0.015, 0.02, -0.035, -0.08],
    ],
    "d",
)


def version():
    record = {
        "machine": platform.machine(),
        "macos": platform.mac_ver()[0],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "available_providers": ort.get_available_providers(),
    }
    p = Path("/System/Library/Frameworks/CoreML.framework/Resources/Info.plist")
    if p.exists():
        d = plistlib.loads(p.read_bytes())
        record["CoreML"] = {
            k: d[k]
            for k in (
                "CFBundleShortVersionString",
                "CFBundleVersion",
                "DTPlatformVersion",
            )
        }
    return record


def synthetic():
    # Analytic fields and deterministic noise only. No image or annotation file.
    return [generate(i) for i in (1, 3, 5)] + [
        np.random.default_rng(7091).integers(0, 256, (317, 529, 3), "u1")
    ]


def probes():
    return [(*letterbox(a, 640, 114),) for a in synthetic()]


def raw_error(output):
    """Independent re-decode of all 8400 rows including landmarks, before score filtering."""
    pred = output[0][0]
    rebuilt = []
    for n, s, z in zip(m.SIDES, m.STRIDES, output[1:], strict=True):
        values = z[0].reshape(78, -1).T.astype("d")
        dist = softmax(values[:, :68].reshape(-1, 4, 17), axis=2) @ np.arange(
            17, dtype="d"
        )
        gy, gx = np.indices((n, n))
        a = np.column_stack((gx.ravel(), gy.ravel())) + 0.5
        low, high = a - dist[:, :2], a + dist[:, 2:]
        kps = values[:, 68:].reshape(-1, 5, 2) + a[:, None]
        rebuilt.append(
            np.column_stack(((low + high) * 0.5, high - low, kps.reshape(-1, 10))) * s
        )
    err = np.abs(np.vstack(rebuilt) - pred[:, :14])
    return [float(err[:, :4].max()), float(err[:, 4:].max())]


def compare(a, b):
    if a.shape != b.shape:
        raise ValueError(("Changed candidate count", len(a), len(b)))
    if not len(a):
        return np.zeros(2)
    np.testing.assert_array_equal(a[:, 5], b[:, 5])
    err = np.abs(a - b)
    return np.array([err[:, :4].max(), err[:, 4].max()])


def direct(k, path, coreml, inputs, cache, t, *, hold_landmarks=None):
    net = m.capture(k, path, coreml)
    maxima = np.zeros(2)
    kp_delta = 0.0
    n = 0
    for i, ((canvas, r, x, y), raw) in enumerate(zip(inputs, cache, strict=True)):
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True)
        out = net.run(blob)
        a = m.replay(k, raw, t)
        b = m.replay(k, m.decode(out, (r, x, y)), m.ZERO)
        got = public_decode({"decoder": "meituan"}, out, (r, x, y, 0, 0))
        np.testing.assert_array_equal(got, b[:, :5])
        maxima = np.maximum(maxima, compare(a, b))
        n += len(b)
        if hold_landmarks is not None:
            kp_delta = max(
                kp_delta, float(np.abs(out[0][0, :, 4:14] - hold_landmarks[i]).max())
            )
    if maxima[0] > 0.02 or maxima[1] > 0.0002 or kp_delta > 0.02 or n == 0:
        raise ValueError((k, coreml, maxima, kp_delta, n))
    return {
        "runtime": net.metadata,
        "admitted": n,
        "max_xywh_score": maxima.tolist(),
        "max_landmark_abs": kp_delta,
    }


def verify(k, coreml):
    src = m.source(k)
    inputs = probes()
    cache = []
    landmarks = []
    net = m.capture(k, coreml=coreml)
    err = np.zeros(2)
    for canvas, r, x, y in inputs:
        output = net.run(cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True))
        err = np.maximum(err, raw_error(output))
        cache.append(m.decode(output, (r, x, y)))
        landmarks.append(output[0][0, :, 4:14].copy())
    stats = {
        "source": m.origin(k),
        "probe": net.metadata,
        "synthetic_images": len(cache),
        "decoded_proposals": 8400 * len(cache),
        "sparse_rows": sum(map(len, cache)),
        "reconstructed_max_xywh_landmark": err.tolist(),
        "theta": THETA.tolist(),
    }
    if err.max() > 0.02:
        raise ValueError((k, "decoder mismatch", err))
    del net
    gc.collect()
    stats["original"] = direct(
        k, src, coreml, inputs, cache, m.ZERO, hold_landmarks=landmarks
    )
    if not coreml:
        a = ort.SessionOptions()
        a.intra_op_num_threads = a.inter_op_num_threads = 1
        raw = cv2.dnn.blobFromImage(inputs[0][0], 1 / 255, swapRB=True)
        results = []
        for rename in [False, True]:
            b, _ = m.runtime(k, src, rename, False)
            cpu = ort.InferenceSession(b, a, providers=["CPUExecutionProvider"])
            results.append(cpu.run(None, {"images": raw})[0])
            del b, cpu
        np.testing.assert_array_equal(*results)
        stats["rename_cpu_exact"] = True
        stats["before"] = m.inspect(k, src)
    with TemporaryDirectory(dir=m.DATA) as d:
        path = Path(d) / "synthetic.onnx"
        if m.compiled(k, m.ZERO, path) != src or path.exists():
            raise ValueError("Refusal did not preserve source path")
        m.compiled(k, THETA, path)
        if not coreml:
            stats["changes"] = audit(src, path)
            stats["after"] = m.inspect(k, path)
            for field in (
                "all_shape_digest",
                "nodes",
                "conv_mac",
                "convtranspose_mac",
                "matmul_mac",
                "total_mac",
            ):
                if stats["before"][field] != stats["after"][field]:
                    raise ValueError(field)
        stats["folded"] = direct(
            k, path, coreml, inputs, cache, THETA, hold_landmarks=landmarks
        )
    print(
        k,
        "coreml" if coreml else "cpu",
        stats["sparse_rows"],
        stats["folded"]["max_xywh_score"],
        flush=True,
    )
    return stats


def run(coreml=False):
    cv2.setNumThreads(1)
    for a, b in zip(project._basis(), m.basis(16), strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
    result = {
        "scope": "Four synthetic BGR images, native DFL reconstruction, no benchmark data.",
        "backend": "coreml" if coreml else "cpu",
        "versions": version(),
        "legacy_16_bin_control": True,
        "17_bin_projection": True,
        "source_sha256": digest(Path(m.__file__)),
        "test_sha256": digest(Path(__file__)),
        "models": {},
    }
    for key in m.KEYS:
        result["models"][key] = verify(key, coreml)
        save(m.OUT / ("verify_" + result["backend"] + ".json"), result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--coreml", action="store_true")
    run(p.parse_args().coreml)
