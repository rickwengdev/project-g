"""Official Meituan YOLOv6-Face M/L. Same 640 inputs, native 17-bin distance heads.

A path-free capture is an offline diagnostic with three raw regression taps.
Passing a path runs the stock single-output deployment graph. Neither adds
an operator to a deployed model. All learned changes are readout-only.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper as nh
from scipy.special import expit, logit, softmax

from engine import cv2, letterbox
from experiments.selective.frontier.audit import digest, graph
from experiments.selective.frontier.six import FLOOR, LOW, PIVOT, fold, rule
from experiments.selective.public.audit import measure
from experiments.selective.public.pg_models import download, sha

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
DATA = BASE / "data/selective/heavy"
OUT = BASE / "reports/selective/heavy"
KEYS = ("m6m", "m6l")
FILES = {key: DATA / (key + ".onnx") for key in KEYS}
URL = {
    k: f"https://github.com/meituan/YOLOv6/releases/download/0.3.1/yolov6{k[-1]}_face.onnx"
    for k in KEYS
}
SHA = {
    "m6m": "300938c36922003a556924db6b4dc7949d23d25337f6dc29a07fd3f6fef1fa11",
    "m6l": "d6e3bbf180590539d1664d97bf3a2105cdbc22c0a56a1cfa492cd519f248ae3d",
}
REFERENCE = {
    "m6m": "cd2327ca43ba35b31baca1bd699c5ee4d1ea6d5ca5320b808afcff7d9458bde2",
    "m6l": "c91db05e2a6171a67ff16d547bab9b0d93894b23a927cc7ff0781f2f2a67ee36",
}
BYTES = {"m6m": 99788187, "m6l": 227474875}
CHANNELS = {"m6m": 192, "m6l": 256}
SIDES = (80, 40, 20)
STRIDES = (8, 16, 32)
BINS = 17
K = np.arange(BINS, dtype="d")
NREG = 4 * BINS
FEATURES = 7 + NREG
ZERO = np.zeros((3, 5), "d")


def models():
    return dict(FILES)


def family(k):
    if k not in KEYS:
        raise KeyError(k)
    return "YOLOv6"


def origin(k):
    return {"url": URL[k], "sha256": SHA[k], "bytes": BYTES[k]}


def source(k):
    path = FILES[k]
    if path.stat().st_size != BYTES[k] or digest(path) != SHA[k]:
        raise ValueError("Unexpected official release " + k)
    return path


def fetch(k):
    DATA.mkdir(exist_ok=True, parents=True)
    return download(origin(k), FILES[k])


def _pinned_graph(k, path):
    """Reject any other edits, including to the last ten landmark channels."""
    m = graph(Path(path))
    kept = []
    for v in m.graph.initializer:
        if v.name.startswith(("detect.reg_preds.", "detect.cls_preds.")):
            old = nh.to_array(v).copy()
            if not np.isfinite(old).all():
                raise ValueError("Nonfinite readout")
            kept.append((v, old))
            masked = old.copy()
            masked[:NREG] = 0
            v.CopyFrom(nh.from_array(masked, v.name))
    if len(kept) != 12 or sha(m.SerializeToString()) != REFERENCE[k]:
        raise ValueError(
            "Unrecognized YOLOv6 M/L graph, parameter or landmark modification"
        )
    for v, a in kept:
        v.CopyFrom(nh.from_array(a, v.name))
    return m


def inspect(k, path=None):
    p = source(k) if path is None else Path(path)
    m = _pinned_graph(k, p)
    layout(k, m)
    del m
    result = measure(p.read_bytes())
    result.update(
        file_bytes=p.stat().st_size, sha256=digest(p), deconv=result["convtranspose"]
    )
    return result


def layout(k, m):
    """Check the actual projection and all grids before adding diagnostic taps."""
    g = m.graph
    if (
        len(g.input) != 1
        or len(g.output) != 1
        or (
            tuple(d.dim_value for d in g.input[0].type.tensor_type.shape.dim)
            != (1, 3, 640, 640)
            or tuple(d.dim_value for d in g.output[0].type.tensor_type.shape.dim)
            != (1, 8400, 16)
        )
    ):
        raise ValueError("Unexpected 640 release I/O")
    params = {v.name: v for v in g.initializer}
    np.testing.assert_array_equal(
        nh.to_array(params["detect.proj_conv.weight"]).reshape(-1), K
    )
    anchors = []
    for n in SIDES:
        y, x = np.indices((n, n))
        anchors.append(np.column_stack((x.ravel(), y.ravel())) + 0.5)
    np.testing.assert_array_equal(
        nh.to_array(params["anchor_points"]), np.vstack(anchors)
    )
    steps = np.repeat(STRIDES, [s * s for s in SIDES])
    scales = [v for v in g.initializer if tuple(v.dims) == (8400, 1)]
    if len(scales) != 6:
        raise ValueError("Stride tensors")
    for v in scales:
        np.testing.assert_array_equal(nh.to_array(v).ravel(), steps)
    taps = []
    for i, n in enumerate(SIDES):
        reg = f"detect.reg_preds.{i}"
        cls = f"detect.cls_preds.{i}"
        for base, channels in ((reg, 78), (cls, 1)):
            if list(params[base + ".weight"].dims) != [
                channels,
                CHANNELS[k],
                1,
                1,
            ] or list(params[base + ".bias"].dims) != [channels]:
                raise ValueError("Wrong head shape")
        (node,) = [
            node
            for node in g.node
            if node.op_type == "Conv" and node.input[1] == reg + ".weight"
        ]
        taps.append((node.output[0], n))
    return taps


def runtime(k, path, coreml, probe):
    p = Path(path)
    m = _pinned_graph(k, p)
    taps = layout(k, m)
    if coreml:
        # 'tensor' is a Core ML MLProgram reserved name. Only the in-memory
        # runtime copy is renamed. The pinned source and export remain native.
        writes = reads = 0
        for node in m.graph.node:
            for j, v in enumerate(node.input):
                if v == "tensor":
                    node.input[j] = "frontier_ltrb_raw"
                    reads += 1
            for j, v in enumerate(node.output):
                if v == "tensor":
                    node.output[j] = "frontier_ltrb_raw"
                    writes += 1
        if (writes, reads) != (1, 1):
            raise ValueError("Unexpected Core ML symbol layout")
    if probe:
        for name, n in taps:
            m.graph.output.append(
                onnx.helper.make_tensor_value_info(
                    name, onnx.TensorProto.FLOAT, [1, 78, n, n]
                )
            )
    onnx.checker.check_model(m)
    blob = m.SerializeToString()
    meta = {
        "file_sha256": digest(p),
        "runtime_sha256": sha(blob),
        "nodes": len(m.graph.node),
        "probe": probe,
        "outputs": [v.name for v in m.graph.output],
        "renamed_tensor": coreml,
        "onnx": onnx.__version__,
        "ort": ort.__version__,
    }
    del m
    if not coreml and not probe and meta["file_sha256"] != meta["runtime_sha256"]:
        raise ValueError("Deployment graph bytes changed")
    return blob, meta


def decode(output, scale):
    scores = output[0]
    if (
        len(output) not in (1, 4)
        or scores.shape != (1, 8400, 16)
        or not np.isfinite(scores).all()
        or not np.all(scores[0, :, 14] == 1)
    ):
        raise ValueError("Unexpected native output")
    ids = np.flatnonzero(scores[0, :, 15] > FLOOR)
    r, x, y = scale
    values = scores[0, ids]
    rows = np.empty((len(ids), FEATURES if len(output) == 4 else 6), "f")
    rows[:, :4] = values[:, :4]
    rows[:, :2] -= 0.5 * rows[:, 2:4]
    rows[:, :2] -= (x, y)
    rows[:, :4] /= r
    rows[:, 4] = values[:, 15]
    level = np.searchsorted([6400, 8000], ids, side="right")
    rows[:, 5] = level
    if len(output) == 4:
        rows[:, 6] = (8 << level) / r
        for i, (head, n, offset) in enumerate(
            zip(output[1:], SIDES, (0, 6400, 8000), strict=True)
        ):
            if head.shape != (1, 78, n, n):
                raise ValueError("Expected 68 distance logits and 10 landmarks")
            keep = np.flatnonzero(level == i)
            rows[keep, 7:] = head[0, :NREG].reshape(NREG, -1).T[ids[keep] - offset]
    if not np.isfinite(rows).all():
        raise ValueError("Invalid sparse output")
    return rows


class Detector:
    def __init__(self, k, path, coreml, probe):
        blob, self.metadata = runtime(k, path, coreml, probe)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        providers = ["CPUExecutionProvider"]
        if coreml:
            providers.insert(
                0,
                (
                    "CoreMLExecutionProvider",
                    {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"},
                ),
            )
        self.net = ort.InferenceSession(blob, opts, providers=providers)
        self.net.disable_fallback()
        self.metadata["providers"] = self.net.get_providers()
        if self.net.get_providers()[0] != (
            "CoreMLExecutionProvider" if coreml else "CPUExecutionProvider"
        ):
            raise RuntimeError("Requested provider unavailable")
        self.name = self.net.get_inputs()[0].name

    def run(self, blob):
        return self.net.run(None, {self.name: blob})

    def __call__(self, image):
        canvas, r, x, y = letterbox(image, 640, 114)
        return decode(
            self.run(cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True)), (r, x, y)
        )


def capture(k, path=None, coreml=True):
    return Detector(
        k, source(k) if path is None else Path(path), coreml, probe=path is None
    )


@lru_cache(maxsize=2)
def basis(bins=BINS):
    """Generalize the existing paired-edge DFL projection to 17 bins.

    Keep the same synthetic distance prior and seed as the archived 16-bin
    operator. The extra physical bin participates in softmax and projection.
    """
    if bins not in (16, 17):
        raise ValueError("Unsupported head width")
    rng = np.random.default_rng(730301)
    n = 8192
    k = np.arange(bins, dtype="d")
    mid = np.exp(rng.uniform(np.log(0.6), np.log(12), size=(n, 1)))
    frac = rng.uniform(-0.55, 0.55, size=(n, 1))
    mu = (mid * np.column_stack((1 + frac, 1 - frac))).clip(0.15, 14.85)
    sigma = np.exp(rng.uniform(np.log(0.35), np.log(2.25), size=(n, 2)))
    power = rng.choice([1.0, 2.0], size=(n, 2))
    z = (
        -(np.abs((k - mu[:, :, None]) / sigma[:, :, None]) ** power[:, :, None])
        / power[:, :, None]
    )
    z = z.clip(-16, 0) + rng.normal(0, 0.13, z.shape)
    p = softmax(z, axis=2)
    means = p @ k
    grad = p[:, 0] * (k - means[:, :1]) / means.sum(1, keepdims=True).clip(0.5)
    z -= z.mean(2, keepdims=True)
    feat = np.column_stack(
        ((grad[:, :, None] * z.reshape(-1, 1, 2 * bins)).reshape(n, -1), grad)
    )
    dist = np.abs(k[:, None] - k[None, :])
    reg = np.r_[np.tile(1 + dist**2, (1, 2)).ravel() * 0.00012, np.full(bins, 0.00001)]
    v = np.linalg.solve(feat.T @ feat / n + np.diag(reg), feat.mean(0))
    blocks = v[:-bins].reshape(bins, 2, bins)
    blocks -= blocks.mean(2, keepdims=True)
    return blocks[:, 0], blocks[:, 1], v[-bins:]


@lru_cache(maxsize=256)
def _projection(values):
    theta = np.frombuffer(values, dtype="d").reshape(3, 5)
    local, cross, bias = basis()
    transforms = []
    for row in theta:
        half = 0.5 * np.expm1(row[2:4])
        gains = np.r_[half - row[:2], half + row[:2]]
        m = np.eye(NREG)
        for side, gain in enumerate(gains):
            i = slice(side * BINS, (side + 1) * BINS)
            other = (side + 2) % 4
            j = slice(other * BINS, (other + 1) * BINS)
            m[i, i] += gain * local
            m[i, j] += gain * cross
        transforms.append((m, (gains[:, None] * bias).ravel()))
    return tuple(transforms)


def replay(k, raw, t=ZERO):
    family(k)
    theta = rule(t)
    data = np.asarray(raw, dtype="f")
    if (
        data.ndim != 2
        or data.shape[1] not in (6, FEATURES)
        or not np.isfinite(data).all()
    ):
        raise ValueError(
            "Expected finite six-column deployment or 75-column diagnostic rows"
        )
    out = data[:, :6].copy()
    if len(out) and theta[:, :4].any():
        if data.shape[1] != FEATURES:
            raise ValueError("Geometric replay requires 68 original DFL logits")
        for level, (m, b) in enumerate(_projection(theta.tobytes())):
            ix = np.flatnonzero(out[:, 5] == level)
            if not len(ix) or not theta[level, :4].any():
                continue
            z = data[ix, 7:].astype("d")
            new = (z @ m.T + b).reshape(-1, 4, BINS)
            shift = (softmax(new, axis=2) - softmax(z.reshape(-1, 4, BINS), axis=2)) @ K
            delta = shift * data[ix, 6:7]
            out[ix, :2] -= delta[:, :2]
            out[ix, 2:4] += delta[:, :2] + delta[:, 2:]
    if len(out) and theta[:, 4].any():
        rho = theta[out[:, 5].astype(int), 4]
        ix = np.flatnonzero(rho != 0)
        z = logit(data[ix, 4].astype("d"))
        out[ix, 4] = expit((1 + rho[ix]) * z - rho[ix] * PIVOT)
    return out[out[:, 4] > LOW]


def compiled(k, t, dest):
    target = Path(dest)
    if target.resolve() in {p.resolve() for p in FILES.values()}:
        raise ValueError("Refusing to overwrite a release")
    theta = rule(t)
    src = source(k)
    if not theta.any():
        return src
    m = _pinned_graph(k, src)
    layout(k, m)
    params = {p.name: p for p in m.graph.initializer}
    for i, (mat, b) in enumerate(_projection(theta.tobytes())):
        if theta[i, :4].any():
            fold(params, f"detect.reg_preds.{i}", mat, b)
        if theta[i, 4]:
            fold(
                params,
                f"detect.cls_preds.{i}",
                np.array([[1 + theta[i, 4]]]),
                -theta[i, 4] * PIVOT,
            )
    onnx.checker.check_model(m)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmpdir:
        tmp = Path(tmpdir) / "pending.onnx"
        onnx.save(m, tmp)
        os.replace(tmp, target)
    return target


compile_model = compiled


if __name__ == "__main__":
    for key in KEYS:
        p = fetch(key)
        print(key, p.stat().st_size, digest(p))
