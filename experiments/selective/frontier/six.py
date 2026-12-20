"""Official Meituan YOLOv6-face N/S, 640px, ltrb distances without DFL."""

import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper as nh
from scipy.special import expit, logit

from engine import cv2, letterbox
from experiments.frontier.runtime import Session

from .audit import DATA, digest, graph, transpose_cost

KEYS = ("m6n", "m6s")
SHA = {
    "m6n": "3378fdbb0c7e8b7057a8f8e2c3be9dfa5c7519b73f9399fc979ca45167f87445",
    "m6s": "6d062e273bb411f6f5d169a4bb1d47bb6df897a380af63c0839f155b58e54660",
}
URL = {
    k: f"https://github.com/meituan/YOLOv6/releases/download/0.3.1/yolov6{k[-1]}_face.onnx"
    for k in KEYS
}
FLOOR = 0.005
LOW = 0.05
PIVOT = float(logit(LOW))


def models():
    return {k: DATA / (k + ".onnx") for k in KEYS}


def source(key):
    p = models()[key]
    if digest(p) != SHA[key]:
        raise ValueError("Meituan release hash mismatch")
    return p


def inspect(path):
    p = Path(path)
    mac = transpose_cost(p)
    mac.update(nodes=len(graph(p).graph.node), file_bytes=p.stat().st_size)
    return mac


def runtime_graph(path):
    """Core ML reserves 'tensor'. Rename precisely one intermediate on an in-memory copy."""
    m = graph(path)
    old, new = "tensor", "frontier_ltrb_raw"
    writes = reads = 0
    for n in m.graph.node:
        if new in n.input or new in n.output:
            raise ValueError("Conflicting temporary value")
        for i, k in enumerate(n.input):
            if k == old:
                n.input[i] = new
                reads += 1
        for i, k in enumerate(n.output):
            if k == old:
                n.output[i] = new
                writes += 1
    for v in m.graph.value_info:
        if v.name == old:
            v.name = new
    if (writes, reads) != (1, 1):
        raise ValueError("Unexpected export, unable to rename Core ML reserved symbol")
    onnx.checker.check_model(m)
    return m


def session(key, coreml=True, path=None):
    file = source(key) if path is None else Path(path)
    if not coreml:
        return Session(key, 640, False, file=file)
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        p = Path(tmp) / "mlprogram.onnx"
        onnx.save(runtime_graph(file), p)
        return Session(key, 640, True, file=p)


def decode(out, r, x, y):
    arr = out[0]
    if (
        len(out) != 1
        or arr.shape != (1, 8400, 16)
        or not np.isfinite(arr).all()
        or not np.all(arr[0, :, 14] == 1)
    ):
        raise ValueError("Unexpected N/S YOLOv6-face output")
    ids = np.flatnonzero(arr[0, :, 15] > FLOOR)
    sel = arr[0, ids]
    a = np.empty((len(ids), 6), "f")
    a[:, :4] = sel[:, :4]
    a[:, :2] -= 0.5 * a[:, 2:4]
    a[:, :2] -= (x, y)
    a[:, :4] /= r
    a[:, 4] = sel[:, 15]
    a[:, 5] = np.searchsorted([6400, 8000], ids, side="right")
    return a


def capture(key, coreml=True, path=None):
    if key not in KEYS:
        raise ValueError(key)
    net = session(key, coreml, path)

    def run(image):
        canvas, r, x, y = letterbox(image, 640, 114)
        pred = net.run(cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True))
        return decode(pred, r, x, y)

    return run


def rule(theta):
    t = np.asarray(theta, "d")
    if t.shape != (3, 5) or not np.isfinite(t).all() or np.any(t[:, 4] <= -1):
        raise ValueError("Expected 3x5 finite transform and a positive score slope")
    return t


def transform_rows(cache, theta):
    t = rule(theta)
    a = np.asarray(cache, dtype="f")
    if a.ndim != 2 or a.shape[1] != 6:
        raise ValueError("Expected xywh, score, level")
    out = a.copy()
    if len(a) and t.any():
        u = t[a[:, 5].astype(int)]
        shift = u[:, :2]
        growth = np.expm1(u[:, 2:4])
        wh = a[:, 2:4].astype("d")
        out[:, :2] = a[:, :2] + wh * (shift - 0.5 * growth)
        out[:, 2:4] = wh * (1 + growth)
        changed = u[:, 4] != 0
        if changed.any():
            v = logit(a[changed, 4].astype("d"))
            out[changed, 4] = expit(v + (v - PIVOT) * u[changed, 4])
    return out[out[:, 4] > LOW]


def replay(key, cache, theta):
    if key not in KEYS:
        raise ValueError(key)
    return transform_rows(cache, theta)


def mix(row, count=1):
    """(left,top,right,bottom) linear update repeated per anchor."""
    a = np.eye(4 * count)
    for offset in range(0, 4 * count, 4):
        for j in (0, 1):
            k = offset + j
            half = 0.5 * np.expm1(row[j + 2])
            a[k, [k, k + 2]] += half - row[j]
            a[k + 2, [k, k + 2]] += half + row[j]
    return a


def fold(params, name, mat, offset):
    for part in ("weight", "bias"):
        t = params[name + "." + part]
        data = nh.to_array(t).copy()
        if len(data) < len(mat):
            raise ValueError("Output width")
        target = data[: len(mat)].reshape(len(mat), -1)
        value = mat @ target.astype("d")
        if part == "bias":
            value[:, 0] += offset
        target[:] = value
        if not np.isfinite(data).all():
            raise ValueError(name)
        if not np.array_equal(nh.to_array(t), data):
            t.CopyFrom(nh.from_array(data, t.name))


def compile_model(key, theta, dest):
    t = rule(theta)
    path = Path(dest)
    if path.resolve() in {p.resolve() for p in models().values()}:
        raise ValueError("Original is immutable")
    model = graph(source(key))
    params = {p.name: p for p in model.graph.initializer}
    for level, row in enumerate(t):
        cls = f"detect.cls_preds.{level}"
        box = f"detect.reg_preds.{level}"
        if list(params[cls + ".bias"].dims) != [1] or list(
            params[box + ".bias"].dims
        ) != [14]:
            raise ValueError("Unsupported score or box head")
        fold(params, cls, np.array([[1 + row[4]]]), -row[4] * PIVOT)
        fold(params, box, mix(row), 0)
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(model.SerializeToString())
    return path
