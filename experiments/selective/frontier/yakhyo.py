"""Original Yakhyo SCRFD re-training release, 640px single-pass transfer adapter."""

from pathlib import Path

import numpy as np
import onnx

from engine import cv2, letterbox
from experiments.frontier.runtime import Session

from .audit import DATA, digest, graph, inspect
from .six import FLOOR, PIVOT, fold, mix, rule, transform_rows

KEYS = ("ys05", "ys25", "ys10")
SHA = {
    "ys05": "ab65b098c3cf4f41d77b64ee8b4364166f981392820011137bd53b5e5e091925",
    "ys25": "f1a55fb4f7406ddcfdf8e781eae232a518d449329f60ae5e4f169fbadbf6e333",
    "ys10": "479027021e80ac9d99ec8dd55ad0acf474d019a5550a9aef40d433e22a269e9b",
}
URL = {
    k: f"https://github.com/yakhyo/scrfd-pytorch/releases/download/weights/scrfd_{v}_kps.onnx"
    for k, v in zip(KEYS, ("500m", "2.5g", "10g"), strict=True)
}
__all__ = (
    "KEYS",
    "SHA",
    "URL",
    "capture",
    "compile_model",
    "inspect",
    "models",
    "replay",
)


def models():
    return {k: DATA / (k + ".onnx") for k in KEYS}


def source(key):
    p = models()[key]
    if digest(p) != SHA[key]:
        raise ValueError("Yakhyo SCRFD release hash mismatch")
    return p


def decode(out, r, x, y):
    loc, conf, kps = out
    if (loc.shape, conf.shape, kps.shape) != (
        (1, 16800, 4),
        (1, 16800, 1),
        (1, 16800, 10),
    ) or not all(np.isfinite(t).all() for t in out):
        raise ValueError("Unexpected combined SCRFD output")
    idx = np.flatnonzero(conf[0, :, 0] > FLOOR)
    level = np.searchsorted([12800, 16000], idx, side="right")
    stride = 8 << level
    offset = np.array([0, 12800, 16000])[level]
    gy, gx = np.divmod((idx - offset) // 2, 640 // stride)
    dist = loc[0, idx] * stride[:, None]
    a = np.empty((len(idx), 6), "f")
    a[:, :2] = np.column_stack([gx * stride, gy * stride]) - dist[:, :2]
    a[:, 2:4] = dist[:, :2] + dist[:, 2:4]
    a[:, :2] -= (x, y)
    a[:, :4] /= r
    a[:, 4] = conf[0, idx, 0]
    a[:, 5] = level
    return a


def capture(key, coreml=True, path=None):
    if key not in KEYS:
        raise ValueError(key)
    net = Session(key, 640, coreml, file=source(key) if path is None else Path(path))

    def run(image):
        canvas, r, x, y = letterbox(image, 640)
        blob = cv2.dnn.blobFromImage(canvas, 1 / 128, mean=(127.5,) * 3, swapRB=True)
        return decode(net.run(blob), r, x, y)

    return run


def replay(key, cache, theta):
    if key not in KEYS:
        raise ValueError(key)
    return transform_rows(cache, theta)


def compile_model(key, theta, dest):
    t = rule(theta)
    path = Path(dest)
    if path.resolve() in {p.resolve() for p in models().values()}:
        raise ValueError("Original is immutable")
    model = graph(source(key))
    params = {p.name: p for p in model.graph.initializer}
    for i, row in enumerate(t):
        cls = f"class_head.class_head.{i}"
        box = f"bbox_head.bbox_head.{i}"
        if list(params[cls + ".bias"].dims) != [2] or list(
            params[box + ".bias"].dims
        ) != [8]:
            raise ValueError("Unexpected SCRFD layout")
        fold(params, cls, (1 + row[4]) * np.eye(2), -row[4] * PIVOT)
        fold(params, box, mix(row, 2), 0)
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(model.SerializeToString())
    return path
