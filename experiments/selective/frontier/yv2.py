"""YOLO-FaceV2 public clibdev v1.0.0 graph with real stride 4, 8 and 16 heads.

The adapter reads verified decoded xywh, logits and grid ordering from the
same ONNX invocation. Geometry replay is an analysis path. The deployed
variant requires only changed output tensors, not a new network branch.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper as nh
from scipy.special import expit

from engine import cv2, letterbox
from experiments.adapt.project import _anchor_projection
from experiments.frontier.runtime import Session

from .audit import DATA, digest, graph, inspect
from .six import FLOOR, LOW, PIVOT, rule

KEYS = ("yv2",)
URL = {
    "yv2": "https://github.com/clibdev/YOLO-FaceV2/releases/download/1.0.0/yolo-facev2.onnx"
}
SHA = {"yv2": "8ad769e4e9fd5869baa4243367e041df901a228e121a1602deec85074d2bd7ed"}
STRIDES = np.array([4, 8, 16], "f")
ANCHORS = np.array(
    [
        [[19.203125, 16.0], [24.1875, 20.15625], [30.484375, 25.40625]],
        [[38.40625, 32.0], [48.375, 40.3125], [60.96875, 50.8125]],
        [[76.8125, 64.0], [96.75, 80.625], [121.9375, 101.5625]],
    ],
    "f",
)
SIZES = (160, 80, 40)
ENDS = np.cumsum([3 * v * v for v in SIZES])
__all__ = (
    "ANCHORS",
    "KEYS",
    "SHA",
    "STRIDES",
    "URL",
    "capture",
    "compile_model",
    "inspect",
    "models",
    "replay",
)


def models():
    return {"yv2": DATA / "yv2.onnx"}


def source(key):
    p = models()[key]
    if digest(p) != SHA[key]:
        raise ValueError("Mismatched YOLO-FaceV2 release")
    return p


def check_layout(m):
    params = {p.name: p for p in m.graph.initializer}
    constant = {
        n.name: nh.to_array(n.attribute[0].t)
        for n in m.graph.node
        if n.op_type == "Constant" and n.attribute[0].name == "value"
    }
    for i, j in enumerate((1589, 1620, 1651)):
        np.testing.assert_array_equal(
            nh.to_array(params[f"onnx::Mul_{j}"]).reshape(3, 2), ANCHORS[i]
        )
        if constant[f"/model.34/Constant_{8 + 72 * i}"].item() != STRIDES[i]:
            raise ValueError("Mismatched head stride")
        if list(params[f"model.34.m.{i}.bias"].dims) != [18]:
            raise ValueError("Mismatched output width")
    if len(m.graph.input) != 1 or len(m.graph.output) != 4:
        raise ValueError("Mismatched topology")


def decode(out, r, x, y):
    det = out[0][0]
    if det.shape != (100800, 6) or len(out) != 4 or not np.isfinite(det).all():
        raise ValueError("Unexpected YOLO-FaceV2 output")
    score = det[:, 4] * det[:, 5]
    ids = np.flatnonzero(score > FLOOR)
    levels = np.searchsorted(ENDS[:-1], ids, side="right")
    a = np.zeros((len(ids), 18), "f")
    a[:, :4] = det[ids, :4]
    a[:, :2] -= 0.5 * a[:, 2:4]
    a[:, :2] -= (x, y)
    a[:, :4] /= r
    a[:, 4] = score[ids]
    a[:, 5] = levels
    a[:, 9:12] = [r, x, y]
    for i, n in enumerate(SIZES):
        if out[i + 1].shape != (1, 3, n, n, 6):
            raise ValueError("Mismatched stride or anchor count")
        rows = np.flatnonzero(levels == i)
        local = ids[rows] - (ENDS[i - 1] if i else 0)
        anchor, resid = np.divmod(local, n * n)
        gy, gx = np.divmod(resid, n)
        a[rows, 6:9] = np.column_stack((anchor, gx, gy))
        a[rows, 12:] = out[i + 1][0, anchor, gy, gx]
    if not np.isfinite(a).all():
        raise ValueError("Non-finite detector output")
    return a


def capture(key, coreml=True, path=None):
    if key not in KEYS:
        raise KeyError(key)
    net = Session(key, 640, coreml, file=source(key) if path is None else Path(path))

    def run(im):
        canvas, r, x, y = letterbox(im, 640, 114)
        out = net.run(cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True))
        return decode(out, r, x, y)

    return run


@lru_cache(maxsize=256)
def _affine(raw):
    t = np.frombuffer(raw, dtype="d").reshape(3, 5)
    q = ANCHORS.astype("d") * t[:, None, :2] / STRIDES[:, None, None]
    if np.max(abs(q)) >= 1 or np.max(np.exp(0.5 * t[:, 2:4])) >= 2:
        raise ValueError("Requested center displacement or scale outside anchor domain")
    center, width = _anchor_projection(q, t[:, None, 2:4])
    matrix = np.broadcast_to(np.eye(6), (3, 3, 6, 6)).copy()
    bias = np.zeros((3, 3, 6), "d")
    for j in (0, 1):
        c = center.reshape(3, *q.shape)[..., j]
        w = width.reshape(2, *q.shape)[..., j]
        matrix[:, :, j, j] = c[0]
        matrix[:, :, j, j + 2] = c[1]
        bias[:, :, j] = c[2]
        matrix[:, :, j + 2, j + 2] = w[0]
        bias[:, :, j + 2] = w[1]
    matrix[:, :, 4, 4] = 1 + t[:, None, 4]
    bias[:, :, 4] = -t[:, None, 4] * PIVOT
    return matrix, bias


def reencode(cache, theta):
    t = rule(theta)
    a = np.asarray(cache, dtype="f")
    if a.ndim != 2 or a.shape[1] != 18:
        raise ValueError("Expected N x 18 raw anchor features")
    out = a[:, :6].copy()
    if not len(a):
        return out
    matrix, bias = _affine(t.tobytes())
    level = a[:, 5].astype("i")
    anchor = a[:, 6].astype("i")
    logits = (
        np.einsum("nik,nk->ni", matrix[level, anchor], a[:, 12:]) + bias[level, anchor]
    ).astype("f")
    v = expit(logits)
    wh = (2 * v[:, 2:4]) ** 2 * ANCHORS[level, anchor]
    center = (2 * v[:, :2] - 0.5 + a[:, 7:9]) * STRIDES[level, None]
    out[:, :2] = center - 0.5 * wh - a[:, 10:12]
    out[:, 2:4] = wh
    out[:, :4] /= a[:, 9:10]
    out[:, 4] = v[:, 4] * v[:, 5]
    return out


def replay(key, cache, theta):
    if key not in KEYS:
        raise KeyError(key)
    t = rule(theta)
    a = np.asarray(cache, "f")
    if not t.any():
        return a[a[:, 4] > LOW, :6].copy()
    rows = reencode(a, t)
    if not t[:, :4].any():
        rows[:, :4] = a[:, :4]
    unchanged = t[a[:, 5].astype("i"), 4] == 0
    rows[unchanged, 4] = a[unchanged, 4]
    return rows[rows[:, 4] > LOW]


def compile_model(key, theta, dest):
    t = rule(theta)
    p = Path(dest)
    if p.resolve() == source(key).resolve():
        raise ValueError("Refusing to overwrite the source")
    m = graph(source(key))
    check_layout(m)
    params = {v.name: v for v in m.graph.initializer}
    affine, offset = _affine(t.tobytes())
    for i in range(3):
        for field in ["weight", "bias"]:
            v = params[f"model.34.m.{i}.{field}"]
            old = nh.to_array(v)
            value = affine[i] @ old.reshape(3, 6, -1).astype("d")
            if field == "bias":
                value[:, :, 0] += offset[i]
            new = value.reshape(old.shape).astype("f")
            if not np.isfinite(new).all():
                raise ValueError("Nonfinite coefficients")
            if not np.array_equal(new, old):
                v.CopyFrom(nh.from_array(new, v.name))
    onnx.checker.check_model(m)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(m.SerializeToString())
    return p
