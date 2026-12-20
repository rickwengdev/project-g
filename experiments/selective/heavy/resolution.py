"""Resize only spatial metadata and decoder lattices for pinned convolutional graphs.

Independent of the local application. Input sizes are (height, width).
No batch inflation, detector changes, training data or evaluation labels.
"""

from __future__ import annotations

import hashlib

import numpy as np
import onnx
from onnx import numpy_helper as nh
from scipy.special import expit

DIGEST = {
    "y7": "dfc48fa65e6b8f1ce645f2dc9080bfd993b5df1d5c0708cad057cf632190061d",
    "m6l": "d6e3bbf180590539d1664d97bf3a2105cdbc22c0a56a1cfa492cd519f248ae3d",
    "m6m": "300938c36922003a556924db6b4dc7949d23d25337f6dc29a07fd3f6fef1fa11",
}
BASE_MAC = {"y7": 51714562400, "m6l": 78990600000, "m6m": 34942344000}
ANCHOR = np.array(
    [
        [[4, 5], [6, 8], [10, 12]],
        [[15, 19], [23, 30], [39, 52]],
        [[72, 97], [123, 164], [209, 297]],
    ],
    dtype="f",
)
STRIDES = (8, 16, 32)


def _layout(height, width):
    if (
        min(height, width) < 64
        or height % 32
        or width % 32
        or max(height, width) > 4096
    ):
        raise ValueError("Expected side lengths divisible by 32 between 64 and 4096")
    return [(height // s, width // s) for s in STRIDES]


def _shape(t, shape):
    d = t.type.tensor_type.shape.dim
    if len(d) != len(shape):
        raise ValueError(t.name)
    for dim, v in zip(d, shape, strict=True):
        dim.dim_value = int(v)


def _meituan(g, sizes):
    anchors = []
    for h, w in sizes:
        y, x = np.indices((h, w))
        anchors.append(np.column_stack((x.ravel(), y.ravel())).astype("f") + 0.5)
    counts = [h * w for h, w in sizes]
    total = sum(counts)
    stride = np.repeat(STRIDES, counts).astype("f")[:, None]
    changes = []
    reshape_inputs = {node.input[1] for node in g.node if node.op_type == "Reshape"}
    for t in g.initializer:
        if t.name in reshape_inputs:
            value = nh.to_array(t).copy()
            if not (value.ndim == 1 and value[-1] in (6400, 1600, 400)):
                raise ValueError("Unexpected shape constant")
            value[-1] = counts[(6400, 1600, 400).index(value[-1])]
        elif t.name == "anchor_points":
            value = np.vstack(anchors)
        elif tuple(t.dims) == (8400, 1):
            np.testing.assert_array_equal(
                nh.to_array(t).ravel(), np.repeat(STRIDES, [6400, 1600, 400])
            )
            value = stride
        elif tuple(t.dims) == (1, 8400, 1):
            if not np.all(nh.to_array(t) == 1):
                raise ValueError("Unexpected objectness prior")
            value = np.ones((1, total, 1), "f")
        else:
            continue
        t.CopyFrom(nh.from_array(value, t.name))
        changes.append(t.name)
    if len(changes) != 20:
        raise ValueError(
            "Expected 12 shapes, one grid, six stride vectors and one constant"
        )
    _shape(g.output[0], (1, total, 16))
    return changes


def resize(k, source, height, width, *, coreml=False, expected_sha256=None):
    """Original ONNX bytes -> a compatible fixed-shape FP32 execution graph."""
    checksum = hashlib.sha256(source).hexdigest()
    if k not in DIGEST or checksum != (expected_sha256 or DIGEST[k]):
        raise ValueError("Unexpected source weights")
    sizes = _layout(height, width)
    model = onnx.load_model_from_string(source)
    g = model.graph
    if len(g.input) != 1 or any(t.external_data for t in g.initializer):
        raise ValueError("Unexpected graph storage")
    _shape(g.input[0], (1, 3, height, width))
    del g.value_info[:]
    if k == "y7":
        changed = []
        for out, (h, w) in zip(g.output, sizes, strict=True):
            _shape(out, (1, 3, h, w, 6))
    else:
        changed = _meituan(g, sizes)
        if coreml:
            reads = writes = 0
            for n in g.node:
                for j, v in enumerate(n.input):
                    if v == "tensor":
                        n.input[j] = "frontier_ltrb_raw"
                        reads += 1
                for j, v in enumerate(n.output):
                    if v == "tensor":
                        n.output[j] = "frontier_ltrb_raw"
                        writes += 1
            if reads != 1 or writes != 1:
                raise ValueError("Unexpected reserved-name use")
    onnx.checker.check_model(model)
    blob = model.SerializeToString()
    return blob, {
        "source_sha256": checksum,
        "execution_sha256": hashlib.sha256(blob).hexdigest(),
        "shape": [height, width],
        "sides": sizes,
        "constant_edits": changed,
        "estimated_mac": BASE_MAC[k] * height * width // (640 * 640),
        "nodes": len(g.node),
        "coreml_rename": bool(coreml and k != "y7"),
    }


def proposals(k, out, height, width, scale, cut=0.005):
    """Return xywh, score, level in the unflipped input view, before global NMS."""
    r, x, y = scale
    sizes = _layout(height, width)
    if k == "y7":
        rows = []
        for i, (z, (h, w), s) in enumerate(zip(out, sizes, STRIDES, strict=True)):
            if z.shape != (1, 3, h, w, 6):
                raise ValueError("YOLOv7 grid")
            ai, gy, gx = np.nonzero(z[0, ..., 4] > np.log(cut / (1 - cut)) - 0.001)
            q = expit(z[0, ai, gy, gx])
            score = q[:, 4] * q[:, 5]
            wh = (2 * q[:, 2:4]) ** 2 * ANCHOR[i, ai]
            ctr = (2 * q[:, :2] - 0.5 + np.column_stack((gx, gy))) * s
            a = np.empty((len(q), 6), "f")
            a[:, :2] = ctr
            a[:, :2] -= 0.5 * wh
            a[:, 2:4] = wh
            a[:, :2] -= np.array((x, y), "f")
            a[:, :4] /= np.float32(r)
            a[:, 4] = score
            a[:, 5] = i
            rows.append(a[score > cut])
        result = np.concatenate(rows)
    elif k in ("m6m", "m6l"):
        sizes = [h * w for h, w in sizes]
        if (
            len(out) != 1
            or out[0].shape != (1, sum(sizes), 16)
            or not np.all(out[0][0, :, 14] == 1)
        ):
            raise ValueError("Meituan lattice")
        idx = np.flatnonzero(out[0][0, :, 15] > cut)
        pred = out[0][0, idx]
        result = np.empty((len(pred), 6), "f")
        result[:, :4] = pred[:, :4]
        result[:, :2] -= 0.5 * result[:, 2:4]
        result[:, :2] -= (x, y)
        result[:, :4] /= r
        result[:, 4] = pred[:, 15]
        result[:, 5] = np.searchsorted(np.cumsum(sizes)[:-1], idx, side="right")
    else:
        raise ValueError(k)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite boxes")
    return result
