"""Zero-node geometric transport for SCRFD distance logits.

All transformations in replay() are offline counterfactuals. Deployment uses
ordinary SCRFD inference after compile_model() writes the original head shapes.
"""

import hashlib
import subprocess
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper as nh
from scipy.special import expit, logit

from engine import cv2, letterbox
from experiments.frontier.runtime import Session, model_file

ROOT = Path(__file__).resolve().parents[2] / "data/l4/distance"
REV = "3d9a1b3bc9f8a50635817929118fb9184f5bc30b"
URL = f"https://huggingface.co/RuteNL/SCRFD-face-detection-ONNX/resolve/{REV}/"
EXTRA = {
    "scrfd1g": (
        "1g.onnx",
        "17c53cd387483b5b14f342568b1f23d9f15ee89b460e432c96dc1f273dc0ec92",
    ),
    "scrfd05plain": (
        "500m.onnx",
        "72ce8732254ed6678d78e8a8c4b8bf2d4258128afe714edec877eaa90f7b7958",
    ),
}
ORIGINAL = ("scrfd05", "scrfd25", "scrfd10", "scrfd34", "scrfd34plain")
SHARED = ("scrfd34", "scrfd34plain", *EXTRA)
KEYS = (*ORIGINAL, *EXTRA)
STRIDES = (8, 16, 32)
LOW = 0.05
PIVOT = logit(LOW)


def models():
    return {k: model_file(k) for k in ORIGINAL} | {
        k: ROOT / v[0] for k, v in EXTRA.items()
    }


def fetch():
    """Fetch only two original, six-output weights from the pinned upstream."""
    ROOT.mkdir(parents=True, exist_ok=True)
    for filename, sha in EXTRA.values():
        target = ROOT / filename
        path = target if target.is_file() else target.with_suffix(".partial")
        if path != target:
            subprocess.run(
                [
                    "curl",
                    "--retry",
                    "2",
                    "--max-time",
                    "100",
                    "-fsSL",
                    URL + filename,
                    "-o",
                    str(path),
                ],
                check=True,
            )
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Unexpected {filename}")
        if path != target:
            path.replace(target)


def _sparse(out, ratio, x, y):
    """Rows are xywh in source pixels, score, level and anchor in production order."""
    if len(out) not in (6, 9):
        raise ValueError("Expected three scores, three boxes and optional landmarks")
    rows = []
    for i, step in enumerate(STRIDES):
        width = 640 // step
        scores = out[i].reshape(-1)
        boxes = out[i + 3].reshape(-1, 4)
        if len(scores) != 2 * width**2 or len(boxes) != len(scores):
            raise ValueError("Unexpected SCRFD lattice")
        if not np.isfinite(scores).all() or not np.isfinite(boxes).all():
            raise ValueError("Non-finite SCRFD predictions")
        ids = np.flatnonzero(scores > LOW)
        gy, gx = np.divmod(ids // 2, width)
        a = np.empty((len(ids), 7), dtype=np.float32)
        d = boxes[ids] * step
        a[:, 0] = gx * step
        a[:, 1] = gy * step
        a[:, :2] -= d[:, :2]
        a[:, 2:4] = d[:, :2] + d[:, 2:]
        a[:, :2] -= (x, y)
        a[:, :4] /= ratio
        a[:, 4] = scores[ids]
        a[:, 5] = i
        a[:, 6] = ids % 2
        rows.append(a)
    return np.concatenate(rows)


def capture(key, coreml=True, path=None):
    """Create a single-pass collector. No extra graphs or test-time transforms."""
    source = models()[key]
    net = Session(key, 640, coreml, file=source if path is None else Path(path))

    def predict(img_bgr):
        canvas, ratio, x, y = letterbox(img_bgr, 640)
        blob = cv2.dnn.blobFromImage(canvas, 1 / 128, mean=(127.5,) * 3, swapRB=True)
        return _sparse(net.run(blob), ratio, x, y)

    return predict


def _rule(key, theta):
    """Expand an L4 rule into three levels x two anchors x five parameters."""
    if key not in KEYS:
        raise KeyError(key)
    t = np.asarray(theta, dtype=np.float64)
    if t.shape != (3, 5) or not np.isfinite(t).all() or (t[:, 4] <= -1).any():
        raise ValueError("Expected finite (3, 5) theta with a positive score slope")
    p = np.repeat(t[:, None, :], 2, axis=1)
    if key in SHARED:
        p[:, :, :4] = t[:, :4].mean(0)
        p[:, :, 4] = t[[0, 2], 4]
    return p


def replay(key, cache, theta):
    """Transport admitted rows before NMS. Positive slopes preserve the 0.05 gate."""
    rule = _rule(key, theta)
    a = np.asarray(cache, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != 7:
        raise ValueError("Expected a seven-column SCRFD cache")
    out = a[:, :6].copy()
    if not rule.any() or not len(a):
        return out
    params = rule[a[:, 5].astype(int), a[:, 6].astype(int)]
    if rule[:, :, :4].any():
        wh = a[:, 2:4].astype(np.float64)
        scale = np.expm1(params[:, 2:4])
        out[:, :2] = a[:, :2] + (params[:, :2] - 0.5 * scale) * wh
        out[:, 2:4] = (1 + scale) * wh
    change = params[:, 4] != 0
    if change.any():
        z = logit(a[change, 4].astype(np.float64))
        out[change, 4] = expit(PIVOT + (1 + params[change, 4]) * (z - PIVOT))
        if np.any(out[:, 4] <= LOW):
            out = out[out[:, 4] > LOW]
    return out


def _transforms(rows):
    """Map paired edge distances and score logits in the existing linear heads."""
    score = np.diag(1 + rows[:, 4])
    bias = -PIVOT * rows[:, 4]
    box = np.eye(8, dtype=np.float64)
    # Left/top grow by (scale - 1)/2 minus the center shift, opposite
    # edges by (scale - 1)/2 plus the shift, both in width/height units.
    for i, row in enumerate(rows):
        for axis in (0, 1):
            j = i * 4 + axis
            half = 0.5 * np.expm1(row[2 + axis])
            box[j, [j, j + 2]] += half - row[axis]
            box[j + 2, [j, j + 2]] += half + row[axis]
    return (score, bias), (box, np.zeros(8))


def _heads(m, params, key):
    """Trace output order, allowing scale sharing but refusing hidden nonlinearities."""
    nodes = {v: n for n in m.graph.node for v in n.output}
    levels = []
    if len(m.graph.output) not in (6, 9):
        raise ValueError("Expected an SCRFD graph")
    for i in range(3):
        heads = []
        for j, channels in enumerate((2, 8)):
            n = nodes[m.graph.output[3 * j + i].name]
            sequence = (
                ("Sigmoid", "Reshape", "Transpose")
                if j == 0
                else ("Reshape", "Transpose")
            )
            for op in sequence:
                if n.op_type != op:
                    raise ValueError(f"Expected {op}, got {n.op_type}")
                if op == "Transpose":
                    perm = next(tuple(a.ints) for a in n.attribute if a.name == "perm")
                    if perm not in ((0, 2, 3, 1), (2, 3, 0, 1)):
                        raise ValueError("Unsupported channel ordering")
                n = nodes[n.input[0]]
            if j == 1 and n.op_type == "Mul":
                # A scalar after the head commutes with every box transform.
                scale = nh.to_array(params[n.input[1]])
                if scale.size != 1 or not np.isfinite(scale).all():
                    raise ValueError("Expected one finite distance scale")
                n = nodes[n.input[0]]
            if n.op_type != "Conv" or len(n.input) != 3:
                raise ValueError("Expected a linear output head with bias")
            w, b = n.input[1:]
            if params[w].dims[0] != channels or tuple(params[b].dims) != (channels,):
                raise ValueError("Wrong output head width")
            if any(a.name == "group" and a.i != 1 for a in n.attribute):
                raise ValueError(
                    "Cannot combine filters from different convolution groups"
                )
            heads.append((w, b))
        levels.append(tuple(heads))
    count = 1 if key in SHARED else 3
    if any(len({h[j] for h in levels}) != count for j in range(2)):
        raise ValueError(f"Unexpected tying pattern for {key}")
    return levels


def compile_model(key, theta, dest):
    """Update only the shared or level-specific classifier and regressor tensors."""
    source = models()[key]
    path = Path(dest)
    if path.resolve() == source.resolve():
        raise ValueError("Cannot overwrite a source checkpoint")
    rule = _rule(key, theta)
    m = onnx.load(source)
    params = {p.name: p for p in m.graph.initializer}
    levels = _heads(m, params, key)
    updates = {}
    for heads, rows in zip(levels, rule, strict=True):
        for (w, b), (mix, shift) in zip(heads, _transforms(rows), strict=True):
            if not shift.any() and np.array_equal(mix, np.eye(len(mix))):
                continue
            for name in (w, b):
                orig = nh.to_array(params[name])
                value = mix @ orig.reshape(len(mix), -1)
                if name == b:
                    value[:, 0] += shift
                value = value.reshape(orig.shape).astype(orig.dtype)
                if not np.isfinite(value).all():
                    raise ValueError("Non-finite compiled coefficient")
                if name in updates and not np.array_equal(updates[name], value):
                    raise ValueError("Cannot untie a shared head")
                updates[name] = value
    for name, value in updates.items():
        params[name].CopyFrom(nh.from_array(value, name))
    onnx.checker.check_model(m)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(m.SerializeToString())
    return path


if __name__ == "__main__":
    fetch()
