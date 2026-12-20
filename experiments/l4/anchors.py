"""Zero-fit, parameter-only transfer to the raw anchor logits of YOLOv5/7-face.

The per-anchor cache holds [level, anchor, x, y, r, pad_x, pad_y, zx, zy, zw,
zh, objectness, class].  Each replay returns original-image xywh, score and
pyramid level before NMS.  No images or model-specific calibration statistics
are needed to derive the corrected head tensors.
"""

import hashlib
import pickle
import subprocess
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from scipy.special import expit

from experiments.budget.yolo.common import prepare
from experiments.direction.rivals import ANCHORS
from experiments.frontier.runtime import Session

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "data"
ROOT = DATA / "l4/anchors"
REPORT = PROJECT / "reports/l4/anchors"
POINT = np.log(0.05 / 0.95)
FLOOR = -2.945
SCALE = np.array([8, 16, 32], dtype="f")
Y7 = np.asarray(
    [[4, 5, 6, 8, 10, 12], [15, 19, 23, 30, 39, 52], [72, 97, 123, 164, 209, 297]], "f"
).reshape(3, 3, 2)
HEAD = {"y5p": 23, "yolo5m": 23, "y5s": 23, "y5n": 21, "y7s": 104, "y7": 105}
UPSTREAM = {
    "y5n": ("5n", "6c66b28af296a64f582a094f5cc3765ddf4830e1"),
    "y5s": ("5s", "3ababecb6e3e63b636062b2fd6da7334382d8fa9"),
    "yolo5m": ("5m", "8597d3360f935fb06c6a8b9cf19a5a14d3294396"),
    "y7s": ("7s", "ed43b16959f7ad1ba5fc595b248ed56eb2902309"),
    "y7": ("7", "4b1d7bb5ef5922786ae875fce06f58ca93b41aa5"),
}
FILES = {
    "y7s": (
        ROOT / "y7s.onnx",
        "df058f9346d534403dfc0e64360be99f5e7afe8b408c6707c98c78f70babbf65",
    ),
    "y7": (
        ROOT / "y7.onnx",
        "dfc48fa65e6b8f1ce645f2dc9080bfd993b5df1d5c0708cad057cf632190061d",
    ),
    "y5p": (
        DATA / "budget/yolo/pruned.onnx",
        "668dc6e5bb84f646f39b6d8ae6679452703d52b7f7e066af60dc7efeb9a83e5a",
    ),
    "yolo5m": (
        DATA / "direction/yolo5m.onnx",
        "034013964231fc6d9f14b1a03bab9986747ec8cc1c9c22ea8f50cdbf3455baa2",
    ),
    "y5n": (
        ROOT / "y5n.onnx",
        "c42beee6b9c3d3081de6545c0f18bae3dff0604638a63bee3eefe5f3813a2f7c",
    ),
    "y5s": (
        ROOT / "y5s.onnx",
        "9d8f8755b1fd6e5716d44fea7ae36b5fc252cc5309f81531ce766417dcf11719",
    ),
}


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def models():
    return {k: f for k, (f, _) in FILES.items()}


def _original(key):
    p, expected = FILES[key]
    if _sha(p) != expected:
        raise ValueError("Wrong checkpoint for " + key)
    return p


def _pack(scale, levels):
    """Convert old sparse cell captures and fresh raw tensors to identical rows."""
    parts = []
    for level, item in enumerate(levels):
        if isinstance(item, tuple):
            xy, z = item
            a, i = np.nonzero(z[:, 4::6].T > FLOOR)
            x, y = xy[i].T
            logits = z.reshape(-1, 3, 6)[i, a]
        else:
            side = 80 >> level
            if item.shape != (1, 3, side, side, 6):
                raise ValueError("Unexpected detector head")
            a, y, x = np.nonzero(item[0, ..., 4] > FLOOR)
            logits = item[0, a, y, x]
        part = np.empty((len(a), 13), "f")
        part[:, 0] = level
        part[:, 1:4] = np.column_stack((a, x, y))
        part[:, 4:7] = scale
        part[:, 7:] = logits
        parts.append(part)
    return np.concatenate(parts)


def fit_cache(domain):
    """Repack the pinned local fit captures, no validation or target-set access."""
    expected = {
        "ufdd": "12d3cb783c2c7410eb1206fb9d08bbce72f06cb0aa083f1f8373a8b275a7ba4e",
        "wider": "ab6cf0d2a19af68322752bf1244496dbfd3c18c8cb54ad8cec1436c849ea1393",
    }[domain]
    p = DATA / "budget/yolo" / f"pruned_{domain}_fit.pkl"
    blob = p.read_bytes()
    if hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError("Unknown local pickle. Recapture source images instead")
    sha, cut, rows = pickle.loads(blob)
    if sha != FILES["y5p"][1] or cut > FLOOR or len(rows) != 1024:
        raise ValueError("Unexpected source or incomplete fit capture")
    return {k: _pack(scale, parts) for k, (scale, parts) in rows.items()}


def capture(key, coreml=True, path=None):
    net = Session(key, 640, coreml, file=_original(key) if path is None else Path(path))

    def run(image):
        x, scale = prepare(image)
        return _pack(scale, net.run(x))

    return run


def anchors_for(key):
    if key not in FILES:
        raise KeyError(key)
    return Y7 if key.startswith("y7") else ANCHORS


def tangent(theta, key="y5p"):
    """Linearize decode^-1 o box-correction o decode at zero geometry logits.

    For p=sigmoid(z), centers are s(2p-.5+cell), sizes are a*(2p)^2.
    Let q=a*d/s and f=exp(log_scale/2). At z=0, the new probabilities are
    (1+q)/2 and f/2.  The Jacobian rows of the corrected logits are
    (1,2q)/(1-q²) and (0,1/(2-f)), respectively, in (center,size) order.
    """
    t = np.asarray(theta, dtype="d")
    if t.shape != (3, 5) or not np.isfinite(t).all() or np.any(t[:, 4] <= -1):
        raise ValueError("Invalid per-level transfer")
    q = anchors_for(key).astype("d") * t[:, None, :2] / SCALE[:, None, None]
    f = np.exp(0.5 * t[:, None, 2:4])
    if np.any(abs(q) >= 1) or np.any(f >= 2):
        raise ValueError("Anchor displacement or scale exceeds the decoder domain")
    gain = 1 / (1 - q * q)
    c = np.empty((3, 3, 5), "d")
    c[:, :, :2] = np.log1p(q) - np.log1p(-q)
    c[:, :, 2:4] = np.log(f / (2 - f))
    c[:, :, 4] = -POINT * t[:, None, 4]
    s = np.empty_like(c)
    s[:, :, :2] = gain
    s[:, :, 2:4] = 1 / (2 - f)
    s[:, :, 4] = 1 + t[:, None, 4]
    return s, c, 2 * q * gain


def replay(key, cache, theta):
    """Affine output replay, never a second network invocation."""
    if key not in FILES:
        raise KeyError(key)
    if not len(cache):
        return np.empty((0, 6), "f")
    levels = cache[:, 0].astype(np.intp)
    anchors = cache[:, 1].astype(np.intp)
    logits = cache[:, 7:]
    if np.any(theta):
        gain, bias, cross = tangent(theta, key)
        z = logits.copy()
        u = logits[:, :5] * gain[levels, anchors] + bias[levels, anchors]
        u[:, :2] += cross[levels, anchors] * logits[:, 2:4]
        z[:, :5] = u
        logits = z
    v = expit(logits)
    score = v[:, 4] * v[:, 5]
    keep = score > 0.05
    size = (2 * v[:, 2:4]) ** 2 * anchors_for(key)[levels, anchors]
    center = (2 * v[:, :2] - 0.5 + cache[:, 2:4].astype("d")) * SCALE[levels, None]
    ret = np.empty((len(cache), 6), "f")
    ret[:, :2] = center
    ret[:, :2] -= 0.5 * size
    ret[:, :2] -= cache[:, 5:7]
    ret[:, 2:4] = size
    ret[:, :4] /= cache[:, 4:5]
    ret[:, 4] = score
    ret[:, 5] = levels
    return ret[keep]


def _branches(key, params, name, level):
    """Yield (convolution, first row, anchor, output multiplier).

    The v7 checkpoints were trained with contiguous per-anchor 21-column
    groups after concatenating 18 detection and 45 keypoint channels.
    Only anchor 0 is generated by m, anchors 1 and 2 come from m_kpt.
    """
    if key == "y5p":
        for a in range(3):
            yield f"{name}.m.{level}", 6 * a, a, np.ones(5)
        return
    select = numpy_helper.to_array(params[name + ".face_select.0.weight"])[:, :, 0, 0]
    if key.startswith("y7"):
        idx = (21 * np.arange(3)[:, None] + np.arange(6)).ravel()
        np.testing.assert_array_equal(select, np.eye(63)[idx])
        mult = numpy_helper.to_array(params[f"{name}.im.{level}.implicit"]).ravel()[:5]
        if np.any(np.abs(mult) < 1e-6):
            raise ValueError("Cannot invert YOLOv7 output gains")
        yield f"{name}.m.{level}", 0, 0, mult.astype("d")
        for a in (1, 2):
            yield f"{name}.m_kpt.{level}", 21 * a - 18, a, np.ones(5)
    else:
        idx = (16 * np.arange(3)[:, None] + [0, 1, 2, 3, 4, 15]).ravel()
        np.testing.assert_array_equal(select, np.eye(48)[idx])
        for a in range(3):
            yield f"{name}.m.{level}", 16 * a, a, np.ones(5)


def compile_model(key, theta, dest):
    """Fold the logit tangent into existing 1x1 Conv rows, retaining every node."""
    src = _original(key)
    dest = Path(dest)
    if dest.resolve() in {p.resolve() for p in models().values()}:
        raise ValueError("Cannot overwrite an original")
    gain, bias, cross = tangent(theta, key)
    model = onnx.load(src, load_external_data=False)
    p = {v.name: v for v in model.graph.initializer}
    name = f"model.{HEAD[key]}"
    for i in range(3):
        updates = {}
        for conv, offset, a, mult in _branches(key, p, name, i):
            # z_out = D (W x + b). Write D^-1 A D into W and D^-1 c into b.
            mat = np.diag(gain[i, a])
            mat[0, 2], mat[1, 3] = cross[i, a] * mult[2:4] / mult[:2]
            for kind in ["weight", "bias"]:
                param = conv + "." + kind
                if param not in updates:
                    updates[param] = numpy_helper.to_array(p[param]).copy()
                block = updates[param][offset : offset + 5]
                target = block.reshape(5, -1)
                target[:] = mat @ target.astype("d") + (
                    (bias[i, a] / mult)[:, None] if kind == "bias" else 0.0
                )
        for param, arr in updates.items():
            if not np.isfinite(arr).all():
                raise ValueError("Invalid folded tensor")
            if not np.array_equal(arr, numpy_helper.to_array(p[param])):
                p[param].CopyFrom(numpy_helper.from_array(arr, param))
    onnx.checker.check_model(model)
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_bytes(model.SerializeToString())


def source_url(key):
    tag, rev = UPSTREAM[key]
    return f"https://huggingface.co/mobilint/YOLOv{tag}-face/resolve/{rev}/yolov{tag}-face.onnx"


def fetch():
    """Restore missing public models and verify checksums. y5p is local-only."""
    for k in ("y5n", "y5s", "y7s", "y7"):
        p, expected = FILES[k]
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".partial")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "2",
                    "--max-time",
                    "300",
                    source_url(k),
                    "-o",
                    tmp,
                ],
                check=True,
            )
            if _sha(tmp) != expected:
                raise ValueError(f"Access or content changed for {k}")
            tmp.replace(p)
        _original(k)


if __name__ == "__main__":
    fetch()
