"""Zero-target-data DFL transport. Probe tensors are for counterfactual analysis only."""

import hashlib
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper as nh
from scipy.special import expit, logit, softmax

from engine import cv2, letterbox
from experiments.budget.other.detector import UPSTREAM, checked
from experiments.direction.assets import MODELS as RIVALS
from experiments.frontier.runtime import Session

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / "data/l4/distribution"
OUT = PROJECT / "reports/l4/distribution"
HF = "https://huggingface.co/"
ASSETS = {
    "yolo8n": (
        HF
        + "facefusion/models-3.0.0/resolve/728b9659bd9691bf32cbf7f61af478d94b7ba81e/yoloface_8n.onnx",
        "821cdbb1e65fbbabdde7dd0933f754797a343e56fd962729c61ffcefcd135929",
        "model.22",
    ),
    "yolo8m": (
        HF
        + "mobilint/YOLOv8m-face/resolve/be7cfd061155fdecea8ca1613ebe553885cb71a8/yolov8m-face.onnx",
        "216f9263bffa05223ec99fec9d617ee6ea8dda662a0d7aec4b8623884a9cc59b",
        "model.model.22",
    ),
    "yolo11n": (
        HF
        + "mobilint/YOLO11n-face/resolve/9eb5e464ea61567e8f911db366a3383fe4d7624f/yolo11n-face.onnx",
        "50a7bd72ef7eede3f0948eab1ea4b8dc0f8fc9dae01774e41bf437cf611204a5",
        "model.model.23",
    ),
    "yolo11s": UPSTREAM["yolo11s"],
    "yolo11m": (*RIVALS["yolo11m"], "model.23"),
    "yolo12s": UPSTREAM["yolo12s"],
    "yolo12m": (
        HF
        + "mobilint/YOLO12m-face/resolve/d19a688dc95f4b2d98b8529c291d97b540d1e0f1/yolo12m-face.onnx",
        "293aaf9fd1498ff82fc3e3e166aecd152647c63669f1736c4d40879dda3b9cbd",
        "model.model.21",
    ),
}
# The publicly released YOLOv8m ONNX is pinned to a 960x960 input.
EXCLUDED = {"yolo8m": ASSETS.pop("yolo8m")}
KEYS = tuple(ASSETS)
BINS = np.arange(16, dtype="d")
LOW = 0.05
PIVOT = logit(LOW)


def models():
    return {
        **{k: ROOT / (k + ".onnx") for k in KEYS},
        "yolo8n": PROJECT / "models/yoloface_8n.onnx",
        "yolo11m": PROJECT / "data/direction/yolo11m.onnx",
        **{
            k: PROJECT / "data/budget/other" / (k + ".onnx")
            for k in ("yolo11s", "yolo12s")
        },
    }


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source(key):
    path = models()[key]
    url, sha, _ = ASSETS[key]
    if not path.exists():
        if path.parent != ROOT:
            raise FileNotFoundError(path)
        ROOT.mkdir(exist_ok=True, parents=True)
        with tempfile.NamedTemporaryFile(dir=ROOT, suffix=".tmp", delete=False) as f:
            tmp = Path(f.name)
        try:
            subprocess.run(
                [
                    "curl",
                    "--max-time",
                    "240",
                    "--retry",
                    "2",
                    "-fsSL",
                    url,
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
            if digest(tmp) != sha:
                raise ValueError(f"Wrong checksum for {key}")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    if digest(path) != sha:
        raise ValueError(f"Wrong checksum for {key}")
    return path


def _probe(key, coreml):
    probe = checked(source(key))
    prefix = ASSETS[key][2]
    for i in range(3):
        name = f"{prefix}.cv2.{i}.2.bias"
        (node,) = (
            n for n in probe.graph.node if n.op_type == "Conv" and n.input[-1] == name
        )
        probe.graph.output.append(
            onnx.helper.make_tensor_value_info(
                node.output[0], onnx.TensorProto.FLOAT, [1, 64, 80 >> i, 80 >> i]
            )
        )
    ROOT.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=ROOT, suffix=".onnx") as f:
        onnx.save(probe, f.name)
        return Session(key, 640, coreml, file=Path(f.name))


def capture(key, coreml=True, path=None):
    """Nx71 diagnostic cache or Nx6 deployment rows, in head order, before top-k or NMS."""
    if key not in KEYS:
        raise KeyError(key)
    net = (
        _probe(key, coreml)
        if path is None
        else Session(key, 640, coreml, file=Path(path))
    )

    def predict(img_bgr):
        canvas, r, x, y = letterbox(img_bgr, 640, 114)
        pred, *raw = net.run(cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True))
        if (
            pred.shape not in ((1, 5, 8400), (1, 20, 8400))
            or not np.isfinite(pred).all()
        ):
            raise ValueError("Unexpected DFL output")
        idx = np.flatnonzero(pred[0, 4] > LOW)
        a = np.empty((len(idx), 71 if path is None else 6), dtype=np.float32)
        a[:, :5] = pred[0, :5].T[idx]
        a[:, :2] -= a[:, 2:4] * 0.5
        a[:, :2] -= (x, y)
        a[:, :4] /= r
        a[:, 5] = np.searchsorted([6400, 8000], idx, side="right")
        if path is None:
            a[:, 6] = (8 << a[:, 5].astype(int)) / r
            for i, (level, start) in enumerate(zip(raw, (0, 6400, 8000), strict=True)):
                pick = a[:, 5] == i
                a[pick, 7:] = level.reshape(64, -1).T[idx[pick] - start]
            if not np.isfinite(a).all():
                raise ValueError("Non-finite DFL logits")
        return a

    return predict


def _validate(key, theta):
    if key not in KEYS:
        raise KeyError(key)
    t = np.asarray(theta, dtype="d")
    if t.shape != (3, 5) or not np.isfinite(t).all() or np.any(t[:, 4] <= -1):
        raise ValueError(
            "Expected finite (3,5) rule with strictly positive score slope"
        )
    return t


def _bias(t):
    """Logit tilt from a data-free reference distance variance v(d)=1/2+d^2/16.

    Adding a small logit slope h'(d) changes expected distance by about
    Var[k] h'(d). For a centered anchor we want relative edge changes
    exp(dw)-1 +/- 2dx and exp(dh)-1 +/- 2dy. Integrating h'(d)=d/v(d)
    gives this centered bias curve. No target images or fitted parameters.
    """
    shift = 2 * t[:, :2]
    resize = np.expm1(t[:, 2:4])
    sides = np.concatenate([resize - shift, resize + shift], axis=1)
    curve = 8 * np.log1p(BINS**2 / 8)
    return sides[:, :, None] * (curve - curve.mean())


def replay(key, cache, theta):
    t = _validate(key, theta)
    a = np.asarray(cache, dtype="f")
    if a.ndim != 2 or a.shape[1] not in (6, 71):
        raise ValueError("Expected a 6- or 71-column DFL cache")
    out = a[:, :6].copy()
    if not len(a) or not t.any():
        return out
    lvl = a[:, 5].astype(int)
    if t[:, :4].any():
        if a.shape[1] != 71:
            raise ValueError("Geometry replay requires a diagnostic cache")
        raw = a[:, 7:].astype("d").reshape(-1, 4, 16)
        moved = softmax(raw + _bias(t)[lvl], axis=2)
        diff = ((moved - softmax(raw, axis=2)) @ BINS) * a[:, 6:7]
        out[:, :2] -= diff[:, :2]
        out[:, 2:4] += diff[:, :2] + diff[:, 2:]
    if t[:, 4].any():
        out[:, 4] = expit(
            PIVOT + (1 + t[lvl, 4]) * (logit(a[:, 4].astype("d")) - PIVOT)
        )
        out = out[out[:, 4] > LOW]
    return out


def compile_model(key, theta, dest):
    """Write a deployment graph, changing only final biases and class readouts."""
    t = _validate(key, theta)
    m = checked(source(key))
    p = {v.name: v for v in m.graph.initializer}
    prefix = ASSETS[key][2]
    np.testing.assert_array_equal(
        nh.to_array(p[f"{prefix}.dfl.conv.weight"]).reshape(-1), BINS
    )

    def affine(name, scale, add):
        v = p[name]
        a = nh.to_array(v)
        new = scale * a.astype("d") + add
        if new.shape != a.shape or not np.isfinite(new).all():
            raise ValueError(name)
        v.CopyFrom(nh.from_array(new.astype(a.dtype), name))

    for i, (row, bias) in enumerate(zip(t, _bias(t), strict=True)):
        cls = f"{prefix}.cv3.{i}.2"
        if row[:4].any():
            affine(f"{prefix}.cv2.{i}.2.bias", 1, bias.reshape(64))
        rho = row[4]
        if rho:
            affine(cls + ".weight", 1 + rho, 0)
            affine(cls + ".bias", 1 + rho, -rho * PIVOT)
    onnx.checker.check_model(m)
    onnx.save(m, dest)
