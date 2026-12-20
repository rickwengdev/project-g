"""Known decoder families and the frozen, common operator. Targets cannot select the rule."""

import json

import numpy as np

from . import anchors, distance, distribution, exponential
from .common import OUT, PLAN, ROOT, ZERO

ADAPTERS = {
    key: a for a in (distance, distribution, anchors, exponential) for key in a.models()
}
FILES = {k: a.models()[k] for k, a in ADAPTERS.items()}
LOCK = OUT / "freeze.json"


def family(k):
    for prefix, name in [
        ("scrfd", "SCRFD"),
        ("y7", "YOLOv7"),
        ("yolo8", "YOLOv8"),
        ("yolo11", "YOLO11"),
        ("yolo12", "YOLO12"),
        ("yunet", "YuNet"),
        ("retina", "RetinaFace"),
    ]:
        if k.startswith(prefix):
            return name
    if k.startswith(("y5", "yolo5")):
        return "YOLOv5"
    raise KeyError(k)


def path(k, arm="zero"):
    return FILES[k] if arm == "base" else ROOT / "weights" / f"{k}_{arm}.onnx"


def trained():
    return {
        k: np.array(v["theta"], "d")
        for k, v in json.loads((OUT / "training.json").read_text())["rules"].items()
    }


def fewshot(rows, zero):
    """Separate empirical shrinkage control. The source-only branch never reads these values."""
    target = zero.copy()
    for i in range(3):
        x = rows[(rows[:, 0] == i) & (rows[:, 2] >= 0.4)]
        if not len(x):
            continue
        y = np.column_stack((x[:, 5:7], np.log(x[:, 7:].clip(0.25, 4))))
        limit = np.array([0.035, 0.035, 0.08, 0.08])
        alpha = len(x) / (len(x) + 64)
        target[i, :4] = (1 - alpha) * zero[i, :4] + alpha * np.median(y, axis=0).clip(
            -limit, limit
        )
    return target


def variants(few=None):
    t = trained()
    z = t["zero"]

    def mask(a, b, c):
        return z * np.array([a, a, b, b, c])

    iso = ZERO.copy()
    iso[:, 2:4] = z[:, 2:4].mean(1, keepdims=True)
    result = {
        "base": ZERO,
        "shift": mask(1, 0, 0),
        "size": mask(0, 1, 0),
        "rank": mask(0, 0, 1),
        "geometry": mask(1, 1, 0),
        "shift_rank": mask(1, 0, 1),
        "size_rank": mask(0, 1, 1),
        "zero": z,
        "isotropic": iso,
        "wider_only": t["wider_only"],
        "pooled": t["pooled"],
    }
    if few is not None:
        result["few16"] = np.array(few)
        if list(result) != PLAN["arms"]:
            raise ValueError("Arm mismatch")
    return result
