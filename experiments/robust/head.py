"""Keep the signed regression head byte for byte. Compose the ranking residual into the old 3x3."""

import numpy as np
import onnx
from onnx import numpy_helper
from scipy.special import expit, logit

from experiments.direction.base import KEY
from experiments.direction.followup import build
from experiments.single.audit import budget, verify_graph
from experiments.single.head import explicit, fold, layout, load_graph

from .data import OLD, ROOT, digest

ZERO = np.zeros((2, 514), "f")


def motion():
    if (OLD / "followup.npz").exists():
        with np.load(OLD / "followup.npz") as f:
            return f["motion_only"]
    return build()["motion_only"]


def geometry(raw, idx, scales, op):
    return explicit(np.pad(raw, ((0, 0), (0, 20))), idx, scales, op)[:, :10]


def score(raw, features, weights):
    s = logit(raw[:, :2].clip(1e-12, 1 - 1e-7))
    delta = features.astype("f") @ weights[:, :512].T + s * weights[:, 512] + weights[:, 513]
    return expit(s + delta)


def compose(weights, correct=True):
    if weights.shape != (2, 514) or not np.isfinite(weights).all():
        raise ValueError("Expected two finite ranking residuals")
    ref = fold(KEY, motion()) if correct else load_graph(KEY)
    groups, _ = layout(ref)
    if len(set(groups)) != 1:
        raise ValueError("Unexpected sharing")
    wname, bname = groups[0][0]
    tensors = {t.name: t for t in ref.graph.initializer}
    kernel = numpy_helper.to_array(tensors[wname]).astype("d")
    bias = numpy_helper.to_array(tensors[bname]).astype("d")
    if kernel.shape != (2, 256, 3, 3):
        raise ValueError("Bad projection shape")
    kernel *= 1.0 + weights[:, 512, None, None, None].astype("d")
    bias *= 1.0 + weights[:, 512].astype("d")
    bias += weights[:, 513]
    kernel[:, :, 1, 1] += weights[:, :256].astype("d") - weights[:, 256:512].astype("d")
    for i, j in ((1, 0), (1, 2), (0, 1), (2, 1)):
        kernel[:, :, i, j] += 0.25 * weights[:, 256:512]
    for name, array in [(wname, kernel), (bname, bias)]:
        tensors[name].CopyFrom(numpy_helper.from_array(array.astype("f"), name))
    onnx.checker.check_model(ref)
    return ref


def export(name, weights, correct=True):
    model = compose(weights, correct)
    src = load_graph(KEY)
    ref = fold(KEY, motion()) if correct else src
    changed = verify_graph(ref, model)
    if any("stride_cls" not in n for n in changed):
        raise ValueError("Regression changed")
    verify_graph(src, model)
    path = ROOT / (name + ".onnx")
    path.write_bytes(model.SerializeToString())
    return {"sha256": digest(path), "budget": budget(model), "changed_vs_geometry": changed}
