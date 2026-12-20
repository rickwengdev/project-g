"""Channel residuals on the three co-located convolution outputs, folded before inference."""

import hashlib
from collections import defaultdict

import numpy as np
import onnx
from onnx import numpy_helper as tensor
from scipy.special import expit, logit

from experiments.frontier.assets import SPEC, path
from silicon import indexed_nms

SIZES = (8, 16, 32)
BREAKS = (0, 6400, 8000, 8400)
CELLS = np.arange(8400)
LEVEL = np.searchsorted(BREAKS[1:], CELLS, side="right")
STEP = np.asarray(SIZES, np.float32)[LEVEL]
XY = np.vstack([np.indices((640 // s, 640 // s))[::-1].reshape(2, -1).T * s for s in SIZES]).astype("f")


def load_graph(key):
    payload = path(key).read_bytes()
    if hashlib.sha256(payload).hexdigest() != SPEC[key]["sha256"]:
        raise ValueError("Unexpected source graph")
    return onnx.load_from_string(payload)


def layout(model):
    """Derive grouping from shared tensors, not the advertised network name."""
    weights = {t.name: t for t in model.graph.initializer}
    consumers = defaultdict(list)
    for node in model.graph.node:
        if node.op_type == "Conv" and node.input[1].startswith("bbox_head.stride_"):
            consumers[node.input[0]].append(node)
    if len(consumers) != 3:
        raise ValueError("Expected three FPN levels")
    heads = []
    scales = []
    for i, nodes in enumerate(consumers.values()):
        channels = [weights[node.input[1]].dims[0] for node in nodes]
        if (
            channels not in ([2, 8, 20], [2, 8])
            or len({tuple(weights[n.input[1]].dims[1:]) for n in nodes}) != 1
        ):
            raise ValueError("Incompatible heads")
        if any(n.attribute != nodes[0].attribute for n in nodes):
            raise ValueError("Mismatched kernel geometry")
        heads.append(tuple((n.input[1], n.input[2]) for n in nodes))
        scales.append(float(tensor.to_array(weights[f"bbox_head.scales.{i}.scale"]).item()))
    return heads, np.asarray(scales, np.float32)


def identity():
    return np.eye(31, 10, dtype=np.float32)


def features(raw, level, scales):
    z = np.ones((len(raw), 31), "f")
    z[:, :30] = raw
    z[:, :2] = logit(raw[:, :2].clip(1.0e-12, 1.0 - 1.0e-7))
    z[:, 2:10] /= scales[level, None]
    return z


def explicit(raw, indices, scales, maps):
    """Reference for ablations only. Deployment never inserts this operation."""
    level = LEVEL[indices]
    z = features(raw, level, scales)
    result = raw.copy()
    for i, op in enumerate(maps):
        use = level == i
        block = z[use] @ op
        result[use, :2] = expit(block[:, :2])
        result[use, 2:10] = block[:, 2:10] * scales[i]
        # Propagate untouched channels verbatim. logit/sigmoid round trips can
        # perturb score ties even when the classifier tensors are identical.
        unchanged = np.flatnonzero((op == identity()).all(axis=0))
        result[np.ix_(use, unchanged)] = raw[np.ix_(use, unchanged)]
    return result


def fold(key, maps):
    model = load_graph(key)
    heads, _ = layout(model)
    params = {p.name: p for p in model.graph.initializer}
    used = {}
    for head, op in zip(heads, maps, strict=True):
        if head in used:
            if not np.array_equal(used[head], op):
                raise ValueError("Cannot untie shared heads under a fixed parameter budget")
            continue
        if op.shape != (31, 10) or not np.isfinite(op).all():
            raise ValueError("Invalid residual map")
        used[head] = op
        # Each response has the same features, spatial footprint and anchor center.
        # Concatenate the filters (not activations) and compose in FP64 once.
        for j in (0, 1):
            ts = [params[pair[j]] for pair in head]
            arr = np.concatenate([tensor.to_array(t) for t in ts])
            inputs = arr.shape[0]
            if op[inputs:30].any():
                raise ValueError("Nonzero coefficients for a missing branch")
            out = op[:inputs].astype("d").T @ arr.reshape(inputs, -1)
            if j == 1:
                out += op[-1, :, None]
            for t, part in zip(ts[:2], (out[:2], out[2:]), strict=True):
                t.CopyFrom(tensor.from_array(part.reshape(tuple(t.dims)).astype("f"), t.name))
    onnx.checker.check_model(model)
    return model


def decode(raw, indices, params, return_ids=False):
    probs = raw[:, :2].ravel()
    ids = np.flatnonzero(probs > 0.05)
    if len(ids) > 5000:
        ids = ids[np.argsort(-probs[ids], kind="stable")[:5000]]
    cell = indices[ids // 2]
    dist = raw[:, 2:10].reshape(-1, 4)[ids] * STEP[cell, None]
    xy = XY[cell] - dist[:, :2]
    wh = dist[:, :2] + dist[:, 2:]
    # Use the production NMS, preserving original row IDs for supervised targets.
    rows = np.zeros((len(ids), 15), "f")
    rows[:, :2] = xy
    rows[:, 2:4] = wh
    rows[:, 4] = ids
    rows[:, 14] = probs[ids]
    rows = indexed_nms(rows, 640)[:750]
    keep = rows[:, 4].astype(int)
    ratio, x, y = params
    boxes = rows[:, [0, 1, 2, 3, -1]].copy()
    boxes[:, :2] -= (x, y)
    boxes[:, :4] /= float(ratio)
    return (boxes, keep) if return_ids else boxes
