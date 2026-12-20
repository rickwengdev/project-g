"""Local readout Jacobians, exact replay and equivalent row operations for each family."""

from functools import lru_cache

import numpy as np
import onnx
from onnx import numpy_helper as nh
from scipy.special import expit, softmax

from experiments.adapt.core import layout
from experiments.l4 import anchors, distance, distribution

from ..cert import _ties
from ..frontier import six, yakhyo
from .shift import FILES


def kind(k):
    if k.startswith(("y5", "y7", "yolo5", "yv2")):
        return "anch"
    if k.startswith(("yolo8", "yolo11", "yolo12")):
        return "dfl"
    if k in ("yunet", "retina50"):
        return k
    return "dist"


@lru_cache(maxsize=50)
def structure(k):
    m = onnx.load(FILES[k], load_external_data=False)
    gs = _ties(m, k)
    scales = np.ones(3)
    if k.startswith("scrfd"):
        prod = {name: n for n in m.graph.node for name in n.output}
        ps = {v.name: v for v in m.graph.initializer}
        for i in range(3):
            node = prod[m.graph.output[i + 3].name]
            while node.op_type in ("Transpose", "Reshape"):
                node = prod[node.input[0]]
            if node.op_type == "Mul":
                scales[i] = float(nh.to_array(ps[node.input[1]]).item())
    if k in yakhyo.KEYS:
        # Unlike the old SCRFD displacements, these variants are fitted in
        # post-Mul distance units shared by both anchors. Only the constant
        # term must be divided by this scale when written to the Conv bias.
        weights = {v.name: v for v in m.graph.initializer}
        for i in range(3):
            name = f"bbox_head.bbox_head.{i}.weight"
            (head,) = [
                n for n in m.graph.node if n.op_type == "Conv" and n.input[1] == name
            ]
            (nxt,) = [n for n in m.graph.node if head.output[0] in n.input]
            if nxt.op_type == "Mul":
                if nxt.input[0] != head.output[0]:
                    raise ValueError("Unexpected multiplication order")
                scales[i] = float(nh.to_array(weights[nxt.input[1]]).item())
            elif nxt.op_type != "Transpose":
                raise ValueError("Unsupported distance postprocessing")
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("Invalid distance scale")
    return gs, scales


def data_layout(k):
    return {
        "anch": (3, 6),
        "yunet": (1, 2),
        "retina50": (1, 5),
        "dfl": (1, 9),
        "dist": (2 if k.startswith("scrfd") else 1, 3),
    }[kind(k)]


def index(k, z):
    return z[:, 6 if k == "yv2" else 1].astype("i")


def kernel():
    a = np.arange(16, dtype="d")
    h = 2 * (a - 7.5) / 15
    return np.array([h, h**2 - np.mean(h**2)]) / 16


def dfl_rows(z, axis):
    # Two contrast moments per edge. Each one annihilates a constant logit gauge.
    m = np.kron(np.eye(4), kernel())
    phi = z @ m.T
    f = np.column_stack((phi, np.ones(len(z))))
    p = softmax(z.reshape(-1, 4, 16), axis=2)
    bins = np.arange(16, dtype="d")
    var = (p @ bins**2) - (p @ bins) ** 2
    return (
        f,
        0.5 * (var[:, axis] + var[:, axis + 2]),
        0.5 * (var[:, axis + 2] - var[:, axis]),
    )


def basis(k, z, boxes, r, axis):
    # Return the dimensionless covariates, active row block, and derivatives
    # of center and half extent in the 640px input canvas.
    a = kind(k)
    levels = boxes[:, 5].astype(int)
    unit = ((4 if k == "yv2" else 8) << levels).astype("d")
    aid = np.zeros(len(z), int)
    one = np.ones(len(z))
    dw = np.zeros(len(z))
    if a == "anch":
        raw = z[:, 12:17] if k == "yv2" else z[:, 7:12]
        phi = np.column_stack((raw, one))
        aid = index(k, z)
        prob = expit(raw[:, axis].astype("d"))
        dc = unit * 2 * prob * (1 - prob)
    elif a == "dfl":
        phi, dc, dw = dfl_rows(z[:, 7:].astype("d"), axis)
        dc *= unit
        dw *= unit
    elif a == "yunet":
        phi = np.column_stack((z[:, 5 + axis], one))
        dc = unit
    elif a == "retina50":
        phi = np.column_stack((z[:, 5:9], one))
        dc = 0.1 * z[:, 3 + axis] * r
    elif a == "dist":
        if k.startswith("scrfd"):
            aid = z[:, 6].astype(int)
        dc = unit * structure(k)[1][levels] if k.startswith("scrfd") else unit
        phi = np.column_stack((boxes[:, 2:4] / dc[:, None], one))
    else:
        raise ValueError(k)
    count, width = data_layout(k)
    if (aid >= count).any() or phi.shape != (len(z), width):
        raise ValueError(k)
    h = np.zeros((len(z), count, width))
    h[np.arange(len(z)), aid] = phi
    return h.reshape(len(z), -1), dc, dw


def motion(k, z, boxes, r, axis, coef):
    h, dc, _ = basis(k, z, boxes, r, axis)
    u = h @ coef
    a = kind(k)
    unit = ((4 if k == "yv2" else 8) << boxes[:, 5].astype(int)).astype("d")
    width = np.zeros(len(z))
    if a == "anch":
        logit = z[:, (12 if k == "yv2" else 7) + axis].astype("d")
        center = unit * 2 * (expit(logit + u) - expit(logit))
    elif a == "dfl":
        t = z[:, 7:].astype("d").reshape(-1, 4, 16)
        bins = np.arange(16, dtype="d")
        shift = u[:, None] * (bins - 7.5)
        lo = (softmax(t[:, axis] - shift, axis=1) - softmax(t[:, axis], axis=1)) @ bins
        hi = (
            softmax(t[:, 2 + axis] + shift, axis=1) - softmax(t[:, 2 + axis], axis=1)
        ) @ bins
        center = 0.5 * (hi - lo) * unit
        width = 0.5 * (lo + hi) * unit
    else:
        center = dc * u
    return np.column_stack([center, width])


def move(k, raw, base, r, coeff):
    # The two axes of DFL use the original joint logits. Never cascade updates.
    b = base.copy()
    for group, rows in zip(structure(k)[0], coeff, strict=True):
        loc = np.flatnonzero(np.isin(b[:, 5], group))
        if not len(loc):
            continue
        for j, beta in enumerate(rows):
            beta = np.asarray(beta, "d")
            if not beta.any():
                continue
            out = motion(k, raw[loc], base[loc], r[loc], j, beta)
            b[loc, j] += out[:, 0] - out[:, 1]
            b[loc, j + 2] += 2 * out[:, 1]
    return b


def replay(k, x, ratio, coeff):
    from .shift import admitted
    from .shift import replay as original

    if not len(x) or not np.any(coeff):
        return original(k, x)
    p, ids = admitted(k, x)
    if not len(p):
        return p
    # Convert to canvas units. Translation is irrelevant for offsets.
    p[:, :4] *= ratio
    p = move(k, x[ids], p, np.full(len(p), ratio), coeff)
    p[:, :4] /= ratio
    return p


def ops(k, m, coeff):
    """Represent every update as an affine row map, composed from the ORIGINAL rows."""
    params = {v.name: v for v in m.graph.initializer}
    out = {}

    def affine(names, mat, offset, start=0):
        for ix, name in enumerate(names):
            desc = {
                "start": int(start),
                "matrix": mat.tolist(),
                "add": (offset if ix else np.zeros_like(offset)).tolist(),
            }
            if desc not in out.setdefault(name, []):
                out[name].append(desc)

    for group, pair in zip(structure(k)[0], coeff, strict=True):
        if not np.any(pair):
            continue
        n, d = data_layout(k)
        rows = np.asarray(pair, "d").reshape(2, n, d)
        for i in group:
            typ = kind(k)
            if typ == "anch":
                if k == "yv2":
                    heads = [
                        (f"model.34.m.{i}", a * 6, a, np.ones(5)) for a in range(3)
                    ]
                else:
                    heads = anchors._branches(k, params, f"model.{anchors.HEAD[k]}", i)
                for prefix, start, a, scale in heads:
                    mat = np.eye(5)
                    mat[:2] += rows[:, a, :5] * scale[None, :] / scale[:2, None]
                    bias = np.zeros(5)
                    bias[:2] = rows[:, a, 5] / scale[:2]
                    affine([prefix + ".weight", prefix + ".bias"], mat, bias, start)
            elif typ == "dfl":
                matrix = np.eye(64)
                shift = np.zeros(64)
                k0 = np.arange(16, dtype="d") - 7.5
                cv = distribution.ASSETS[layout(k)][2] + f".cv2.{i}.2"
                proj = np.kron(np.eye(4), kernel())
                for j in [0, 1]:
                    direction = np.zeros(64)
                    direction[16 * j : 16 * j + 16] = -k0
                    direction[16 * (j + 2) : 16 * (j + 3)] = k0
                    matrix += np.outer(direction, rows[j, 0, :8] @ proj)
                    shift += direction * rows[j, 0, 8]
                affine([cv + ".weight", cv + ".bias"], matrix, shift)
            elif typ == "dist":
                if k in six.KEYS:
                    prefix = f"detect.reg_preds.{i}"
                    names = (prefix + ".weight", prefix + ".bias")
                    copies = 1
                elif k in yakhyo.KEYS:
                    prefix = f"bbox_head.bbox_head.{i}"
                    names = (prefix + ".weight", prefix + ".bias")
                    copies = 2
                else:
                    names = distance._heads(m, params, k)[i][1]
                    copies = 2
                for a in range(copies):
                    b = rows[:, a % n]
                    mat = np.eye(4)
                    shift = np.array([-b[0, 2], -b[1, 2], b[0, 2], b[1, 2]])
                    if k in yakhyo.KEYS:
                        shift /= structure(k)[1][i]
                    mat[:2] -= b[:, [0, 1, 0, 1]]
                    mat[2:] += b[:, [0, 1, 0, 1]]
                    affine(names, mat, shift, 4 * a)
            elif typ == "retina50":
                for a in range(2):
                    mat = np.eye(4)
                    mat[:2] += rows[:, 0, :4]
                    affine(
                        m.graph.node[196 + 10 * i].input[1:],
                        mat,
                        np.r_[rows[:, 0, 4], 0.0, 0.0],
                        4 * a,
                    )
            elif typ == "yunet":
                mat = np.diag(np.r_[1 + rows[:, 0, 0], 1.0, 1.0])
                affine(
                    m.graph.node[59 + 2 * i].input[1:],
                    mat,
                    np.r_[rows[:, 0, 1], 0.0, 0.0],
                )
    return out
