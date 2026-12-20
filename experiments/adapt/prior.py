"""Analytic detector-head priors. No image, label, checkpoint table or inference.

Readouts are differentiated at zero feature activation. This is a structural
reference point, not a prediction about the distribution of real faces.
"""

from itertools import combinations

import numpy as np
from onnx import numpy_helper as nh
from scipy.special import expit, softmax

AXES = ("x", "y", "w", "h")
PAIRS = tuple(combinations(range(4), 2))
FEATURES = (
    "cx_over_width",
    "cy_over_height",
    "log_width_over_stride",
    "log_height_over_stride",
    "score_logit",
    *("energy_" + a for a in AXES),
    *("cos_" + AXES[i] + AXES[j] for i, j in PAIRS),
    *("support_" + a for a in AXES),
    "support_score",
)

# Published decoder constants, not calibration parameters.
_Y5 = np.array(
    [[4, 5, 8, 10, 13, 16], [23, 29, 43, 55, 73, 105], [146, 217, 231, 300, 335, 433]],
    "d",
).reshape(3, 3, 2)
_Y7 = np.array(
    [[4, 5, 6, 8, 10, 12], [15, 19, 23, 30, 39, 52], [72, 97, 123, 164, 209, 297]], "d"
).reshape(3, 3, 2)


def _gram(rows):
    """One vote per nonzero incoming channel, including its spatial dimensions."""
    x = rows.reshape(len(rows), rows.shape[1], -1)
    norm = np.sqrt(np.square(x).sum((0, 2), keepdims=True))
    x = np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)
    power = np.square(x).sum(2)
    flat = x.reshape(len(x), -1)
    gram = flat @ flat.T
    d = gram.diagonal()
    scale = np.sqrt(np.outer(d, d))
    corr = np.divide(gram, scale, out=np.zeros_like(gram), where=scale > 0)
    denom = np.square(power).sum(1) * power.shape[1]
    support = np.divide(d**2, denom, out=np.zeros_like(d), where=denom > 0)
    return d / d.sum() if d.sum() > 0 else d, corr, support


def _summary(b, geometry, score, shared=True):
    # A separate classifier branch has no identified correspondence between
    # regression/score channels. Never align them solely because widths match.
    power, corr, support = _gram(geometry)
    stack = np.concatenate([geometry, score]) if shared else score
    support_s = _gram(stack)[2][-1]
    return np.r_[b, power, [corr[i, j] for i, j in PAIRS], support, support_s]


def _edges(z, w):
    # Center displacement / reference width and log-scale tangent at the
    # bias-only box. Use one stride as fallback for degenerate signed distances.
    total = z[:2] + z[2:]
    size = np.where(total > 1.0e-6, total, 1.0)
    center = (z[2:] - z[:2]) / (2 * size)
    denom = size[:, None, None, None]
    geom = np.concatenate([(w[2:] - w[:2]) / (2 * denom), (w[2:] + w[:2]) / denom])
    return np.r_[center, np.log(size)], geom


def _dfl(z, w):
    # Differentiate the four distribution means, not the unidentifiable
    # per-side softmax origins.
    bias = z.reshape(4, 16)
    probs = softmax(bias - bias[:, :1], axis=1)
    weights = w.reshape(4, 16, *w.shape[1:])
    bins = np.arange(16, dtype="d")
    means = probs @ bins
    slopes = probs * (bins[None, :] - means[:, None])
    rows = np.einsum("ij,ijchw->ichw", slopes, weights - weights[:, :1])
    return _edges(means, rows)


def _product(z, w, root=False):
    # logit(sigmoid(a)*sigmoid(b)), optionally with YuNet's square root.
    multiplier = 0.5 if root else 1.0
    logp = -multiplier * np.logaddexp(0.0, -z).sum()
    den = max(float(-np.expm1(logp)), 1.0e-12)
    factor = multiplier * expit(-z) / den
    return logp - np.log(den), np.einsum("i,ichw->chw", factor, w)[None]


def _linear(params):
    def read(name):
        return nh.to_array(params[name]).astype("d")

    def conv(node):
        if node.op_type != "Conv" or len(node.input) != 3:
            raise ValueError("Expected final affine convolution")
        return read(node.input[2]), read(node.input[1])

    def named(prefix):
        return read(prefix + ".bias"), read(prefix + ".weight")

    return read, conv, named


def _describe_anchors(key, params, read, named, level):
    seven = key.startswith("y7")
    anchors = (_Y7 if seven else _Y5)[level] / float(8 << level)
    names = [
        k
        for k in params
        if k.startswith("model.") and k.endswith(".m.0.weight") and k.count(".") == 4
    ]
    if len(names) != 1:
        raise ValueError("Unknown anchor layout")
    prefix = names[0].removesuffix(".m.0.weight")
    main = prefix + ".m." + str(level)
    identity = not seven and params[main + ".bias"].dims[0] == 18
    if not seven and not identity and params[main + ".bias"].dims[0] != 48:
        raise ValueError("Expected YOLOv5 3x6 or 3x16 outputs")
    out = []
    for a, scale in enumerate(anchors):
        if seven and a:
            b, w = named(prefix + ".m_kpt." + str(level))
            offset = 21 * a - 18
        else:
            b, w = named(main)
            offset = 0 if seven else (6 if identity else 16) * a
            if seven:
                k = read(prefix + ".ia." + str(level) + ".implicit").ravel()
                gain = read(prefix + ".im." + str(level) + ".implicit").ravel()
                b = gain * (b + w[:, :, 0, 0] @ k)
                w = w * gain[:, None, None, None]
        idx = np.array([0, 1, 2, 3, 4, 5 if seven or identity else 15]) + offset
        b, w = b[idx], w[idx]
        p = expit(b[:4])
        size = (scale * (2 * p[2:]) ** 2).clip(1.0e-6)
        center = (2 * p[:2] - 1.0) / size
        jac = np.r_[2 * p[:2] * (1 - p[:2]) / size, 2 * (1 - p[2:])]
        geom = w[:4] * jac[:, None, None, None]
        bias, score = _product(b[4:], w[4:])
        out.append(_summary(np.r_[center, np.log(size), bias], geom, score))
    return np.mean(out, 0)


def _distances(graph, params, read, conv):
    producers = {v: n for n in graph.node for v in n.output}

    def at(name):
        n = producers[name]
        while n.op_type in ("Transpose", "Reshape", "Sigmoid"):
            n = producers[n.input[0]]
        scale = 1.0
        if n.op_type == "Mul":
            scale = read(n.input[1]).item()
            n = producers[n.input[0]]
        b, w = conv(n)
        return b * scale, w * scale

    return [at(g.name) for g in graph.output[:6]]


def _yu(graph, conv, i):
    # Compose pointwise and depthwise readouts at an interior pixel.
    shift, one = conv(graph.node[i])
    bias, depth = conv(graph.node[i + 1])
    return bias + shift * depth.sum((1, 2, 3)), one * depth


def describe(key, m):
    """Return finite float64 [3,20], one row per stride 8,16,32."""
    graph = m.graph
    params = {v.name: v for v in graph.initializer}
    read, conv, named = _linear(params)
    result = []
    if key.startswith("scrfd"):
        heads = _distances(graph, params, read, conv)
    for i in range(3):
        if key.startswith(("y5", "y7", "yolo5")):
            value = _describe_anchors(key, params, read, named, i)
        elif key.startswith("scrfd"):
            s, q = heads[i]
            b, w = heads[i + 3]
            rows = []
            for j in range(2):
                k = slice(4 * j, 4 * j + 4)
                ref, geom = _edges(b[k], w[k])
                rows.append(_summary(np.r_[ref, s[j]], geom, q[j : j + 1]))
            value = np.mean(rows, 0)
        elif key.startswith(("yolo8", "yolo11", "yolo12")):
            suffix = f".cv2.{i}.2.weight"
            matches = [
                k.removesuffix(suffix)
                for k in params
                if k.endswith(suffix) and list(params[k].dims)[:1] == [64]
            ]
            matches = [k for k in matches if k + ".dfl.conv.weight" in params]
            if len(matches) != 1:
                raise ValueError("Unknown DFL layout")
            ref, geom = _dfl(*named(matches[0] + f".cv2.{i}.2"))
            s, q = named(matches[0] + f".cv3.{i}.2")
            value = _summary(np.r_[ref, s], geom, q, False)
        elif key == "retina50":
            b, w = conv(graph.node[196 + 10 * i])
            s, q = conv(graph.node[227 + 10 * i])
            rows = []
            for a in range(2):
                k = slice(4 * a, 4 * a + 4)
                axes = np.r_[0.1, 0.1, 0.2, 0.2]
                scale = np.log((2.0 + 2 * a) * (2**i))
                ref = b[k] * axes
                ref[:2] *= np.exp(-ref[2:])
                axes[:2] *= np.exp(-ref[2:])
                ref[2:] += scale
                z = s[2 * a + 1] - s[2 * a]
                score = q[2 * a + 1] - q[2 * a]
                rows.append(
                    _summary(
                        np.r_[ref, z], w[k] * axes[:, None, None, None], score[None]
                    )
                )
            value = np.mean(rows, 0)
        elif key == "yunet":
            b, w = _yu(graph, conv, 58 + 2 * i)
            first = _yu(graph, conv, 52 + 2 * i)
            second = _yu(graph, conv, 64 + 2 * i)
            z, q = _product(
                *(np.concatenate(xs) for xs in zip(first, second, strict=True)),
                root=True,
            )
            axis = np.r_[np.exp(-b[2:]), 1.0, 1.0]
            value = _summary(np.r_[b * axis, z], w * axis[:, None, None, None], q)
        else:
            raise KeyError(key)
        result.append(value)
    out = np.asarray(result, "d")
    if out.shape != (3, len(FEATURES)) or not np.isfinite(out).all():
        raise ValueError("Invalid detector-head description")
    return out


def _trust(x):
    """Scale each update by its independent, channel-supported tangent fraction."""
    out = np.zeros((3, 5), "d")
    for i, row in enumerate(x):
        g = np.eye(4)
        for (a, b), c in zip(PAIRS, row[9:15], strict=True):
            g[a, b] = g[b, a] = c
        for j in range(4):
            other = np.arange(4) != j
            c = g[j, other]
            independent = np.clip(
                1 - c @ np.linalg.pinv(g[other][:, other], hermitian=True) @ c, 0, 1
            )
            energy = min(1.0, 4 * row[5 + j])
            out[i, j] = np.sqrt(energy * row[15 + j] * independent)
        out[i, 4] = np.sqrt(row[19]) / (1 + np.abs(row[4]))
    return out.clip(0, 1)


def trust(key, m):
    return _trust(describe(key, m))


def fully_unlabeled(key, m):
    """Conservative zero-feature centering and relative confidence attenuation."""
    x = describe(key, m)
    t = _trust(x)
    y = np.zeros((3, 5), "d")
    y[:, :2] = -0.018 * t[:, :2] * np.tanh(x[:, :2] / 0.10)
    active = t[:, 4] > 0
    y[active, 4] = 0.06 * (t[active, 4] - t[:, 4].max())
    return y
