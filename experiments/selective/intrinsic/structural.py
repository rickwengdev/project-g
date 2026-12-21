"""A no-forward ablation based on moments of squared terminal kernel paths.

The common input lattice to each pair of heads is the reference plane.
Ignore input values, spatially constant gates and cross-path interference.
This is an algebraic baseline, not a physical receptive-field measurement.
"""

import numpy as np
from onnx import numpy_helper as nh
from scipy.special import softmax

from .. import cert
from .decide import CAP
from .heads import STRIDES, kind, offsets, outputs


def _pass(weights, groups, prob, first):
    """Pull a zeroth and two first moments through one convolution."""
    w = np.asarray(weights, "d")
    count, channels, ny, nx = w.shape
    if count != len(prob) or count % groups:
        raise ValueError("Invalid channel groups")
    y, x = np.mgrid[:ny, :nx]
    xy = np.stack([x - (nx - 1) / 2, y - (ny - 1) / 2])
    sq = w * w
    total = sq.sum((2, 3)).reshape(groups, count // groups, channels)
    offset = np.einsum("oiyx,cyx->oic", sq, xy).reshape(
        groups, count // groups, channels, 2
    )
    p = np.asarray(prob).reshape(groups, -1)
    f = np.asarray(first).reshape(groups, -1, 2)
    new = np.einsum("go,goi->gi", p, total)
    new_f = np.einsum("gok,goi->gik", f, total) + np.einsum("go,goik->gik", p, offset)
    scale = new.sum()
    if scale <= 0 or not np.isfinite(scale):
        return None
    return new.reshape(-1) / scale, new_f.reshape(-1, 2) / scale


def path_moment(chain):
    p, f = np.ones(1), np.zeros((1, 2))
    for w, g in chain:
        result = _pass(w, g, p, f)
        if result is None:
            return None
        p, f = result
    return f.sum(0)


def _paired(k, m, i, params):
    """Distinct score and regression towers, pulled back to the first common input."""
    conv = {n.output[0]: n for n in m.graph.node}
    target = outputs(k, m)[i]

    def chain(name):
        n = conv[name]
        nodes = []
        while n.op_type == "Conv":
            nodes.append(n)
            prev = conv[n.input[0]]
            if prev.op_type != "Mul":
                break
            left, right = (conv[z] for z in prev.input)
            if left.op_type == "Sigmoid":
                left, right = right, left
            if right.op_type != "Sigmoid" or right.input[0] != left.output[0]:
                break
            n = left
        return nodes

    reg, cls = [chain(v) for v in target]
    common = {n.input[0] for n in cls}
    cut = next(n.input[0] for n in reg if n.input[0] in common)

    def filters(nodes):
        out = []
        for n in nodes:
            w = nh.to_array(params[n.input[1]]).astype("d")
            groups = next((a.i for a in n.attribute if a.name == "group"), 1)
            if any(
                tuple(a.ints) != (1, 1)
                for a in n.attribute
                if a.name in {"strides", "dilations"}
            ):
                raise ValueError("Expected unit stride head operators")
            out.append((w, groups))
            if n.input[0] == cut:
                break
        return out

    score = path_moment(filters(cls))
    (mat, group), *tail = filters(reg)
    if group != 1:
        raise ValueError("Grouped final regression")
    b = nh.to_array(params[reg[0].input[2]]).astype("d")
    if k.startswith("m6"):
        b, mat = b[:4], mat[:4]
    else:
        bins = np.arange(16, dtype="d")
        p = softmax(b.reshape(4, 16), axis=1)
        b = p @ bins
        mat = np.einsum(
            "ok,okchw->ochw",
            p * (bins - b[:, None]),
            mat.reshape(4, 16, *mat.shape[1:]),
        )
    geometric = [
        path_moment([((mat[j + 2 : j + 3] - mat[j : j + 1]) * 0.5, 1), *tail])
        for j in range(2)
    ]
    size = (b[:2] + b[2:]) * STRIDES[i]
    yield score, geometric, size


def _local(k, m, i, params):
    read, conv, named = cert.prior._linear(params)
    for j, (style, b, w, z, s, unit, _) in enumerate(
        cert._affines(k, m.graph, i, params, read, conv, named)
    ):
        derivative = cert.prior._product(z, s, root=style == "cell")[1]
        score = path_moment([(derivative, 1)])
        if style == "distance":
            direction = w[2:] - w[:2]
        else:
            direction = w[:2]
        geometric = [path_moment([(direction[l : l + 1], 1)]) for l in (0, 1)]
        _, wh = cert._coords(style, b[None], unit)
        size = wh[0] * (offsets(k, i, j)[1] if style == "ssd" else STRIDES[i])
        yield score, geometric, size


def structural(k, m):
    params = {x.name: x for x in m.graph.initializer}
    f = _paired if k.startswith("m6") or kind(k) == "dfl" else _local
    raw = np.zeros((3, 5), "d")
    levels = []
    for i in range(3):
        info = []
        for score, geometric, wh in f(k, m, i, params):
            if score is None or any(v is None for v in geometric):
                info.append({"reason": "flat_kernel"})
            elif np.min(wh) <= 1e-6 or not np.isfinite(wh).all():
                info.append({"reason": "invalid_bias_extent"})
            else:
                center = np.array([geometric[0][0], geometric[1][1]])
                info.append(
                    {
                        "score_offset": score.tolist(),
                        "geometric_offset": center.tolist(),
                        "size": wh.tolist(),
                        "relative_step": ((score - center) * STRIDES[i] / wh).tolist(),
                    }
                )
        levels.append(info)
    for group in cert._ties(m, k):
        steps = [
            a["relative_step"] for i in group for a in levels[i] if "relative_step" in a
        ]
        if steps:
            raw[group, :2] = np.clip(np.mean(steps, axis=0), -CAP, CAP)
    return raw, {"raw": raw.tolist(), "levels": levels, "forwards": 0, "vjp": 0}
