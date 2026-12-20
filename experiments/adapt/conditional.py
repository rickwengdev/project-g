"""Conditional center-only correction from final affine readouts.

Only ONNX parameters and operators are inspected. A constrained Gaussian
mode is a counterfactual feature reference, not a sample or a posterior mean.
"""

from itertools import combinations

import numpy as np
from scipy.special import expit, logit

from . import prior

LEVELS = (0.60, 0.75, 0.90)
GAMMAS = (0.25, 4.0)
CAP = 0.018


def _dual(gram, threshold):
    """Enumerate KKT active sets for one or two linear foreground constraints."""
    n = len(threshold)
    if np.all(threshold <= 0):
        return np.zeros(n)
    for size in range(1, n + 1):
        for subset in combinations(range(n), size):
            idx = list(subset)
            alpha = np.zeros(n)
            alpha[idx] = (
                np.linalg.pinv(gram[np.ix_(idx, idx)], rcond=1.0e-10, hermitian=True)
                @ threshold[idx]
            )
            delta = gram @ alpha
            if (
                np.all(alpha >= -1.0e-10)
                and np.all(delta >= threshold - 1.0e-8)
                and np.allclose(delta[idx], threshold[idx], rtol=1.0e-8, atol=1.0e-8)
            ):
                return alpha
    return None


def _cov(w, j, s, gamma, smooth):
    """Covariance of raw boxes, normalized center tangents and score logits."""
    den = np.sqrt((j * j).sum((0, 2, 3)) + gamma * (s * s).sum((0, 2, 3)))
    rows = np.concatenate([w, j[:2], s])
    den = den[None, :, None, None]
    y = np.divide(rows, den, out=np.zeros_like(rows), where=den > 0)
    flat = y.reshape(len(y), -1)
    total = y.sum((2, 3))
    return (1 - smooth) * (flat @ flat.T) + smooth * (total @ total.T)


def _decode(kind, b, anchor=None):
    """Signed center deviation in units of the decoded width and height."""
    if not np.isfinite(b).all():
        return None
    if kind == "distance":
        extent = b[2:] + b[:2]
        center = 0.5 * (b[2:] - b[:2])
    elif kind == "anchor":
        p = expit(b)
        extent = anchor * (2 * p[2:]) ** 2
        center = 2 * p[:2] - 1.0
    else:
        scale = 0.2 if kind == "ssd" else 1.0
        if np.abs(b[2:] * scale).max() > 30.0:
            return None
        extent = np.exp(scale * b[2:])
        center = b[:2] * (0.1 if kind == "ssd" else 1.0)
    if np.min(extent) <= 1.0e-6:
        return None
    result = center / extent
    if np.max(np.abs(result)) > 0.5:
        return None
    return result


def _tangent(kind, b, w, anchor):
    if kind == "distance":
        return prior._edges(b, w)[1]
    if kind == "anchor":
        p = expit(b)
        size = (anchor * (2 * p[2:]) ** 2).clip(1.0e-6)
        scale = np.r_[2 * p[:2] * (1 - p[:2]) / size, 2 * (1 - p[2:])]
    else:
        loc, wh = (0.1, 0.2) if kind == "ssd" else (1.0, 1.0)
        scale = np.r_[loc * np.exp(np.clip(-wh * b[2:], -30, 30)), wh, wh]
    return w * scale[:, None, None, None]


def _proposal(kind, b, w, z, s, anchor=None):
    """Conservative signed correction, requiring agreement across references."""
    zero = np.zeros(2)
    if not np.any(s) or not np.any(w):
        return zero
    j = _tangent(kind, b, w, anchor)
    candidates = []
    for gamma in GAMMAS:
        for smooth in (0.0, 0.5) if w.shape[2] * w.shape[3] > 1 else (0.0,):
            g = _cov(w, j, s, gamma, smooth)
            v = g[6:, 6:]
            inv = np.linalg.pinv(v, rcond=1.0e-10, hermitian=True)
            c = g[4:6, 6:]
            projected = np.diag(c @ inv @ c.T)
            power = g.diagonal()[4:6]
            strength = np.sqrt(
                np.clip(
                    np.divide(projected, power, out=zero.copy(), where=power > 0), 0, 1
                )
            )
            valid = 0
            for target in LEVELS:
                # If score is p_obj*p_cls then require each >=sqrt(target).
                # For YuNet's geometric mean both must instead reach target.
                q = np.sqrt(target) if kind == "anchor" else target
                alpha = _dual(v, logit(q) - z)
                if alpha is None:
                    return zero
                if not np.any(alpha):
                    continue
                disp = _decode(kind, b + g[:4, 6:] @ alpha, anchor)
                if disp is None:
                    return zero
                candidates.append(disp * strength)
                valid += 1
            if valid < 2:
                return zero
    x = np.stack(candidates)
    same = (x.min(0) > 1.0e-9) | (x.max(0) < -1.0e-9)
    update = -np.sign(x[0]) * np.minimum(CAP, 0.25 * np.abs(x).min(0))
    return np.where(same, update, 0.0)


def _consensus(rows):
    """Require a strict majority of all anchors; abstentions remain in denominator."""
    x = np.stack(rows)
    y = np.zeros(2)
    for sign in (-1.0, 1.0):
        for axis in range(2):
            col = x[:, axis]
            selected = col[col * sign > 0]
            if len(selected) * 2 > len(x):
                y[axis] = np.median(selected)
    return y


def _anchor_rows(key, params, read, named, i):
    seven = key.startswith("y7")
    anchors = (prior._Y7 if seven else prior._Y5)[i] / float(8 << i)
    names = [
        k
        for k in params
        if k.startswith("model.") and k.endswith(".m.0.weight") and k.count(".") == 4
    ]
    if len(names) != 1:
        raise ValueError("Unexpected detector layout")
    prefix = names[0].removesuffix(".m.0.weight")
    main = prefix + f".m.{i}"
    width = params[main + ".bias"].dims[0]
    if width not in (18, 48):
        raise ValueError("Unexpected anchor width")
    for a, anchor in enumerate(anchors):
        if seven and a:
            b, w = named(prefix + f".m_kpt.{i}")
            start = 21 * a - 18
        else:
            b, w = named(main)
            start = (width // 3) * a
            if seven:
                shift = read(prefix + f".ia.{i}.implicit").ravel()
                gain = read(prefix + f".im.{i}.implicit").ravel()
                b = gain * (b + w[:, :, 0, 0] @ shift)
                w = w * gain[:, None, None, None]
        idx = start + np.array([0, 1, 2, 3, 4, 5 if width == 18 else 15])
        b, w = b[idx], w[idx]
        yield _proposal("anchor", b[:4], w[:4], b[4:], w[4:], anchor)


def _shared_distance(g):
    prod = {o: n for n in g.node for o in n.output}

    def input_of(o):
        n = prod[o.name]
        while n.op_type in ("Transpose", "Reshape", "Sigmoid", "Mul"):
            n = prod[n.input[0]]
        if n.op_type != "Conv":
            raise ValueError("Expected direct box and score readouts")
        return n.input[0]

    return [input_of(g.output[i]) == input_of(g.output[i + 3]) for i in range(3)]


def estimate(key, m):
    """Return stride-specific [dx,dy,0,0,0] for matching head layouts."""
    t = np.zeros((3, 5), "d")
    if key.startswith(("yolo8", "yolo11", "yolo12")):
        # Distinct final feature branches have an unobservable relative basis.
        # Branch alignment cannot be inferred from equal channel counts.
        return t
    g = m.graph
    params = {p.name: p for p in g.initializer}
    read, conv, named = prior._linear(params)
    if key.startswith("scrfd"):
        shared = _shared_distance(g)
        heads = prior._distances(g, params, read, conv)
    for i in range(3):
        if key.startswith(("y5", "y7", "yolo5")):
            t[i, :2] = _consensus(list(_anchor_rows(key, params, read, named, i)))
        elif key.startswith("scrfd"):
            if not shared[i]:
                continue
            z, s = heads[i]
            b, w = heads[i + 3]
            t[i, :2] = _consensus(
                [
                    _proposal(
                        "distance",
                        b[a : a + 4],
                        w[a : a + 4],
                        z[j : j + 1],
                        s[j : j + 1],
                    )
                    for j, a in enumerate((0, 4))
                ]
            )
        elif key == "retina50":
            box, cls = g.node[196 + 10 * i], g.node[227 + 10 * i]
            if box.input[0] != cls.input[0]:
                continue
            b, w = conv(box)
            z, s = conv(cls)
            t[i, :2] = _consensus(
                [
                    _proposal(
                        "ssd",
                        b[a : a + 4],
                        w[a : a + 4],
                        (z[j + 1] - z[j]).reshape(1),
                        (s[j + 1] - s[j])[None],
                    )
                    for j, a in ((0, 0), (2, 4))
                ]
            )
        elif key == "yunet":
            indices = [52 + 2 * i, 58 + 2 * i, 64 + 2 * i]
            if len({g.node[k].input[0] for k in indices}) != 1:
                continue
            b, w = prior._yu(g, conv, indices[1])
            first = prior._yu(g, conv, indices[0])
            second = prior._yu(g, conv, indices[2])
            z, s = (np.concatenate(xs) for xs in zip(first, second, strict=True))
            t[i, :2] = _proposal("depthwise", b, w, z, s)
        else:
            raise KeyError(key)
    if not np.isfinite(t).all():
        raise ValueError("Non-finite conditional estimate")
    return t
