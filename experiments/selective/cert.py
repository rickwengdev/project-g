"""Data-free, robust center updates with independently checkable abstention.

The certified risk is squared edge error on a specified uncertainty set of
detector-head responses. No claim is made about AP or unknown annotations.
Inputs are a decoder layout and a float ONNX model, never a corpus.
"""

import hashlib
import json
from itertools import product

import numpy as np
from scipy.special import expit, logit, softmax

from experiments.adapt import prior, project

VERSION = "response-envelope-2"
TARGETS = (0.55, 0.80)
POWERS = (0.5, 1.0, 2.0)
CAP = 0.018
ORIGIN_TOL = 0.001
HALF_SIZE_TOL = 0.01
EPS = 1.0e-6
WEIGHT_BAND = (0.5, 2.0)
FRACTIONS = (1.0, 0.5, 0.25, 0.125)


def _finite(a):
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite readout")
    return a


def _affines(key, g, i, params, read, conv, named):
    """Read per-anchor score and regression maps in the SAME activation basis."""
    prod = {t: n for n in g.node for t in n.output}

    def end(o):
        n = prod[o.name]
        while n.op_type in ("Transpose", "Reshape", "Mul", "Sigmoid"):
            n = prod[n.input[0]]
        if n.op_type != "Conv":
            raise ValueError("Not an affine output")
        return n

    def common(nodes):
        inputs = {n.input[0] for n in nodes}
        if len(inputs) != 1:
            raise ValueError("Unidentified input alignment")
        return prod[next(iter(inputs))].op_type == "Relu"

    if key.startswith("ys"):
        by_weight = {n.input[1]: n for n in g.node if n.op_type == "Conv"}
        score = by_weight[f"class_head.class_head.{i}.weight"]
        box = by_weight[f"bbox_head.bbox_head.{i}.weight"]
        pos = common([box, score])
        b, w = conv(box)
        z, s = conv(score)
        (post,) = [n for n in g.node if box.output[0] in n.input]
        if post.op_type == "Mul":
            factor = read(post.input[1]).item()
            if factor <= 0 or not np.isfinite(factor):
                raise ValueError("Invalid distance gain")
            b, w = factor * b, factor * w
        elif post.op_type != "Transpose":
            raise ValueError("Expected direct distances")
        if len(b) != 8 or len(z) != 2:
            raise ValueError("Unexpected class or edge count")
        for j in (0, 1):
            sl = slice(4 * j, 4 * j + 4)
            yield "distance", b[sl], w[sl], z[j : j + 1], s[j : j + 1], None, pos
    elif key.startswith("scrfd"):
        h = prior._distances(g, params, read, conv)
        pos = common([end(g.output[i]), end(g.output[3 + i])])
        z, s = h[i]
        b, w = h[3 + i]
        for j in (0, 1):
            sl = slice(4 * j, 4 * j + 4)
            yield "distance", b[sl], w[sl], z[j : j + 1], s[j : j + 1], None, pos
    elif key == "retina50":
        box, score = g.node[196 + 10 * i], g.node[227 + 10 * i]
        pos = common([box, score])
        b, w = conv(box)
        z, s = conv(score)
        for j in (0, 1):
            sl = slice(4 * j, 4 * j + 4)
            diff = s[2 * j + 1] - s[2 * j]
            contrast = z[2 * j + 1] - z[2 * j]
            yield "ssd", b[sl], w[sl], np.array([contrast]), diff[None], None, pos
    elif key == "yunet":
        inds = [k + 2 * i for k in (58, 52, 64)]
        pos = common([g.node[k] for k in inds])
        if any(g.node[k + 1].input[0] != g.node[k].output[0] for k in inds):
            raise ValueError("Unexpected depthwise path")
        (b, w), (z1, s1), (z2, s2) = [prior._yu(g, conv, k) for k in inds]
        yield "cell", b, w, np.r_[z1, z2], np.concatenate([s1, s2]), None, pos
    elif key.startswith(("yolo5", "y5", "y7")):
        seven = key.startswith("y7")
        anchors = (prior._Y7 if seven else prior._Y5)[i] / float(8 << i)
        (name,) = [
            k.removesuffix(".m.0.weight")
            for k in params
            if k.startswith("model.")
            and k.endswith(".m.0.weight")
            and k.count(".") == 4
        ]
        main = name + f".m.{i}"
        b0, w0 = named(main)
        count = len(b0)
        if count not in (18, 48):
            raise ValueError("Unexpected anchor width")
        for j, unit in enumerate(anchors):
            if seven and j:
                b, w = named(name + f".m_kpt.{i}")
                off = j * 21 - 18
            elif seven:
                sh = read(name + f".ia.{i}.implicit").ravel()
                k = read(name + f".im.{i}.implicit").ravel()
                b = k * (b0 + w0[:, :, 0, 0] @ sh)
                w = w0 * k[:, None, None, None]
                off = 0
            else:
                b, w, off = b0, w0, count // 3 * j
            idx = off + np.array([0, 1, 2, 3, 4, 5 if count == 18 else 15])
            b, w = b[idx], w[idx]
            yield "anchor", b[:4], w[:4], b[4:], w[4:], unit, False
    else:
        raise KeyError("Unknown affine decoder")


def _coords(kind, r, unit):
    """Centers relative to the decoder reference, extents in common units."""
    if kind in ("dfl", "distance"):
        if r.ndim == 3:
            r = r[:, 0, :]
        if kind == "dfl":
            r = softmax(r.reshape(-1, 4, 16), axis=2) @ np.arange(16, dtype="d")
        c = 0.5 * (r[:, 2:] - r[:, :2])
        wh = r[:, 2:] + r[:, :2]
    elif kind == "anchor":
        p = expit(r)
        c = 2 * p[:, :2] - 1.0
        wh = unit * (2 * p[:, 2:]) ** 2
    else:
        if abs(r[:, 2:]).max() > 40:
            raise ValueError("Invalid log extent")
        c, wh = (
            (0.1 * r[:, :2], np.exp(0.2 * r[:, 2:]))
            if kind == "ssd"
            else (r[:, :2] - 0.5, np.exp(r[:, 2:]))
        )
    return c, wh


def _boundary(kind, ows, origin):
    """First bracket on an outward ray. No assumption of global monotonicity."""

    def confidence(a):
        v = expit(ows(a)).prod(1)
        return np.sqrt(v) if kind == "cell" else v

    n = len(origin)
    scale = 2.0 ** np.arange(-6, 9)
    grid = np.tile(scale, n)
    probs = confidence(grid)
    p0 = confidence(np.zeros(n))
    levels = p0[:, None] + (1 - p0[:, None]) * np.asarray(TARGETS)
    mask = probs.reshape(n, -1, 1) >= levels[:, None, :]
    good = mask.any(1)
    hi = scale[mask.argmax(1)]
    lo = np.where(hi == scale[0], 0.0, hi * 0.5)
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        hit = confidence(mid.ravel()).reshape(n, -1) >= levels
        lo = np.where(hit, lo, mid)
        hi = np.where(hit, mid, hi)
    achieved = confidence(hi.ravel()).reshape(n, -1)
    good &= np.isfinite(achieved) & (achieved >= levels - 1.0e-8)
    return hi, good, achieved


def _affine_profiles(kind, b, w, z, s, unit, positive):
    """A power family of nonnegative, channel-gauge invariant score rays."""
    if positive and np.all(s <= 0):
        upper = float(expit(z).prod())
        if kind == "cell":
            upper = float(np.sqrt(upper))
        if upper < min(TARGETS):
            return None, {"status": "excluded_by_score_bound", "upper": upper}
    # Dimensionless center/log-size tangent in the reference chart.
    if kind == "distance":
        geom = prior._edges(b, w)[1]
    elif kind == "anchor":
        p = expit(b)
        deriv = np.r_[
            2 * p[:2] * (1 - p[:2]) / (unit * (2 * p[2:]) ** 2).clip(1.0e-8),
            2 * (1 - p[2:]),
        ]
        geom = w * deriv[:, None, None, None]
    else:
        factor = np.r_[0.1, 0.1, 0.2, 0.2] if kind == "ssd" else np.ones(4)
        geom = w * factor[:, None, None, None]
    _, grad = prior._product(z, s, root=kind == "cell")
    a = grad[0]
    if not np.any(geom):
        return None, {"status": "flat_regression"}
    den = np.sqrt(np.square(a).sum((1, 2)) + np.square(geom).sum((0, 2, 3)))[
        :, None, None
    ]
    d = np.divide(a, den, out=np.zeros_like(a), where=den > 0).clip(0)
    rays = []
    for exponent in POWERS:
        pulse = d**exponent
        for eta in (0.0, 0.5) if np.prod(a.shape[1:]) > 1 else (0.0,):
            field = (1 - eta) * pulse + eta * pulse.mean((1, 2), keepdims=True)
            h = np.divide(field, den, out=np.zeros_like(a), where=den > 0)
            scale = (a * h).sum()
            if scale <= 1.0e-12:
                return None, {"status": "no_positive_ray"}
            rays.append(h / scale)
    hz = np.stack(rays).reshape(len(rays), -1)
    cls = hz @ s.reshape(len(s), -1).T
    reg = hz @ w.reshape(len(b), -1).T

    def score(u):
        return z + np.repeat(cls, len(u) // len(rays), axis=0) * u[:, None]

    alpha, ok, achieved = _boundary(kind, score, rays)
    boxes = b + alpha[:, :, None] * reg[:, None, :]
    return _profile(boxes.reshape(-1, len(b)), ok, achieved, kind, unit)


def _chain(terminal, producer, params, limit=None):
    """Dense or depthwise convolutions on a spatially constant interior field."""
    seq = []
    node = terminal
    while node.op_type == "Conv":
        if len(seq) > 9:
            raise ValueError("Head too deep")
        w, b = (prior.nh.to_array(params[k]).astype("d") for k in node.input[1:])
        group = next((a.i for a in node.attribute if a.name == "group"), 1)
        if any(tuple(v.ints) != (1, 1) for v in node.attribute if v.name == "strides"):
            raise ValueError("Stride changed at common feature cut")
        norm2 = np.square(w).sum((2, 3))
        mat = w.sum((2, 3))
        if group == 1:
            norm2 = norm2.sum(0)
        elif group == len(w) and w.shape[1] == 1:
            mat = np.diag(mat[:, 0])
            norm2 = norm2[:, 0]
        else:
            raise ValueError("Unsupported grouped readout")
        seq.append((mat, b, norm2))
        if limit is not None and len(seq) == limit:
            break
        layer = producer[node.input[0]]
        if layer.op_type != "Mul":
            break
        left, right = (producer[k] for k in layer.input)
        if left.op_type == "Sigmoid":
            left, right = right, left
        if right.op_type != "Sigmoid" or right.input[0] != left.output[0]:
            break
        if left.op_type != "Conv":
            break
        node = left
    return seq[::-1]


def _dc(x, chain, gradient=False):
    """Exact evaluation on constant fields and pullback of scalar logits."""
    factors = []
    for j, (mat, b, _) in enumerate(chain):
        x = x @ mat.T + b
        if j + 1 < len(chain):
            p = expit(x)
            factors.append(p + x * p * (1 - p))
            x = x * p
    if not gradient:
        return x
    g = chain[-1][0]
    if len(g) != 1:
        raise ValueError("Only foreground logit gradients")
    for (mat, _, _), factor in zip(chain[-2::-1], factors[::-1], strict=True):
        g = (g * factor) @ mat
    return g.ravel()


def _directions(score, norm, exponent):
    """Projected class ascent from zero. The search itself proves nothing.

    A verified endpoint will be an interior constant feature field, not an
    assertion that some image maps to it. The three powers probe distinct
    channel concentration assumptions without any labels or model scores.
    """
    inv = np.divide(1.0, norm, out=np.zeros_like(norm), where=norm > 0)

    def value(v):
        return float(_dc((v * inv)[None], score)[0, 0])

    x = np.zeros_like(norm)
    z = value(x)
    start = expit(z)
    targets = start + (1 - start) * np.asarray(TARGETS)
    raised = targets + 0.02 * (1 - targets)
    hits = []
    # On a crossing interval keep the endpoint above the specified level,
    # even if the nonlinear score is not globally monotone along the ray.
    for _ in range(20):
        if len(hits) == len(targets):
            break
        grad = _dc((x * inv)[None], score, True) * inv
        step = np.sign(grad) * np.abs(grad) ** exponent
        scale = grad @ step
        if not np.isfinite(scale) or scale < 1.0e-12:
            break
        step *= np.clip(1.3 * (logit(raised[-1]) - z), 0.25, 10.0) / scale
        for frac in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
            y = np.maximum(x + frac * step, 0.0)
            if np.linalg.norm(y) <= 8 * np.sqrt(len(y)) and value(y) > z + 1.0e-6:
                break
        else:
            break
        while len(hits) < len(targets) and expit(value(y)) >= raised[len(hits)]:
            lo, hi = 0.0, 1.0
            p = raised[len(hits)]
            for _ in range(28):
                m = 0.5 * (lo + hi)
                if expit(value(x + m * (y - x))) >= p:
                    hi = m
                else:
                    lo = m
            hits.append(((x + hi * (y - x)) * inv, float(targets[len(hits)])))
        x, z = y, value(y)
    return hits


def _ibp(x, radius, chain):
    """Interval propagation on the actual shared constant-feature branch."""
    lo = (x - radius).clip(0)
    hi = x + radius
    for i, (w, b, _) in enumerate(chain):
        mid = (lo + hi) * 0.5 @ w.T + b
        half = (hi - lo) * 0.5 @ np.abs(w).T
        lo, hi = mid - half, mid + half
        if i + 1 < len(chain):
            p, q = lo * expit(lo), hi * expit(hi)
            # SiLU has a single minimum. Widen the enclosure across the
            # critical point; the decimal interval safely brackets it.
            crossing = (lo <= -1.27846) & (hi >= -1.27847)
            lo = np.where(crossing, -0.27847, np.minimum(p, q))
            hi = np.maximum(p, q)
    return lo, hi


def _expectation_range(x, r):
    """Exact min/max of a 16-bin softmax mean over independent logit intervals.

    At an optimum the sign of the partial derivative is the sign of bin
    minus expected index, so only a sorted prefix and suffix can be active.
    """
    shape = (-1, 4, 16)
    low, high = (x - r).reshape(shape), (x + r).reshape(shape)
    if (
        not (np.isfinite(low).all() and np.isfinite(high).all())
        or (high - low.min(2, keepdims=True)).max() > 500
    ):
        raise ValueError("Ill-conditioned interval over distribution logits")
    split = np.arange(17)[:, None] > np.arange(16)

    def endpoint(a, b, fn):
        z = np.where(split, a[:, :, None, :], b[:, :, None, :])
        return fn(softmax(z, axis=3) @ np.arange(16, dtype="d"), axis=2)

    return endpoint(high, low, np.min), endpoint(low, high, np.max)


def _controlled_dfl(cut, geom, score, direct=False):
    """Find and enclose a constant-feature neighborhood at each confidence."""
    # A finite impossibility certificate valid even outside the constant field.
    # SiLU(t) >= -1/e. Nonpositive final scalar weights suffice for an upper bound.
    if len(score) > 1 and np.all(score[-1][0] <= 0):
        upper = float(expit(score[-1][1][0] - score[-1][0].sum() / np.e))
        if upper < min(TARGETS):
            return None, {
                "status": "excluded_by_score_bound",
                "upper": upper,
                "cut": cut,
            }
    norm = np.sqrt(score[0][2] + geom[0][2])
    refs = [hit for power in POWERS for hit in _directions(score, norm, power)]
    total = len(POWERS) * len(TARGETS)
    meta = {
        "cut": cut,
        "channels": len(norm),
        "branch_depth": [len(geom), len(score)],
        "total": total,
        "hits": 0,
        "solver_hits": len(refs),
    }
    if not refs:
        return None, dict(meta, status="no_verified_crossing")
    x = np.vstack([v for v, t in refs])
    targets = np.array([t for v, t in refs])

    # Strip the additive gauge jointly from the weight and bias of every bin.
    # This tightens the interval and keeps class alignment independent.
    def centered(v):
        a = v.reshape(4, 16, *v.shape[1:])
        a = a - a[:, :1]
        return (a - a.mean(1, keepdims=True)).reshape(v.shape)

    mat, bias, scale = geom[-1]
    if not direct:
        geom = geom[:-1] + [(centered(mat), centered(bias), scale)]
    raw = _dc(x, geom)
    center, width = _coords("distance" if direct else "dfl", raw, None)
    if width.min() < 1.0e-6:
        return None, dict(meta, status="degenerate_extent")
    inv = np.divide(1.0, norm, out=np.zeros_like(norm), where=norm > 0)
    # Radius is selected by score and numerical enclosure only; the center
    # sign and decision are not inspected when reducing the neighborhood.
    for r in (1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6, 1.0e-7, 1.0e-8):
        floor = expit(_ibp(x, r * inv, score)[0][:, 0])
        if not (floor >= targets).all():
            continue
        lo, hi = _ibp(x, r * inv, geom)
        radius = np.maximum(raw - lo, hi - raw).clip(0)
        if direct:
            if lo.min() <= 0:
                continue
            dl, du = lo, hi
        else:
            dl, du = _expectation_range(raw, radius)
        spread = ((du - dl) / np.tile(width, (1, 2))).max()
        if spread > 0.0015:
            continue
        error = center / width
        return np.stack([raw, radius], axis=1), dict(
            meta,
            status="ok" if len(refs) == total else "incomplete_reference",
            hits=len(refs),
            minimum_probability=float(floor.min()),
            feature_radius=r,
            max_relative_edge_spread=float(spread),
            minimum_margin=float((floor - targets).min()),
            center_range=np.column_stack([error.min(0), error.max(0)]).tolist(),
            hidden_sha256=hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest(),
        )
    return None, dict(meta, status="interval_too_wide")


def _dfl_interval(r, axis, step):
    raw, rad = r[:, 0, :], r[:, 1, :]
    row = np.zeros(5)
    row[axis] = step
    m, b = project._dfl_transform(row)
    old_lo, old_hi = _expectation_range(raw, rad)
    new_lo, new_hi = _expectation_range(raw @ m.T + b, rad @ np.abs(m).T)

    def box(lo, hi):
        i, j = axis, axis + 2
        return (
            0.5 * (lo[:, j] - hi[:, i]),
            0.5 * (hi[:, j] - lo[:, i]),
            lo[:, i] + lo[:, j],
            hi[:, i] + hi[:, j],
        )

    cl, ch, wl, wh = box(old_lo, old_hi)
    dl, dh, sl, sh = box(new_lo, new_hi)
    if min(wl.min(), sl.min()) <= 1.0e-6:
        raise ValueError("Invalid box interval")

    def ratio(lo, hi, tol):
        vals = np.r_[lo / wl, lo / wh, hi / wl, hi / wh]
        return [float(vals.min() - tol), float(vals.max() + tol)]

    return [
        ratio(cl, ch, ORIGIN_TOL),
        ratio(dl - ch, dh - cl, 3.0e-6),
        [
            0.5 * float((sl / wh).min() - 1.0) - 3.0e-6,
            0.5 * float((sh / wl).max() - 1.0) + 3.0e-6,
        ],
    ]


def _dfl_profiles(g, params, i, legacy=False, direct=False):
    # Trace across two distinct readouts until their true shared tensor is found.
    producer = {name: n for n in g.node for name in n.output}
    by_weight = {n.input[1]: n for n in g.node if n.op_type == "Conv"}
    if direct:
        names = {2: f"detect.reg_preds.{i}.weight", 3: f"detect.cls_preds.{i}.weight"}
    else:
        tail = f".cv2.{i}.2.weight"
        (prefix,) = [
            n.removesuffix(tail)
            for n in params
            if n.endswith(tail) and n.removesuffix(tail) + ".dfl.conv.weight" in params
        ]
        names = {b: f"{prefix}.cv{b}.{i}.2.weight" for b in (2, 3)}

    def path(branch):
        chain = []
        cur = by_weight[names[branch]]
        while cur.op_type == "Conv":
            chain.append(cur)
            act = producer[cur.input[0]]
            if act.op_type != "Mul":
                break
            a, b = (producer[n] for n in act.input)
            if a.op_type == "Sigmoid":
                a, b = b, a
            if b.op_type != "Sigmoid" or b.input[0] != a.output[0]:
                break
            cur = a
        return chain

    reg, cls = path(2), path(3)
    join = {n.input[0] for n in cls}
    cut = next((n.input[0] for n in reg if n.input[0] in join), None)
    if cut is None:
        return None, {"status": "no_common_feature"}

    # Stop before crossing the first truly common input tensor.
    def exact(nodes):
        n = next(j + 1 for j, x in enumerate(nodes) if x.input[0] == cut)
        return _chain(nodes[0], producer, params, n)

    geom, score = exact(reg), exact(cls)
    if direct:
        mat, bias, scale = geom[-1]
        if len(mat) != 14:
            raise ValueError("Unexpected distance/landmark width")
        geom = geom[:-1] + [(mat[:4], bias[:4], scale)]
    if not legacy:
        return _controlled_dfl(cut, geom, score, direct)
    norm = np.sqrt(score[0][2] + geom[0][2])
    slope = _dc(np.zeros((1, len(norm))), score, True)
    d = np.divide(slope, norm, out=np.zeros_like(norm), where=norm > 0).clip(0)
    rays = []
    for p in POWERS:
        h = np.divide(d**p, norm, out=np.zeros_like(d), where=norm > 0)
        u = slope @ h
        if u <= 1.0e-12:
            return None, {"status": "no_positive_ray"}
        rays.append(h / u)

    def features(a):
        return np.repeat(rays, len(a) // len(rays), axis=0) * a[:, None]

    def fn(a):
        return _dc(features(a), score)

    alpha, ok, achieved = _boundary("dfl", fn, rays)
    boxes = _dc(features(alpha.ravel()), geom)
    return _profile(boxes, ok, achieved, "distance" if direct else "dfl", None)


def _profile(rows, ok, achieved, kind, unit):
    valid = ok.ravel()
    if not valid.any():
        return None, {
            "status": "no_verified_crossing",
            "hits": int(valid.sum()),
            "total": int(valid.size),
        }
    chosen = rows[valid]
    center, size = _coords(kind, chosen, unit)
    keep = (
        (size > 1.0e-6).all(1) & np.isfinite(center).all(1) & np.isfinite(size).all(1)
    )
    keep &= (np.abs(center) <= 0.5 * size).all(1)
    if not keep.any():
        return None, {"status": "invalid_reference_geometry"}
    chosen = chosen[keep]
    error = center[keep] / size[keep]
    return chosen, {
        "status": "ok" if len(chosen) == len(valid) else "incomplete_reference",
        "hits": len(chosen),
        "total": len(valid),
        "minimum_probability": float(achieved.ravel()[valid][keep].min()),
        "center_range": np.column_stack((error.min(0), error.max(0))).tolist(),
    }


def _levels(key, m, legacy=False):
    g = m.graph
    params = {p.name: p for p in g.initializer}
    read, conv, named = prior._linear(params)
    for i in range(3):
        if key.startswith(("m6", "yolo8", "yolo11", "yolo12")):
            direct = key.startswith("m6")
            r, meta = _dfl_profiles(g, params, i, legacy, direct)
            yield "distance" if direct else "dfl", [(0, None, r, meta)]
        else:
            group = []
            for j, (kind, b, w, z, s, unit, pos) in enumerate(
                _affines(key, g, i, params, read, conv, named)
            ):
                r, meta = _affine_profiles(kind, b, w, z, s, unit, pos)
                group.append((j, unit, r, meta))
            yield kind, group


def _ties(m, key):
    if not key.startswith("scrfd"):
        return [[j] for j in range(3)]
    g = m.graph
    by_out = {n.output[0]: n for n in g.node}
    slots = {}
    for i in range(3):
        n = by_out[g.output[i + 3].name]
        while n.op_type in ("Transpose", "Reshape", "Mul"):
            n = by_out[n.input[0]]
        if n.op_type != "Conv":
            raise ValueError("Expected a linear box readout")
        slots.setdefault(tuple(n.input[1:]), []).append(i)
    return list(slots.values())


def _after(key, kind, i, j, r, step):
    """Evaluate the real deployable parameterization, before fp32 rounding."""
    t = np.zeros((3, 5), "d")
    t[i, :2] = step
    if kind == "anchor":
        gain, bias, cross = project._anchor_map(key, t.tobytes())
        result = r * gain[i, j, :4] + bias[i, j, :4]
        result[:, :2] += r[:, 2:4] * cross[i, j]
        return result
    if kind == "dfl":
        mat, offset = project._dfl_transform(t[i])
        return r @ mat.T + offset
    if kind == "distance":
        shift = (r[:, :2] + r[:, 2:]) * step
        return r + np.column_stack([-shift, shift])
    coef, slope = project._exp_projection(key)
    u = r.copy()
    scale, unit = (0.2, 0.1) if kind == "ssd" else (1.0, 1.0)
    u[:, :2] += step * (coef + slope * scale * r[:, 2:]) / unit
    return u


def _interval(key, kind, i, j, r, unit, axis, step):
    """Hull of normalized center residual, center motion and half-size residual."""
    if kind == "dfl" and r.ndim == 3:
        return _dfl_interval(r, axis, step)
    if kind == "distance" and r.ndim == 3:
        lo, hi = r[:, 0] - r[:, 1], r[:, 0] + r[:, 1]
        a, b = axis, axis + 2
        if lo.min() <= 0:
            raise ValueError("Infeasible interval of edge lengths")
        low = 0.5 * (lo[:, b] - hi[:, a]) / (lo[:, b] + hi[:, a])
        high = 0.5 * (hi[:, b] - lo[:, a]) / (hi[:, b] + lo[:, a])
        return [
            [float(low.min() - ORIGIN_TOL), float(high.max() + ORIGIN_TOL)],
            [step - 3.0e-6, step + 3.0e-6],
            [-3.0e-6, 3.0e-6],
        ]
    delta = np.zeros(2)
    delta[axis] = step
    c, w = _coords(kind, r, unit)
    d, q = _coords(kind, _after(key, kind, i, j, r, delta), unit)
    if not np.isfinite(d).all() or not np.isfinite(q).all() or q.min() <= 1.0e-6:
        raise ValueError("Invalid projected box")
    residual = c[:, axis] / w[:, axis]
    motion = (d[:, axis] - c[:, axis]) / w[:, axis]
    size = 0.5 * (q[:, axis] / w[:, axis] - 1.0)
    # Tolerances are part of the stated uncertainty set, not an assertion
    # about the real distribution of faces or hardware rounding.
    return [
        [float(residual.min() - ORIGIN_TOL), float(residual.max() + ORIGIN_TOL)],
        [float(motion.min() - 3.0e-6), float(motion.max() + 3.0e-6)],
        [float(size.min() - 3.0e-6), float(size.max() + 3.0e-6)],
    ]


def _gain(interval):
    e, d, s = interval
    # min over center x residual and width perturbations. Dependence on d and s
    # is concave; for fixed d,s the unknown target enters linearly.
    return min(-2 * x * u - u * u for x, u in product(e, d)) - max(
        v * v + 2 * HALF_SIZE_TOL * abs(v) for v in s
    )


def _bound(gains):
    weights = np.asarray(list(product(WEIGHT_BAND, repeat=len(gains))))
    ratios = (weights @ np.asarray(gains, "d")) / weights.sum(1)
    index = int(np.argmin(ratios))
    return float(ratios[index]), weights[index].tolist()


def _trial(key, levels, group, axis, step):
    records = []
    for i in group:
        kind, anchors = levels[i]
        intervals = [
            _interval(key, kind, i, j, r, unit, axis, step)
            for j, unit, r, _ in anchors
            if r is not None
        ]
        gains = [_gain(a) for a in intervals]
        value, witness = _bound(gains)
        records.append(
            {
                "stride": 8 << i,
                "intervals": intervals,
                "minima": gains,
                "worst_weights": witness,
                "bound": value,
            }
        )
    return {
        "step": step,
        "levels": records,
        "bound": min(row["bound"] for row in records),
    }


def _select(key, levels, group, axis):
    errors = []
    complete = True
    for i in group:
        kind, anchors = levels[i]
        slot = []
        for _, unit, r, meta in anchors:
            if meta["status"] == "excluded_by_score_bound":
                continue
            complete &= meta["status"] == "ok"
            if r is not None:
                c, wh = _coords(kind, r, unit)
                slot.append(np.mean(c[:, axis] / wh[:, axis]))
        if slot:
            errors.append(float(np.mean(slot)))
    raw = float(np.clip(-0.5 * np.mean(errors), -CAP, CAP)) if errors else 0.0
    out = {"axis": "xy"[axis], "raw": raw, "step": 0.0, "accepted": False, "trials": []}
    if not errors:
        out["reason"] = "no_defined_geometry"
    elif not complete or len(errors) != len(group):
        out["reason"] = "reference_not_covered"
    elif abs(raw) < 1.0e-12:
        out["reason"] = "zero_center_proposal"
    else:
        trials = [_trial(key, levels, group, axis, raw * f) for f in FRACTIONS]
        out["trials"] = trials
        best = max(trials, key=lambda t: t["bound"])
        if best["bound"] > EPS:
            out.update(
                reason="positive_worst_case_decrease", accepted=True, step=best["step"]
            )
        else:
            out["reason"] = "insufficient_worst_case_decrease"
    return out


def _model_id(m):
    # Merely binds a receipt to a model; never used in the decision.
    return hashlib.sha256(m.SerializeToString(deterministic=True)).hexdigest()


def _propose(key, m, legacy=False):
    """Return (3x5 float64 rule, JSON certificate), both deterministic and image-free."""
    theta = np.zeros((3, 5), "d")
    raw = np.zeros_like(theta)
    levels = list(_levels(key, m, legacy))
    result = {
        "version": VERSION if not legacy else "response-envelope-1",
        "model_sha256": _model_id(m),
        "key": key,
        "scope": "Normalized edge error on synthetic response envelopes only; no AP guarantee.",
        "levels": [
            {"stride": 8 << i, "decoder": kind, "anchors": [a[-1] for a in anchors]}
            for i, (kind, anchors) in enumerate(levels)
        ],
        "groups": [],
    }
    for group in _ties(m, key):
        axes = [_select(key, levels, group, axis) for axis in (0, 1)]
        for axis, a in enumerate(axes):
            theta[group, axis] = a["step"]
            raw[group, axis] = a["raw"]
        result["groups"].append({"indices": group, "axes": axes})
    result["raw"] = raw.tolist()
    result["theta"] = theta.tolist()
    result["abstain"] = not bool(theta.any())
    _finite(theta)
    json.dumps(result, allow_nan=False)
    return theta, result


def propose(key, m):
    """Return the robust rule and its JSON certificate."""
    return _propose(key, m)


def unfiltered(key, m):
    """The pre-rejection proposal. Unidentifiable reference components can be zero."""
    return np.asarray(propose(key, m)[1]["raw"], "d")


def _corner_minimum(intervals):
    """Independent enumeration of residual, movement, size and anchor corners."""
    gains = []
    for e, d, s in intervals:
        gains.append(
            min(
                (a * a + r * r) - ((a + b) ** 2 + (r + c) ** 2)
                for a, b, c, r in product(e, d, s, (-HALF_SIZE_TOL, HALF_SIZE_TOL))
            )
        )
    return min(
        sum(w * x for w, x in zip(weights, gains, strict=True)) / sum(weights)
        for weights in product(WEIGHT_BAND, repeat=len(gains))
    )


def verify(key, m, theta, certificate):
    """Check syntax, model/input binding, reference construction, bounds and choices."""
    try:
        t = np.asarray(theta)
        if (
            t.shape != (3, 5)
            or t.dtype.kind not in "fi"
            or not np.isfinite(t).all()
            or np.any(t[:, 2:] != 0)
            or np.any(abs(t) > CAP)
        ):
            return False
        if not isinstance(certificate, dict) or certificate[
            "model_sha256"
        ] != _model_id(m):
            return False
        computed, authoritative = propose(key, m)
        if not np.array_equal(t, computed):
            return False

        def encode(v):
            return json.dumps(v, sort_keys=True, allow_nan=False, separators=(",", ":"))

        if encode(authoritative) != encode(certificate):
            return False
        seen = []
        for group in certificate["groups"]:
            indices = group["indices"]
            seen.extend(indices)
            for j, a in enumerate(group["axes"]):
                if not np.all(t[indices, j] == a["step"]):
                    return False
                bounds = []
                for trial in a["trials"]:
                    exact = min(
                        _corner_minimum(v["intervals"]) for v in trial["levels"]
                    )
                    if abs(exact - trial["bound"]) > 1.0e-13:
                        return False
                    bounds.append(exact)
                if a["accepted"]:
                    if (
                        not bounds
                        or max(bounds) <= EPS
                        or not a["step"]
                        or a["step"] != a["trials"][int(np.argmax(bounds))]["step"]
                    ):
                        return False
                elif a["step"] != 0 or (bounds and max(bounds) > EPS):
                    return False
        return sorted(seen) == [0, 1, 2]
    except (
        TypeError,
        ValueError,
        KeyError,
        IndexError,
        AttributeError,
        FloatingPointError,
        OverflowError,
    ):
        return False
