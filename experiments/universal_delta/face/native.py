"""Small Jacobians in actual decoder coordinates, plus exact projection replay.

Each fitted block changes a subset of existing readout weight and bias rows.
A projection check below measures the deployed nonlinearity itself. Scores,
NMS parameters and all feature extraction tensors remain unchanged.
"""

from __future__ import annotations

import numpy as np
import onnx
from scipy.special import expit, softmax

from experiments.adapt.core import layout
from experiments.l4 import anchors, distance, distribution
from experiments.l4.common import finish
from experiments.l4.convert import transform
from experiments.selective import models, responses
from experiments.selective.frontier import six, yakhyo
from experiments.selective.transport import law, shift

from .. import solver
from .calibrate import ratios

STEPS = (1.0, 0.5, 0.25, 0.125)
K = np.arange(16, dtype=float)
TILT = K - 7.5


def calibration(k):
    rows = []
    raw = responses.load(k, "real")
    for i, (name, r) in enumerate(ratios().items()):
        z = raw[name]
        p, ids = shift.admitted(k, z)
        tagged = p.copy()
        tagged[:, 5] = np.arange(len(p))
        after = finish(tagged)
        selected = after[
            (after[:, 4] >= 0.12) & (after[:, 2:4] >= 1.0).all(1), 5
        ].astype(int)
        if len(selected):
            boxes = p[selected].astype("d")
            boxes[:, :4] *= r
            rows.append(
                (
                    boxes,
                    z[ids[selected]],
                    np.full(len(boxes), i),
                    np.full(len(boxes), r),
                )
            )
    return dict(
        zip(
            ("p", "z", "id", "r"),
            [np.concatenate(t) for t in zip(*rows, strict=True)],
            strict=True,
        )
    )


def dfl_basis(axis):
    # Logits on both sides can be mixed in the single existing 1x1 projection.
    return np.kron(np.eye(4), law.kernel())[
        [2 * axis, 2 * axis + 1, 2 * (axis + 2), 2 * (axis + 2) + 1]
    ]


def basis(k, s, j):
    kind = law.kind(k)
    p, z = s["p"], s["z"].astype("d")
    level = p[:, 5].astype(int)
    stride = (8 << level).astype("d")
    length = p[:, 2 + j]
    if (length <= 0).any():
        raise ArithmeticError("Invalid dimension")
    if kind == "dfl":
        q = z[:, 7:]
        v = softmax(q.reshape(-1, 4, 16), axis=2)
        var = (v @ (K * K)) - (v @ K) ** 2
        f = np.column_stack((q @ dfl_basis(j).T, np.ones(len(q))))
        left = f * (var[:, j] * 0.5 * stride / length)[:, None]
        right = f * (var[:, 2 + j] * 0.5 * stride / length)[:, None]
        return np.stack(
            [np.column_stack((-left, right)), np.column_stack((left, right))], axis=1
        )
    width = 4 if kind == "anch" else 2
    a = np.zeros((len(z), 2, width))
    if kind == "anch":
        cx, sz = z[:, 7 + j], z[:, 9 + j]
        u = expit(cx)
        a[:, 0, 0] = 2 * u * (1 - u) * stride / length
        a[:, 0, 1] = a[:, 0, 0] * cx
        a[:, 1, 2] = 1 - expit(sz)
        a[:, 1, 3] = a[:, 1, 2] * sz
    elif kind == "dist":
        a[:, 0, 0] = stride * law.structure(k)[1][level] / length
        a[:, 1, 1] = 1.0
    elif kind == "retina50":
        a[:, 0, 0] = 0.1 * z[:, 3 + j] * s["r"] / length
        a[:, 1, 1] = 0.1
    elif kind == "yunet":
        a[:, 0, 0] = stride / length
        a[:, 1, 1] = 0.5
    else:
        raise ValueError(k)
    return a


def realized(k, s, j, d):
    kind = law.kind(k)
    p, z = s["p"], s["z"].astype("d")
    stride = (8 << p[:, 5].astype(int)).astype("d")
    length = p[:, 2 + j]
    if kind == "dfl":
        q = z[:, 7:].reshape(-1, 4, 16)
        f = np.column_stack((z[:, 7:] @ dfl_basis(j).T, np.ones(len(z))))
        l, r = (f @ d.reshape(2, -1).T).T

        def shift_one(t, u):
            return (softmax(t + u[:, None] * TILT, axis=1) - softmax(t, axis=1)) @ K

        lo = shift_one(q[:, j], l)
        hi = shift_one(q[:, 2 + j], r)
        return (
            0.5
            * stride[:, None]
            * np.column_stack([hi - lo, hi + lo])
            / length[:, None]
        )
    if kind == "anch":
        x, y = z[:, 7 + j], z[:, 9 + j]
        dx = 2 * stride / length * (expit(x + d[0] + d[1] * x) - expit(x))
        ds = 0.5 * ((expit(y + d[2] + d[3] * y) / expit(y)) ** 2 - 1)
        return np.column_stack([dx, ds])
    a = basis(k, s, j) @ d
    if kind in ("retina50", "yunet"):
        a[:, 1] = 0.5 * np.expm1(2 * a[:, 1])
    return a


def target(box, j, scenarios):
    # Squared centre plus squared half-extent equals half the summed edge errors.
    b = scenarios[:, j, None] / box[:, 2 + j]
    w = 0.5 * np.expm1(scenarios[:, 2 + j, None])
    return np.stack([b, np.broadcast_to(w, b.shape)], axis=2)


def subset(s, mask):
    return {k: x[mask] for k, x in s.items()}


def design(k, group, axis, source, scenarios):
    active = np.isin(source["p"][:, 5], group)
    a, b = (subset(source, active & (source["id"] % 2 == i)) for i in (0, 1))
    counts = [len(a["z"]), len(b["z"])]
    frames = [len(np.unique(a["id"])), len(np.unique(b["id"]))]
    row = {
        "levels": group,
        "axis": axis,
        "rows": counts,
        "frames": frames,
        "accepted": False,
    }
    if min(counts) < 16 or min(frames) < 5:
        return {**row, "reason": "support"}
    j = basis(k, a, axis)
    t = target(a["p"], axis, scenarios)
    n = len(j)
    # Diagonal rescaling improves conditioning and limits weak feature directions.
    normal = np.sqrt(np.mean(j * j, axis=(0, 1))).clip(0.005)
    x = (j / normal).reshape(2 * n, -1)
    h = x.T @ x / n + 0.002 * np.eye(x.shape[1])
    g = t.reshape(len(t), -1) @ x / n
    solution = solver.solve(h, g)
    d = solution.delta / normal
    y = target(b["p"], axis, scenarios)
    trials = []
    for scale in STEPS:
        observed = realized(k, b, axis, scale * d)
        improvement = (2 * y * observed - observed**2).sum(2).mean(1)
        maximum = float(abs(observed).max())
        ok = maximum <= 0.2 and improvement.min() > 1.0e-9
        trials.append(
            {
                "scale": scale,
                "per_scenario": improvement.tolist(),
                "worst": float(improvement.min()),
                "maximum": maximum,
                "pass": bool(ok),
            }
        )
    best = max(trials, key=lambda a: a["worst"] if a["pass"] else -np.inf)
    passed = best["pass"] and solution.status == "accepted"
    row.update(
        accepted=passed,
        proposal=d.tolist(),
        step=(best["scale"] * d if passed else 0 * d).tolist(),
        solve=solution.audit(),
        trials=trials,
        reason="verified" if passed else "projection_or_solver",
    )
    return row


def fit(k, scenarios):
    data = calibration(k)
    return [
        design(k, group, j, data, np.asarray(scenarios, "d"))
        for group in law.structure(k)[0]
        for j in (0, 1)
    ]


def recipe(k, m, record):
    params = {p.name: p for p in m.graph.initializer}
    ops = {}

    def add(names, A, b, start=0):
        for t, name in enumerate(names):
            row = {
                "start": int(start),
                "matrix": A.tolist(),
                "add": (b if t else np.zeros_like(b)).tolist(),
            }
            if row not in ops.setdefault(name, []):
                ops[name].append(row)

    kind = law.kind(k)
    groups = law.structure(k)[0]
    if len(record) != 2 * len(groups):
        raise ValueError("Incomplete head")
    for i, group in enumerate(groups):
        items = record[2 * i : 2 * i + 2]
        if not any(a["accepted"] for a in items):
            continue
        width = {"anch": 4, "dist": 2, "dfl": 10, "yunet": 2, "retina50": 2}[kind]
        rows = np.zeros((2, width))
        for j, a in enumerate(items):
            if a["axis"] != j or a["levels"] != group:
                raise ValueError("Wrong group")
            if a["accepted"]:
                rows[j] = a["step"]
        for level in group:
            if kind == "anch":
                for prefix, start, _, scale in anchors._branches(
                    k, params, "model." + str(anchors.HEAD[k]), level
                ):
                    A = np.diag(1 + np.r_[rows[:, 1], rows[:, 3]])
                    b = np.r_[rows[:, 0], rows[:, 2]] / scale[:4]
                    add([prefix + ".weight", prefix + ".bias"], A, b, start)
            elif kind == "dist":
                if k in six.KEYS:
                    prefix = f"detect.reg_preds.{level}"
                    pair = [prefix + ".weight", prefix + ".bias"]
                    copies = 1
                elif k in yakhyo.KEYS:
                    prefix = f"bbox_head.bbox_head.{level}"
                    pair = [prefix + ".weight", prefix + ".bias"]
                    copies = 2
                else:
                    pair = distance._heads(m, params, k)[level][1]
                    copies = 2
                A = np.eye(4)
                for j in range(2):
                    A[j, [j, j + 2]] += rows[j, 1]
                    A[j + 2, [j, j + 2]] += rows[j, 1]
                b = np.r_[-rows[:, 0], rows[:, 0]]
                for offset in range(copies):
                    add(pair, A, b, offset * 4)
            elif kind == "dfl":
                cv = distribution.ASSETS[layout(k)][2] + f".cv2.{level}.2"
                A, b = np.eye(64), np.zeros(64)
                for j in range(2):
                    for side, coeff in zip(
                        (j, j + 2), rows[j].reshape(2, 5), strict=True
                    ):
                        sl = slice(side * 16, (side + 1) * 16)
                        A[sl] += np.outer(TILT, coeff[:4] @ dfl_basis(j))
                        b[sl] = coeff[4] * TILT
                add([cv + ".weight", cv + ".bias"], A, b)
            elif kind == "retina50":
                names = m.graph.node[196 + 10 * level].input[1:]
                for anchor in (0, 1):
                    add(names, np.eye(4), np.r_[rows[:, 0], rows[:, 1]], 4 * anchor)
            elif kind == "yunet":
                name = m.graph.node[59 + 2 * level].input[2]
                ops[name] = [
                    {
                        "start": 0,
                        "matrix": [],
                        "add": np.r_[rows[:, 0], rows[:, 1]].tolist(),
                    }
                ]
    return ops


def compile_model(k, record, dest):
    src = models.FILES[k]
    if not any(a["accepted"] for a in record):
        return src
    if dest.resolve() in {p.resolve() for p in models.FILES.values()}:
        raise ValueError("Original protected")
    m = onnx.load(src)
    if not transform(m, recipe(k, m, record)):
        raise ValueError("No weight change")
    onnx.checker.check_model(m)
    dest.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, dest)
    return dest


def replay(k, x, ratio, record):
    p, ids = shift.admitted(k, x)
    if not len(p):
        return p
    q = p.copy()
    a = p.astype("d")
    a[:, :4] *= ratio
    for row in record:
        if not row["accepted"]:
            continue
        use = np.flatnonzero(np.isin(a[:, 5], row["levels"]) & (a[:, 2:4] > 0).all(1))
        if not len(use):
            continue
        dim = row["axis"]
        s = {"z": x[ids[use]], "p": a[use], "r": np.full(len(use), ratio)}
        d = realized(k, s, dim, np.asarray(row["step"])) * p[use, dim + 2, None]
        q[use, dim] += d[:, 0] - d[:, 1]
        q[use, dim + 2] += 2 * d[:, 1]
    return q
