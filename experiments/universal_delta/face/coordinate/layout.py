"""Compile a 640-grid translation and center-preserving size correction.

No proposal-specific learned parameters are added. DFL decoders use an
expanded static multiplier for independent width and height scales. The
raw anchor releases use fixed decoder priors. Other detectors use frozen
output biases/row combinations plus an offset in their existing decoder.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import onnx
from onnx import numpy_helper as nh


def lattice():
    grids, steps = [], []
    for stride in (8, 16, 32):
        n = 640 // stride
        y, x = np.indices((n, n))
        grids.append(np.column_stack((x.ravel(), y.ravel())) + 0.5)
        steps.append(np.full((n * n, 1), stride, dtype="d"))
    return np.vstack(grids), np.vstack(steps)


def geometry(scale, meta):
    dx, dy = meta["offset"]
    a, b, c, *tail = scale
    return (a, b - dx, c - dy, *tail)


def decoder(entry, meta):
    if entry["decoder"] != "anchors":
        return entry
    return {**entry, "anchors": meta["anchors"]}


def shift(q, r, move):
    out = q.copy()
    wh = out[:, 2:4].astype("d")
    size = wh * np.exp(np.asarray(move[2:], "d"))
    out[:, :2] = (
        out[:, :2].astype("d") + np.asarray(move[:2], "d") / r + 0.5 * (wh - size)
    )
    out[:, 2:4] = size
    return out


def configure(m, role, theta):
    """Change only the two box origins and the multiplier in the final readout."""
    if role not in ("dfl", "meituan"):
        raise ValueError(role)
    grid, stride = lattice()
    new_grid = (grid + theta[None, :2] / stride).astype("f")
    scales = (stride * np.r_[np.ones(2), np.exp(theta[2:])][None]).astype("f")
    g = m.graph
    nodes = {name: x for x in g.node for name in x.output}
    init = {a.name: a for a in g.initializer}
    output = nodes[g.output[0].name]
    if output.op_type == "Slice" and role == "dfl":
        output = nodes[output.input[0]]
    multiplication = nodes[output.input[0]]
    if output.op_type != "Concat" or multiplication.op_type != "Mul":
        raise ValueError("Missing scale multiplication")
    concat = nodes[multiplication.input[0]]
    if concat.op_type != "Concat":
        raise ValueError("Missing center and size concat")
    size = nodes[concat.input[1]]
    right, left = (nodes[t] for t in size.input)
    if size.op_type != "Sub" or right.op_type != "Add" or left.op_type != "Sub":
        raise ValueError("Expected unmodified edge order")
    assert right.input[1] != left.input[1]

    def constant(name, data):
        a = nh.from_array(np.ascontiguousarray(data), name)
        if name in nodes or name in init:
            raise ValueError("Existing initializer")
        g.initializer.append(a)
        return name

    n = len(g.node)
    if role == "meituan":
        if not right.input[0] == left.input[0] == "anchor_points":
            raise ValueError("Unexpected shared points")
        np.testing.assert_array_equal(nh.to_array(init["anchor_points"]), grid)
        # Never shift landmarks. Give the two box consumers a dedicated table.
        name = constant("delta.box_grid640", new_grid)
        left.input[0] = right.input[0] = name
        table = init[multiplication.input[1]]
        if sum(table.name in q.input for q in g.node) != 1:
            raise ValueError("Shared stride")
        np.testing.assert_array_equal(nh.to_array(table), stride)
        table.CopyFrom(nh.from_array(scales, table.name))
        mark = "split_points"
    elif nodes[left.input[0]].op_type == "Constant":
        for name, ref, change in (
            (left.input[0], grid.T[None], new_grid.T[None]),
            (right.input[0], grid.T[None], new_grid.T[None]),
            (multiplication.input[1], stride.T, scales.T),
        ):
            if (
                sum(name in t.input for t in g.node) != 1
                or nodes[name].op_type != "Constant"
            ):
                raise ValueError("Would change outputs outside boxes")
            tensor = next(b.t for b in nodes[name].attribute if b.name == "value")
            np.testing.assert_array_equal(nh.to_array(tensor), ref)
            tensor.CopyFrom(nh.from_array(np.ascontiguousarray(change), tensor.name))
        mark = "static"
    else:
        if (
            left.input[0] != right.input[0]
            or nodes[left.input[0]].op_type != "Unsqueeze"
        ):
            raise ValueError("Unrecognized dynamic grid")
        left.input[0] = right.input[0] = constant("delta.box_grid640", new_grid.T[None])
        multiplication.input[1] = constant("delta.stride640", scales.T)
        shape = g.input[0].type.tensor_type.shape.dim
        if len(shape) != 4:
            raise ValueError("Expected NCHW")
        # Keep input metadata intact; changing it can enable additional
        # provider fusions that subtly alter scores. Callers enforce 640.
        mark = "specialized"
    if n != len(g.node):
        raise ArithmeticError("New operation")
    return mark


def build(blob, rule):
    if rule["strategy"] == "anchor_priors":
        return blob
    m = onnx.load_model_from_string(blob)
    if rule["strategy"] == "lattice":
        strategy = configure(m, rule["role"], np.asarray(rule["move"], "d"))
        if strategy != rule["variant"]:
            raise ValueError("Wrong static path")
    elif rule["strategy"] == "linear":
        params = {q.name: q for q in m.graph.initializer}
        for key, item in rule["ops"].items():
            q = params[key]
            x = nh.to_array(q)
            updated = x.astype("d")
            for desc in item:
                offset = np.asarray(desc["add"], "d")
                a = np.asarray(desc["matrix"], "d")
                i = desc["start"]
                y = updated[i : i + len(offset)].reshape(len(offset), -1)
                if a.size:
                    y[:] = a @ y
                y += offset[:, None]
            if not np.isfinite(updated).all():
                raise ValueError("Invalid change")
            v = updated.astype("f")
            if not np.array_equal(x, v):
                q.CopyFrom(nh.from_array(v, key))
    else:
        raise ValueError(rule["strategy"])
    onnx.checker.check_model(m)
    return m.SerializeToString()


@dataclass
class Proxy:
    parent: object
    recipe: dict

    def __post_init__(self):
        self.scales = [geometry(t, self.recipe) for t in self.parent.scales]

    def __getattr__(self, name):
        return getattr(self.parent, name)
