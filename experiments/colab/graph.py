"""Differentiable training view of the pinned SCRFD graph, with fixed batch-one ONNX export."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper
from torch import nn
from torch.nn import functional as F

SCORE = "bbox_head.stride_cls.0.weight"
BOX = "bbox_head.stride_reg.0.weight"
HIDDEN = "bbox_head.cls_stride_convs.0.1.conv.weight"
SIZES = (80, 40, 20)


def dilations(spec):
    if len(spec) != 3 or any(x not in (1, 2) for x in spec):
        raise ValueError("Expected one dilation of 1 or 2 per feature level")
    return tuple(spec)


def attrs(n):
    return {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}


def validate_graph(m):
    nodes = m.graph.node
    if len(nodes) != 398 or len(m.graph.input) != 1 or len(m.graph.output) != 6:
        raise ValueError("Expected a 398-node, six-output no-landmark SCRFD graph")
    if sum(n.op_type == "Conv" for n in nodes) != 158:
        raise ValueError("Unexpected convolution count")
    for k in (SCORE, BOX, HIDDEN):
        if sum(n.op_type == "Conv" and n.input[1] == k for n in nodes) != 3:
            raise ValueError("Head sharing changed")
    if any(
        n.op_type
        not in {
            "Conv",
            "Relu",
            "Add",
            "Mul",
            "Reshape",
            "Transpose",
            "MaxPool",
            "AveragePool",
            "Resize",
            "InstanceNormalization",
            "Sigmoid",
        }
        for n in nodes
    ):
        raise ValueError("Operator not supported")


class DetectorGraph(nn.Module):
    """Retain all training gradients and share every initializer by its ONNX identity."""

    def __init__(self, source, *, dilation=(1, 1, 1), branches=False):
        super().__init__()
        self.source = str(source)
        m = onnx.load(self.source)
        validate_graph(m)
        self.dilation = dilations(dilation)
        self.input = m.graph.input[0].name
        self.outputs = [n.name for n in m.graph.output]
        self.weights = nn.ParameterDict()
        self.alias = {}
        self.shapes = {}
        trainable = {v for n in m.graph.node if n.op_type == "Conv" for v in n.input[1:]}
        trainable.update(v for n in m.graph.node if n.op_type in ("Mul", "Add") for v in n.input[1:])
        for i, t in enumerate(m.graph.initializer):
            k = "p" + str(i)
            v = numpy_helper.to_array(t).copy()
            if v.dtype.kind == "f" and v.size:
                self.alias[t.name] = k
                self.weights[k] = nn.Parameter(torch.from_numpy(v), requires_grad=t.name in trainable)
            else:
                self.shapes[t.name] = tuple(map(int, v.ravel()))
        self.steps = []
        self.users = Counter()
        level = 0
        for n in m.graph.node:
            a = attrs(n)
            if n.op_type in ("Conv", "AveragePool", "MaxPool"):
                pads = a.get("pads", (0, 0, 0, 0))
                if list(pads[:2]) != list(pads[2:]):
                    raise ValueError("Asymmetric padding")
                a["padding"] = tuple(pads[:2])
            if n.op_type == "Conv" and n.input[1] == HIDDEN:
                a["slot"] = level
                level += 1
            if n.op_type == "Resize" and (
                a["mode"] != b"nearest"
                or a["coordinate_transformation_mode"] != b"asymmetric"
                or a["nearest_mode"] != b"floor"
            ):
                raise ValueError("Unsupported resize")
            inputs = list(n.input)
            self.steps.append((n.op_type, inputs, n.output[0], a))
            self.users.update(k for k in inputs if k not in self.alias and k not in self.shapes)
        # Independent 1x1 and average-neighbor paths exist only for training.
        # Each path is linear before the existing GroupNorm / ReLU.
        self.branches = branches
        if branches:
            for tag in ("direct", "near"):
                self.register_parameter(tag, nn.Parameter(torch.zeros(256, 256, 1, 1)))

    def weight(self, name):
        return self.weights[self.alias[name]]

    def combined(self):
        kernel = self.weight(HIDDEN)
        if not self.branches:
            return kernel
        cross = kernel.new_tensor([[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]])
        return kernel + F.pad(self.direct, (1, 1, 1, 1)) + self.near * cross

    def forward(self, x, *, taps=False, explicit_branches=False):
        if x.ndim != 4 or tuple(x.shape[1:]) != (3, 640, 640):
            raise ValueError("Expected NCHW 640x640")
        batch = x.shape[0]
        graph = {self.input: x}
        graph.update((name, self.weights[key]) for name, key in self.alias.items())
        users = self.users.copy()
        scores = []
        hidden = []
        fused = self.combined()
        for op, inputs, out, a in self.steps:
            v = graph[inputs[0]]
            if op == "Conv":
                w = graph[inputs[1]]
                bias = graph[inputs[2]] if len(inputs) > 2 else None
                pad = a["padding"]
                dil = tuple(a["dilations"])
                if "slot" in a:
                    d = self.dilation[a["slot"]]
                    dil = pad = (d, d)
                    if not explicit_branches:
                        w = fused
                if inputs[1] == SCORE and taps:
                    hidden.append(v)
                y = F.conv2d(v, w, bias, tuple(a["strides"]), pad, dil, a["group"])
                if self.branches and "slot" in a and explicit_branches:
                    h = v.shape[-2]
                    l = v.shape[-1]
                    u = F.pad(v, (d, d, d, d))
                    near = (
                        u[:, :, :h, d : d + l]
                        + u[:, :, 2 * d :, d : d + l]
                        + u[:, :, d : d + h, :l]
                        + u[:, :, d : d + h, 2 * d :]
                    ) * 0.25
                    y = y + F.conv2d(v, self.direct) + F.conv2d(near, self.near)
                if inputs[1] == SCORE:
                    scores.append(y.permute(0, 2, 3, 1).reshape(batch, -1))
            elif op == "Relu":
                y = F.relu(v)
            elif op == "Add":
                y = v + graph[inputs[1]]
            elif op == "Mul":
                y = v * graph[inputs[1]]
            elif op == "Reshape":
                shape = self.shapes[inputs[1]]
                if shape[0] not in (0, 1):
                    raise ValueError("Unexpected reshape")
                y = v.reshape(batch, *shape[1:])
            elif op == "Transpose":
                y = v.permute(*a["perm"])
            elif op == "Sigmoid":
                y = v.sigmoid()
            elif op == "InstanceNormalization":
                y = F.group_norm(v, v.shape[1], graph[inputs[1]], graph[inputs[2]], a["epsilon"])
            elif op == "Resize":
                y = F.interpolate(v, size=self.shapes[inputs[-1]][-2:], mode="nearest")
            else:
                pool = F.max_pool2d if op == "MaxPool" else F.avg_pool2d
                opts = (
                    {"count_include_pad": bool(a.get("count_include_pad", 0))}
                    if op == "AveragePool"
                    else {}
                )
                y = pool(
                    v,
                    tuple(a["kernel_shape"]),
                    tuple(a["strides"]),
                    a["padding"],
                    ceil_mode=bool(a.get("ceil_mode", 0)),
                    **opts,
                )
            graph[out] = y
            for k in inputs:
                if k in users:
                    users[k] -= 1
                    if not users[k] and k not in self.outputs:
                        del graph[k]
        outputs = [graph[k] for k in self.outputs]
        if not taps:
            return outputs
        return torch.cat(scores, 1), torch.cat(outputs[3:], 1), hidden

    @torch.no_grad()
    def export(self, dest):
        m = onnx.load(self.source)
        for t in m.graph.initializer:
            if t.name in self.alias:
                v = self.combined() if t.name == HIDDEN else self.weight(t.name)
                a = v.detach().float().cpu().numpy()
                if not np.isfinite(a).all():
                    raise ValueError("Nonfinite weight")
                if not np.array_equal(numpy_helper.to_array(t), a):
                    t.CopyFrom(numpy_helper.from_array(a, t.name))
        layer = 0
        for n in m.graph.node:
            if n.op_type == "Conv" and n.input[1] == HIDDEN:
                d = self.dilation[layer]
                layer += 1
                for attr in n.attribute:
                    if attr.name in ("pads", "dilations"):
                        attr.ints[:] = [d] * len(attr.ints)
        onnx.checker.check_model(m)
        validate_graph(m)
        Path(dest).write_bytes(m.SerializeToString())
        return m
