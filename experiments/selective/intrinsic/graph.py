"""Small CPU differentiable interpreter for the listed detector prefixes.

No ONNX custom code, scripts, model execution providers or pickled objects are loaded.
Only input tensors receive gradients. The version of each graph under test is
independently checked at its raw output taps against ONNX Runtime.
"""

import os
from collections import Counter

import numpy as np
import onnx
import torch
from onnx import numpy_helper as nh
from torch.nn import functional as F

from .heads import needed, outputs


def setup():
    torch.set_num_threads(int(os.environ.get("PG_SPATIAL_THREADS", "1")))
    torch.use_deterministic_algorithms(True)


def _read(tensor):
    if tensor.external_data or tensor.data_location == onnx.TensorProto.EXTERNAL:
        raise ValueError("Inline ONNX only")
    return torch.from_numpy(np.array(nh.to_array(tensor), copy=True))


def _vec(x):
    return tuple(int(i) for i in x.reshape(-1).tolist())


def _op(tag, v, a, n):
    x = v[0] if v else None
    if tag in ("Conv", "ConvTranspose", "MaxPool", "AveragePool"):
        pads = a.get("pads", (0, 0, 0, 0))
        stride = a.get("strides", (1, 1))
        dilation = a.get("dilations", (1, 1))
        if tuple(pads[:2]) != tuple(pads[2:]):
            raise ValueError("Asymmetric padding")
        pad = pads[:2]
        if tag == "Conv":
            return F.conv2d(
                *v,
                stride=stride,
                padding=pad,
                dilation=dilation,
                groups=a.get("group", 1),
            )
        if tag == "ConvTranspose":
            return F.conv_transpose2d(
                *v,
                stride=stride,
                padding=pad,
                output_padding=a.get("output_padding", (0, 0)),
                dilation=dilation,
                groups=a.get("group", 1),
            )
        ceil = bool(a.get("ceil_mode"))
        if tag == "MaxPool":
            return F.max_pool2d(x, a["kernel_shape"], stride, pad, dilation, ceil)
        return F.avg_pool2d(
            x, a["kernel_shape"], stride, pad, ceil, bool(a.get("count_include_pad"))
        )
    if tag == "Relu":
        return F.relu(x)
    if tag == "Sigmoid":
        return x.sigmoid()
    if tag == "LeakyRelu":
        return F.leaky_relu(x, a["alpha"])
    if tag == "Identity":
        return x
    if tag == "Add":
        return x + v[1]
    if tag == "Sub":
        return x - v[1]
    if tag == "Mul":
        return x * v[1]
    if tag == "Div":
        return (
            x / v[1]
            if x.dtype.is_floating_point
            else torch.div(x, v[1], rounding_mode="trunc")
        )
    if tag == "MatMul":
        return x @ v[1]
    if tag == "Softmax":
        return F.softmax(x, dim=a["axis"])
    if tag == "Concat":
        return torch.cat(v, dim=a["axis"])
    if tag == "Transpose":
        return x.permute(*a["perm"])
    if tag == "Cast":
        dtype = {
            1: torch.float32,
            6: torch.int32,
            7: torch.int64,
            9: torch.bool,
            10: torch.float16,
            11: torch.float64,
        }
        return x.to(dtype[a["to"]])
    if tag == "Shape":
        return torch.tensor(
            x.shape[a.get("start", 0) : a.get("end")], dtype=torch.int64
        )
    if tag == "Gather":
        ids = v[1]
        axis = a.get("axis", 0) % x.ndim
        q = (slice(None),) * axis + (ids.long(),)
        return x[q]
    if tag == "Floor":
        return x.floor()
    if tag == "Reshape":
        shape = tuple(
            x.shape[j] if d == 0 and not a.get("allowzero") else d
            for j, d in enumerate(_vec(v[1]))
        )
        return x.reshape(*shape) if shape else x.reshape(())
    if tag == "Unsqueeze":
        axes = _vec(v[1]) if len(v) > 1 else a["axes"]
        size = x.ndim + len(axes)
        for dim in sorted(i % size for i in axes):
            x = x.unsqueeze(dim)
        return x
    if tag == "Split":
        ax = a.get("axis", 0)
        widths = _vec(v[1]) if len(v) > 1 else a.get("split")
        return torch.split(x, widths, dim=ax) if widths else torch.chunk(x, n, dim=ax)
    if tag == "Slice":
        start, end = map(_vec, v[1:3])
        axes = (
            _vec(v[3]) if len(v) > 3 and v[3] is not None else tuple(range(len(start)))
        )
        steps = _vec(v[4]) if len(v) > 4 and v[4] is not None else (1,) * len(start)
        indices = [slice(None)] * x.ndim
        for axis, b, e, step in zip(axes, start, end, steps, strict=True):
            if step < 0:
                u, w, z = slice(b, e, step).indices(x.shape[axis])
                x = torch.index_select(x, axis, torch.arange(u, w, z))
            else:
                indices[axis] = slice(b, e, step)
        return x[tuple(indices)]
    if tag == "Expand":
        return x.expand(torch.broadcast_shapes(x.shape, _vec(v[1])))
    if tag == "Resize":
        if any(
            a.get(k) != z
            for k, z in {
                "mode": b"nearest",
                "nearest_mode": b"floor",
                "coordinate_transformation_mode": b"asymmetric",
            }.items()
        ):
            raise ValueError("Unsupported resize mode")
        if len(v) >= 4 and v[3] is not None and v[3].numel():
            return F.interpolate(x, size=_vec(v[3])[-2:], mode="nearest")
        scales = tuple(v[2].tolist())
        return F.interpolate(x, scale_factor=scales[-2:], mode="nearest")
    if tag == "InstanceNormalization":
        dims = tuple(range(2, x.ndim))
        shape = (1, -1) + (1,) * len(dims)
        var, mean = torch.var_mean(x, dims, correction=0, keepdim=True)
        return (x - mean) * torch.rsqrt(var + a["epsilon"]) * v[1].reshape(shape) + v[
            2
        ].reshape(shape)
    raise KeyError("Unsupported ONNX op " + tag)


class Prefix:
    def __init__(self, k, m):
        if len(m.graph.input) != 1 or m.functions or m.graph.sparse_initializer:
            raise ValueError("Expected plain ONNX detector")
        self.key = k
        self.x = m.graph.input[0].name
        self.names = outputs(k, m)
        self.steps = []
        nodes = needed(m, self.names)
        touched = Counter(s for n in nodes for s in n.input if s)
        self.constants = {
            t.name: _read(t) for t in m.graph.initializer if t.name in touched
        }
        for node in nodes:
            if node.domain:
                raise ValueError("Unknown domain")
            a = {v.name: onnx.helper.get_attribute_value(v) for v in node.attribute}
            if node.op_type == "Constant":
                self.constants[node.output[0]] = _read(a["value"])
                continue
            self.steps.append((node.op_type, tuple(node.input), tuple(node.output), a))
        self.touched = touched
        self.targets = {q for z in self.names for q in z}
        if any(x.requires_grad for x in self.constants.values()):
            raise ValueError("Non-frozen weights")

    def __call__(self, x):
        z = self.constants.copy()
        z[self.x] = x
        counts = self.touched.copy()
        for i, (op, src, dst, attrs) in enumerate(self.steps):
            inputs = [z[t] if t else None for t in src]
            try:
                ans = _op(op, inputs, attrs, len(dst))
            except (RuntimeError, ValueError, KeyError, TypeError, IndexError) as e:
                shapes = [tuple(y.shape) if y is not None else None for y in inputs]
                raise ValueError(
                    f"{self.key} step {i} {op} {src} {shapes} {attrs}"
                ) from e
            values = ans if isinstance(ans, tuple) else (ans,)
            for name, value in zip(dst, values, strict=True):
                z[name] = value
            for name in src:
                if name:
                    counts[name] -= 1
                    if not counts[name] and name not in self.targets:
                        del z[name]
        return [[z[name] for name in level] for level in self.names]


def ort_values(m, taps, x):
    """Extra independent mathematical forward, numerics audit only."""
    import onnxruntime as ort

    shape = {}
    for i, names in enumerate(taps):
        for name in names:
            shape[name] = i
    orig = {o.name: o for o in m.graph.output}
    for name in shape:
        if name not in orig:
            m.graph.output.append(
                onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None)
            )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.log_severity_level = 3
    model = ort.InferenceSession(
        m.SerializeToString(), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    vals = model.run(list(shape), {m.graph.input[0].name: x})
    return dict(zip(shape, vals, strict=True))
