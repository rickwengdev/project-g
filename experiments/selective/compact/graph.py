"""Read the pinned raw YOLOv7-face DAG. No upstream Python or pickled model is loaded."""

import numpy as np
import onnx
from onnx import TensorProto
from onnx import helper as oh
from onnx import numpy_helper as nh


def read(source):
    m = onnx.load(source, load_external_data=False)
    if (
        m.functions
        or any(n.domain for n in m.graph.node)
        or any(t.external_data for t in m.graph.initializer)
    ):
        raise ValueError("Expected plain ONNX")
    onnx.checker.check_model(m)
    g = m.graph
    if len(g.input) != 1 or len(g.output) != 3:
        raise ValueError("Wrong detector")
    w = {p.name: nh.to_array(p) for p in g.initializer}
    steps = []
    outputs = {g.input[0].name: -1}
    convs = {}
    i = 0
    while i < len(g.node):
        n = g.node[i]
        if n.op_type == "Shape":
            break
        if n.op_type in ("Constant", "Identity"):
            i += 1
            continue
        inp = [outputs[z] for z in n.input if z in outputs]
        a = {x.name: oh.get_attribute_value(x) for x in n.attribute}
        idx = len(steps)
        out = n.output[0]
        params = (0, 0, 0)
        if n.op_type == "Conv":
            if a["group"] != 1 or list(a["dilations"]) != [1, 1] or len(inp) != 1:
                raise ValueError("Only dense undilated stem")
            nl, prod = g.node[i + 1 : i + 3]
            if (
                nl.op_type != "Sigmoid"
                or prod.op_type != "Mul"
                or set(prod.input) != {nl.output[0], out}
            ):
                raise ValueError("Expected SiLU")
            out = prod.output[0]
            convs[idx] = tuple(w[t] for t in n.input[1:])
            params = (a["kernel_shape"][0], a["strides"][0], a["pads"][0])
            i += 2
        elif n.op_type == "MaxPool":
            params = (a["kernel_shape"][0], a["strides"][0], a["pads"][0])
        elif n.op_type == "Resize":
            if a["mode"] != b"nearest" or a["nearest_mode"] != b"floor":
                raise ValueError(n.name)
        elif n.op_type != "Concat" or a["axis"] != 1:
            raise ValueError(n.name)
        steps.append((n.op_type, tuple(inp), params))
        outputs[out] = idx
        i += 1
    heads = []
    # Eliminate the known inference-only selector and the diagonal implicit
    # gains exactly. The student keeps only the 18 raw detections per cell.
    for level in range(3):
        prefix = "model.105."
        weight, bias = [
            w[f"{prefix}m.{level}.{name}"].astype("d") for name in ("weight", "bias")
        ]
        b = w[f"{prefix}ia.{level}.implicit"].ravel().astype("d")
        gain = w[f"{prefix}im.{level}.implicit"].ravel().astype("d")
        bias = (bias + weight[:, :, 0, 0] @ b) * gain
        weight *= gain[:, None, None, None]
        w2, b2 = [w[f"{prefix}m_kpt.{level}.{name}"] for name in ("weight", "bias")]
        select = w[prefix + "face_select.0.weight"][:, :, 0, 0]
        wt = select @ np.concatenate((weight, w2))[:, :, 0, 0]
        bt = select @ np.concatenate((bias, b2))
        src = outputs[f"/model.{102 + level}/act/Mul_output_0"]
        heads.append((src, (wt[:, :, None, None].astype("f"), bt.astype("f"))))
    if len(convs) != 89 or len(steps) != 116:
        raise ValueError((len(convs), len(steps)))
    return steps, convs, heads


def size_tables(steps, convs):
    shapes = {-1: (3, 640)}
    for i, (op, src, (k, s, p)) in enumerate(steps):
        c, h = shapes[src[0]]
        if op == "Conv":
            weight = convs[i][0]
            assert weight.shape[1:] == (c, k, k)
            c = weight.shape[0]
        if op in ("Conv", "MaxPool"):
            h = (h + 2 * p - k) // s + 1
        if op == "Resize":
            h *= 2
        if op == "Concat":
            c = sum(shapes[j][0] for j in src)
            assert all(shapes[j][1] == h for j in src)
        shapes[i] = (c, h)
    return shapes


def plan(steps, convs, heads, width=1.0, scheme="balanced"):
    shape = size_tables(steps, convs)
    dims = {-1: 3}
    cost = 0
    for i, (op, src, (k, s, p)) in enumerate(steps):
        c, h = shape[i]
        if op == "Conv":
            # Protect channels in high-resolution stem. Later readouts have
            # the largest fan-out and can tolerate stronger redundancy removal.
            ratio = width
            if scheme == "balanced":
                if i == 0:
                    ratio = 1.0
                elif i < 4:
                    ratio = width + (1 - width) * 0.28
                elif i >= len(steps) - 3:
                    ratio = width * 0.82 if width < 0.9999 else 1.0
            dims[i] = min(c, max(8, int(np.rint(c * ratio / 8)) * 8))
            cost += h * h * dims[i] * dims[src[0]] * k * k
        elif op == "Concat":
            dims[i] = sum(dims[j] for j in src)
        else:
            dims[i] = dims[src[0]]
    for src, (weight, _) in heads:
        cost += dims[src] * shape[src][1] ** 2 * len(weight)
    return cost, dims


def fit_width(steps, convs, heads, goal):
    choices = {}
    for w in sorted(np.arange(0.45, 1.0001, 0.0005), reverse=True):
        cost, dims = plan(steps, convs, heads, w)
        if cost <= goal:
            choices[cost] = dims
            break
    if not choices:
        raise ValueError("No feasible width")
    cost, dims = next(iter(choices.items()))
    shape = size_tables(steps, convs)
    # Allocate unused budget to fine-grid features, without masks or tiling.
    for i in range(len(steps) - 1, -1, -1):
        if i not in convs or dims[i] >= shape[i][0]:
            continue
        prev = dims.copy()
        dims[i] += 8
        candidate = 0
        for j, (op, src, (k, s, p)) in enumerate(steps):
            if op == "Conv":
                candidate += shape[j][1] ** 2 * dims[j] * dims[src[0]] * k * k
            elif op == "Concat":
                dims[j] = sum(dims[z] for z in src)
            else:
                dims[j] = dims[src[0]]
        candidate += sum(18 * dims[src] * shape[src][1] ** 2 for src, attrs in heads)
        if candidate > goal:
            dims = prev
        else:
            cost = candidate
    return cost, dims


def export(steps, convs, heads, dest):
    nodes = []
    weights = []
    outputs = []
    names = {-1: "images"}

    def const(name, v):
        weights.append(nh.from_array(np.ascontiguousarray(v), name))
        return name

    def conv(source, tag, params, s, p):
        field = [
            const(tag + "." + n, v.astype("f"))
            for n, v in zip(("weight", "bias"), params, strict=True)
        ]
        side = params[0].shape[2]
        nodes.append(
            oh.make_node(
                "Conv",
                [source, *field],
                [tag],
                name=tag,
                strides=[s, s],
                pads=[p] * 4,
                kernel_shape=[side, side],
                dilations=[1, 1],
                group=1,
            )
        )
        return tag

    for i, (op, src, (k, s, p)) in enumerate(steps):
        xs = [names[j] for j in src]
        out = f"x{i}"
        names[i] = out
        if op == "Conv":
            z = conv(xs[0], f"c{i}", convs[i], s, p)
            nodes.append(oh.make_node("Sigmoid", [z], [out + "_s"]))
            nodes.append(oh.make_node("Mul", [z, out + "_s"], [out]))
        elif op == "MaxPool":
            nodes.append(
                oh.make_node(
                    op, xs, [out], kernel_shape=[k, k], strides=[s, s], pads=[p] * 4
                )
            )
        elif op == "Concat":
            nodes.append(oh.make_node(op, xs, [out], axis=1))
        elif op == "Resize":
            scale = const(out + "_scale", np.array([1, 1, 2, 2], "f"))
            nodes.append(
                oh.make_node(
                    op,
                    [*xs, "", scale],
                    [out],
                    mode="nearest",
                    nearest_mode="floor",
                    coordinate_transformation_mode="asymmetric",
                )
            )
        else:
            raise ValueError(op)
    for level, (src, params) in enumerate(heads):
        side = 80 >> level
        z = conv(names[src], f"head{level}", params, 1, 0)
        reshape = const(z + "_shape", np.array([1, 3, 6, side, side], np.int64))
        out = f"output{level}"
        nodes.append(oh.make_node("Reshape", [z, reshape], [z + "_r"]))
        nodes.append(oh.make_node("Transpose", [z + "_r"], [out], perm=[0, 1, 3, 4, 2]))
        outputs.append(
            oh.make_tensor_value_info(out, TensorProto.FLOAT, [1, 3, side, side, 6])
        )
    g = oh.make_graph(
        nodes,
        "CompactFace",
        [oh.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])],
        outputs,
        weights,
    )
    model = oh.make_model(g, opset_imports=[oh.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, dest)
