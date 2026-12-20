"""Independent runtime shape audit of every multiply-rich operator in each graph."""

from __future__ import annotations

import json
import math
from collections import Counter

import numpy as np
import onnx
import onnxruntime as ort

from . import catalog
from .pg_models import active, physical, recover, sha


def _mac(op, x, w, y):
    if not x or not w or not y or min(*x, *w, *y) < 1:
        raise ValueError("Incomplete graph dimensions")
    if op.op_type == "MatMul":
        if min(len(x), len(w)) < 2 or x[-1] != w[-2]:
            raise ValueError(op.name)
        expected = (*np.broadcast_shapes(x[:-2], w[:-2]), x[-2], w[-1])
        if y != expected:
            raise ValueError("Unexpected MatMul broadcasting")
        return math.prod(expected[:-2]) * x[-2] * w[-1] * x[-1]
    a = {k.name: onnx.helper.get_attribute_value(k) for k in op.attribute}
    group = int(a.get("group", 1))
    if not (len(x) == len(w) == len(y) == 4 and x[0] == y[0] == 1 and group > 0):
        raise ValueError("Unexpected convolution dimensions")
    if op.op_type == "Conv":
        if x[1] != w[1] * group or y[1] != w[0] or w[0] % group:
            raise ValueError("Invalid convolution groups")
        return math.prod(y) * (x[1] // group) * math.prod(w[2:])
    if (
        x[1] != w[0]
        or y[1] != group * w[1]
        or tuple(a.get("strides", ())) != w[2:]
        or any(a.get("pads", ()))
        or any(a.get("output_padding", ()))
        or any(v != 1 for v in a.get("dilations", ()))
        or x[2] * w[2] != y[2]
        or x[3] * w[3] != y[3]
    ):
        raise ValueError("Unexpected transposed convolution")
    return math.prod(x) * (y[1] // group) * math.prod(w[2:])


def measure(blob):
    m = onnx.load_model_from_string(blob)
    g = m.graph
    unsupported = {
        "Attention",
        "Gemm",
        "Einsum",
        "If",
        "Loop",
        "Scan",
        "QLinearConv",
        "QLinearMatMul",
        "ConvInteger",
        "MatMulInteger",
        "MatMulNBits",
        "DynamicQuantizeLinear",
        "QuantizeLinear",
    }
    if (
        m.functions
        or len(g.input) != 1
        or any(t.external_data or t.data_type not in (1, 7) for t in g.initializer)
        or any(n.domain or n.op_type in unsupported for n in g.node)
    ):
        raise ValueError("Unsupported computation or non-FP32 parameters")
    onnx.checker.check_model(m)
    node_count = len(g.node)
    ops = [n for n in g.node if n.op_type in {"Conv", "ConvTranspose", "MatMul"}]
    outputs = []
    for i, n in enumerate(ops):
        for j, tensor in enumerate([*n.input[:2], n.output[0]]):
            name = f"public_mac_{i}_{j}"
            g.node.append(onnx.helper.make_node("Shape", [tensor], [name]))
            g.output.append(
                onnx.helper.make_tensor_value_info(name, onnx.TensorProto.INT64, [None])
            )
            outputs.append(name)
    options = ort.SessionOptions()
    options.inter_op_num_threads = options.intra_op_num_threads = 1
    options.log_severity_level = 3
    rt = ort.InferenceSession(
        m.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    taps = rt.run(outputs, {rt.get_inputs()[0].name: np.zeros((1, 3, 640, 640), "f")})
    shapes = [tuple(map(int, t)) for t in taps]
    totals = Counter()
    proof = []
    for n, x, w, y in zip(ops, shapes[::3], shapes[1::3], shapes[2::3], strict=True):
        mac = _mac(n, x, w, y)
        totals[n.op_type] += mac
        proof.append((n.name, n.op_type, x, w, y, mac))
    digest = sha(catalog.canonical(proof))
    return {
        "nodes": node_count,
        "conv": sum(n.op_type == "Conv" for n in ops),
        "convtranspose": sum(n.op_type == "ConvTranspose" for n in ops),
        "matmul": sum(n.op_type == "MatMul" for n in ops),
        "standard_mac": totals["Conv"],
        "convtranspose_mac": totals["ConvTranspose"],
        "conv_mac": totals["Conv"] + totals["ConvTranspose"],
        "matmul_mac": totals["MatMul"],
        "total_mac": sum(totals.values()),
        "all_shape_digest": digest,
        "matmul_or_transpose_detail": [r for r in proof if r[1] != "Conv"],
    }


def run(keys=None):
    snapshot = catalog.freeze()
    result = {
        "freeze": catalog.LOCK,
        "method": "Synthetic [1,3,640,640] shape taps on a disposable graph; multiply-accumulates counted once.",
        "ort": ort.__version__,
        "models": {},
    }
    for key in keys or catalog.selection(snapshot):
        files = {}
        entry = catalog.patch_files(snapshot, key, files)
        base = recover(entry, catalog.source_path(snapshot, key), files.__getitem__)
        row = {"family": entry["family"], "graphs": {}}
        for arm in active(entry):
            graph = physical(entry, arm, base, files.__getitem__)
            stats = measure(graph)
            ref = snapshot["models"][key]
            expected = ref["before"] if arm == "base" else ref[arm]["cost"]
            for k in (
                "nodes",
                "conv",
                "matmul",
                "conv_mac",
                "convtranspose_mac",
                "matmul_mac",
                "total_mac",
            ):
                if expected.get(k, 0) != stats[k]:
                    raise ValueError((key, arm, k, expected.get(k), stats[k]))
            if "cost" not in row:
                row["cost"] = stats
            if row["cost"] != stats:
                raise ValueError("Graph execution shape changed")
            row["graphs"][arm] = sha(graph)
            del graph
        result["models"][key] = row
        print(key, len(row["graphs"]), row["cost"]["total_mac"], flush=True)
        catalog.OUT.mkdir(parents=True, exist_ok=True)
        dest = catalog.OUT / ("mac.json" if keys is None else "mac_subset.json")
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        tmp.replace(dest)
    return result


if __name__ == "__main__":
    run()
