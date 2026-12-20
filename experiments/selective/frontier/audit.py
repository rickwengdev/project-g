"""Inspect the 640 inference graph and detect relabeled model releases."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

from experiments.adapt.core import FILES
from experiments.budget.study import inspect

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
DATA = BASE / "data/selective/frontier"
OUT = BASE / "reports/selective/frontier"
LIMIT = 24000000000


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def graph(p):
    m = onnx.load(p, load_external_data=False)
    if (
        m.functions
        or any(n.domain or n.op_type in {"Scan", "Loop", "If"} for n in m.graph.node)
        or any(v.external_data for v in m.graph.initializer)
    ):
        raise ValueError("Unsupported graph")
    onnx.checker.check_model(m)
    return m


def fingerprints(p):
    m = graph(p)
    params = {v.name: v for v in m.graph.initializer}
    for n in m.graph.node:
        if n.op_type == "Identity" and n.input[0] in params:
            params[n.output[0]] = params[n.input[0]]
    kernels = Counter()
    for n in m.graph.node:
        if n.op_type != "Conv":
            continue
        if n.input[1] not in params:
            raise ValueError("Nonconstant conv filter")
        x = numpy_helper.to_array(params[n.input[1]]).astype("<f4", copy=True)
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite filter")
        x[x == 0] = 0
        h = hashlib.sha256(str(x.shape).encode())
        h.update(x.tobytes(order="C"))
        kernels[h.hexdigest()] += 1
    if not kernels:
        raise ValueError("Not a convolutional detector")
    return kernels


def transpose_cost(path):
    """Count standard and upsampling convolutions, only exact non-overlapping 2x2 upsamplers."""
    model = graph(path)
    g = model.graph
    if any(n.op_type in {"MatMul", "Gemm", "If", "Einsum"} for n in g.node):
        raise ValueError("Unsupported multiplications")
    nodes = [n for n in g.node if n.op_type in ("Conv", "ConvTranspose")]
    taps = []
    for i, node in enumerate(nodes):
        for j, v in enumerate([node.input[1], node.input[0], node.output[0]]):
            out = f"dim_{i}_{j}"
            taps.append(out)
            g.node.append(onnx.helper.make_node("Shape", [v], [out]))
            g.output.append(
                onnx.helper.make_tensor_value_info(out, onnx.TensorProto.INT64, [4])
            )
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    rt = ort.InferenceSession(
        model.SerializeToString(), opts, providers=["CPUExecutionProvider"]
    )
    dims = rt.run(taps, {rt.get_inputs()[0].name: np.zeros((1, 3, 640, 640), "f")})
    standard = deconv = 0
    for node, w, x, y in zip(nodes, dims[::3], dims[1::3], dims[2::3], strict=True):
        assert x[0] == 1 and y[0] == 1
        if node.op_type == "Conv":
            assert y[1] == w[0]
            standard += int(w.prod() * y[2:].prod())
        else:
            a = {v.name: onnx.helper.get_attribute_value(v) for v in node.attribute}
            if (
                list(w[2:]) != [2, 2]
                or a["strides"] != [2, 2]
                or any(a["pads"])
                or not np.array_equal(x[2:] * 2, y[2:])
            ):
                raise ValueError("Nontrivial transpose convolution")
            deconv += int(w.prod() * x[2:].prod())
    return {
        "standard_mac": standard,
        "convtranspose_mac": deconv,
        "conv_mac": standard + deconv,
        "matmul_mac": 0,
        "total_mac": standard + deconv,
        "conv": sum(n.op_type == "Conv" for n in nodes),
        "deconv": sum(n.op_type == "ConvTranspose" for n in nodes),
        "sha256": digest(path),
    }


def inventory(names):
    prior = {k: fingerprints(v) for k, v in FILES.items()}
    result = {}
    for key in names:
        p = DATA / f"{key}.onnx"
        info = json.loads((DATA / f"{key}.json").read_text())
        if digest(p) != info["sha256"]:
            raise ValueError(f"Model changed: {key}")
        fp = fingerprints(p)
        common = {k: (fp & z).total() for k, z in prior.items()}
        closest = max(common, key=common.get)
        overlap = common[closest]
        stats = {
            "closest": closest,
            "common": overlap,
            "conv": fp.total(),
            "prior_conv": prior[closest].total(),
        }
        if overlap >= 0.75 * min(fp.total(), prior[closest].total()):
            report = {"match": stats, "status": "shared_conv_kernels", "info": info}
        else:
            try:
                mac = transpose_cost(p) if key.startswith(("m6", "d6")) else inspect(p)
                report = {
                    "match": stats,
                    "status": "within" if mac["conv_mac"] <= LIMIT else "above",
                    "mac": mac,
                    "info": info,
                }
            except (ValueError, RuntimeError) as err:
                report = {
                    "match": stats,
                    "status": "unsupported",
                    "error": str(err)[:180],
                    "info": info,
                }
        result[key] = report
        print(
            key,
            stats,
            report["status"],
            report.get("mac", {}).get("conv_mac"),
            flush=True,
        )
        prior[key] = fp
        (OUT / "inventory.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    inventory(
        sys.argv[1:]
        or sorted(
            p.stem for p in DATA.glob("*.onnx") if p.with_suffix(".json").exists()
        )
    )
