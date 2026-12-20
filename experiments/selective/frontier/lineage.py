"""Numerical bridge between the author's pinned raw tensor buffers and the ONNX mirror."""

import json
from collections import Counter
from zipfile import ZipFile

import numpy as np
from onnx import numpy_helper as nh

from .audit import DATA, OUT, digest, graph
from .provenance import ARTIFACT_SHA, URLS, get
from .yv2 import source


def candidates(arrays, w, b):
    for i, raw in enumerate(arrays[:-1]):
        if raw.size != w.size:
            continue
        direct = raw.reshape(w.shape)
        if np.array_equal(w, direct) and np.array_equal(b, arrays[i + 1]):
            yield i, "raw", 0.0, 0.0
        if i + 5 > len(arrays) or any(len(v) != len(b) for v in arrays[i + 1 : i + 5]):
            continue
        gamma, beta, mu, var = arrays[i + 1 : i + 5]
        if np.min(var) < 0:
            continue
        scale = gamma / np.sqrt(var + 0.001)
        wx = direct * scale[:, None, None, None]
        bx = beta - mu * scale
        e = float(np.max(abs(wx - w)))
        f = float(np.max(abs(bx - b)))
        if e <= 1.0e-6 and f <= 1.0e-6:
            yield i, "conv_bn", e, f


def run():
    p = get(URLS["author"], DATA / "yv2_author.archive", 37911727)
    if digest(p) != ARTIFACT_SHA:
        raise ValueError("Unrecognized original release")
    with ZipFile(p) as z:
        # Read fixed numeric data paths only. No torch.load, pickle or upstream code.
        arrays = [
            np.frombuffer(z.read(f"archive/data/{i}"), "<f2").astype("<f4")
            for i in range(611)
        ]
    onnx_path = source("yv2")
    g = graph(onnx_path).graph
    params = {x.name: nh.to_array(x) for x in g.initializer}
    for node in g.node:
        if node.op_type == "Identity" and node.input[0] in params:
            params[node.output[0]] = params[node.input[0]]
    conv = {}
    mm = {}
    bn = {}
    for node in g.node:
        if node.op_type == "Conv":
            w, b = [params[k] for k in node.input[1:]]
            matches = list(candidates(arrays, w, b))
            if len(matches) != 1:
                raise ValueError(node.name)
            conv[node.name] = matches[0]
        if node.op_type == "MatMul":
            v = params[node.input[1]]
            refs = [i for i, x in enumerate(arrays) if np.array_equal(v.T.ravel(), x)]
            if len(refs) != 1:
                raise ValueError(node.name)
            mm[node.name] = refs[0]
        if node.op_type == "BatchNormalization":
            refs = [
                i
                for i in range(len(arrays) - 3)
                if all(
                    np.array_equal(params[k], arrays[i + j])
                    for j, k in enumerate(node.input[1:])
                )
            ]
            if not refs:
                raise ValueError(node.name)
            bn[node.name] = refs
    if (len(conv), len(mm), len(bn)) != (98, 6, 27):
        raise ValueError("Checkpoint structure mismatch")
    if len({v[0] for v in conv.values()}) != 98:
        raise ValueError("Ambiguous mapping")
    report = {
        "archive_sha256": digest(p),
        "onnx_sha256": digest(onnx_path),
        "weights": dict(Counter(v[1] for v in conv.values())),
        "max_conv_weight_abs": max(v[2] for v in conv.values()),
        "max_bias_abs": max(v[3] for v in conv.values()),
        "conv_layout": "archive/data/<index>, type, max absolute weight and bias differences. BN eps=0.001.",
        "conv": conv,
        "matmul_transposed_exact": mm,
        "bn_exact_candidates": bn,
    }
    (OUT / "lineage.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        report["weights"],
        report["max_conv_weight_abs"],
        report["max_bias_abs"],
        len(mm),
        len(bn),
    )


if __name__ == "__main__":
    run()
