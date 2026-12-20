"""Supplement exact-hash screening with numerical equivalence for the matching YOLO11s layout."""

import json

import numpy as np
from onnx import numpy_helper as nh

from .audit import BASE, DATA, OUT, digest, graph


def arrays(path):
    return {
        w.name.replace("model.model.", "model."): nh.to_array(w).astype("d")
        for w in graph(path).graph.initializer
        if len(w.dims) == 4
    }


def compare():
    a, b = DATA / "d11s.onnx", BASE / "data/budget/other/yolo11s.onnx"
    x, y = arrays(a), arrays(b)
    if set(x) != set(y) or any(x[k].shape != y[k].shape for k in x):
        raise ValueError("YOLO11s layout mismatch")
    err = {k: float(np.max(abs(x[k] - y[k]))) for k in x}
    if max(err.values()) > 1.0e-6:
        raise ValueError("Changed duplicate")
    return {
        "d11s_sha256": digest(a),
        "older_yolo11s_sha256": digest(b),
        "same_named_4d": len(err),
        "identical": sum(v == 0 for v in err.values()),
        "max_abs_difference": max(err.values()),
        "decision": "Exclude near-identical candidate d11s even though 34 hashes differ.",
    }


if __name__ == "__main__":
    r = compare()
    (OUT / "reexports.json").write_text(json.dumps(r, indent=2) + "\n")
    print(r)
