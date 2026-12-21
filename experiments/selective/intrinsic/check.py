"""Cross-check tapped mathematical activations before any directional decision."""

import argparse
import gc
import hashlib
import json
import time

import numpy as np
import onnx
import torch

from .catalog import OUT, registry, source
from .graph import Prefix, ort_values, setup
from .heads import anchors, field, tap


def validate(k):
    start = time.monotonic()
    raw = source(k).read_bytes()
    if hashlib.sha256(raw).hexdigest() != registry()[k]["sha256"]:
        raise ValueError("Source drift")
    m = onnx.load_model_from_string(raw)
    del raw
    net = Prefix(k, m)
    arr = field(k, 127.5, 2.0, 92351)
    expected = ort_values(m, net.names, arr)
    del m
    x = torch.from_numpy(arr).requires_grad_()
    out = net(x)
    errors = []
    for i, (names, values) in enumerate(zip(net.names, out, strict=True)):
        for name, v in zip(names, values, strict=True):
            ref = expected[name].astype("d")
            actual = v.detach().numpy().astype("d")
            delta = np.abs(ref - actual)
            if ref.shape != actual.shape:
                raise ValueError(name)
            errors.append(
                {
                    "tap": name,
                    "shape": list(ref.shape),
                    "max_abs": float(delta.max()),
                    "max_scaled": float((delta / (1 + np.abs(ref))).max()),
                    "rms": float(np.sqrt((delta**2).mean())),
                }
            )
    vals = []
    for i, level in enumerate(out):
        for a in range(anchors(k)):
            _b, p, z, w = tap(k, i, a, [40 >> i, 40 >> i], level)
            vals.append(p + (z + w).sum() * 0.01)
    grad = torch.autograd.grad(torch.stack(vals).sum(), x)[0]
    if not torch.isfinite(grad).all() or not grad.any():
        raise ValueError("Unusable response")
    duration = time.monotonic() - start
    print(
        k,
        len(errors),
        f"{max(x['max_abs'] for x in errors):.3g}",
        f"{max(x['max_scaled'] for x in errors):.3g}",
        f"{duration:.3g} s",
        flush=True,
    )
    return {
        "taps": errors,
        "gradient_l2": float(torch.linalg.vector_norm(grad)),
        "math_forward": 2,
        "vjp": 1,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("keys", nargs="*")
    args = parser.parse_args()
    setup()
    rows = {}
    for k in args.keys or registry():
        rows[k] = validate(k)
        gc.collect()
    if not args.keys:
        (OUT / "taps.json").write_text(
            json.dumps(rows, indent=2, allow_nan=False) + "\n"
        )
