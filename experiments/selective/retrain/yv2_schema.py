"""Extract a pinned ONNX execution plan with every learned numeric byte removed.

This module intentionally has no dependency on torch, the local application,
published Python model code, any image dataset, or any annotation loader.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import math
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

SOURCE_SHA256 = "8ad769e4e9fd5869baa4243367e041df901a228e121a1602deec85074d2bd7ed"
SCHEMA_SHA256 = "de2ac8b9aa616d8f9239caa2d423051507f760cb70ec77f1874060d2f7aa1358"
STRUCT_BYTES = 431281
WEIGHT_BYTES = 74844760
STRIDES = (4, 8, 16)
ANCHORS = (
    ((19.203125, 16.0), (24.1875, 20.15625), (30.484375, 25.40625)),
    ((38.40625, 32.0), (48.375, 40.3125), (60.96875, 50.8125)),
    ((76.8125, 64.0), (96.75, 80.625), (121.9375, 101.5625)),
)
ANCHOR_NAMES = ("onnx::Mul_1589", "onnx::Mul_1620", "onnx::Mul_1651")
LINEARS = {
    f"onnx::MatMul_{idx + offset}": f"model.{block}.fc.{2 * offset}.weight"
    for idx, block in zip((1528, 1547, 1566), (28, 30, 32), strict=True)
    for offset in (0, 1)
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_bytes(path, data, source=None):
    """Atomic write. Never overwrite the supplied execution plan."""
    dest = Path(path)
    if source is not None and dest.resolve() == Path(source).resolve():
        raise ValueError("Refusing to replace source")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as d:
        tmp = Path(d) / "pending"
        tmp.write_bytes(data)
        tmp.replace(dest)
    return dest


def _read(source):
    path = Path(source)
    if path.stat().st_size > 80_000_000:
        raise ValueError("Unexpected detector size")
    with path.open("rb") as stream:
        compressed = stream.read(2) == b"\x1f\x8b"
    if compressed:
        with gzip.open(path, "rb") as stream:
            plan = stream.read(STRUCT_BYTES + 1)
        if len(plan) != STRUCT_BYTES or sha256(plan) != SCHEMA_SHA256:
            raise ValueError("Invalid weight-free architecture")
        return plan
    return path.read_bytes()


def extract(source, clean=False):
    """Read a full compatible ONNX or, only for clean=True, its bare plan.

    The safety boundary is structural. Only known raw FP32 initializer slots
    may vary. Every op, edge, dimension, anchor and embedded constant is pinned.
    In clean mode no learned value is converted into a NumPy or torch tensor.
    """
    model = onnx.load_model_from_string(_read(source))
    if len(model.graph.initializer) != 288:
        raise ValueError("Expected 288 initializers")
    values = {}
    size = 0
    for entry in model.graph.initializer:
        if entry.name in ANCHOR_NAMES:
            continue
        expected = 4 * math.prod(entry.dims)
        size += expected
        if not clean:
            if len(entry.raw_data) != expected:
                raise ValueError(
                    "Missing pretrained weights. Use clean=True for a bare plan."
                )
            values[entry.name] = np.frombuffer(entry.raw_data, dtype="<f4").reshape(
                tuple(entry.dims)
            )
        entry.ClearField("raw_data")
    plan = model.SerializeToString(deterministic=True)
    if (
        len(plan) != STRUCT_BYTES
        or size != WEIGHT_BYTES
        or sha256(plan) != SCHEMA_SHA256
    ):
        raise ValueError("Incompatible topology, constant, dtype or shape")
    if not clean and (
        len(values) != 285 or any(not np.isfinite(a).all() for a in values.values())
    ):
        raise ValueError("Invalid weight data")
    return plan, values


def describe(plan):
    """Audit constants, logical uses and physical storage of the known architecture."""
    if sha256(plan) != SCHEMA_SHA256:
        raise ValueError("Unknown plan")
    g = onnx.load_model_from_string(plan).graph
    slots = {v.name: tuple(v.dims) for v in g.initializer if v.name not in ANCHOR_NAMES}
    anchors = {v.name: v for v in g.initializer if v.name in ANCHOR_NAMES}
    if any(v.raw_data for v in g.initializer if v.name in slots):
        raise ValueError("Unstripped values")
    for i, name in enumerate(ANCHOR_NAMES):
        np.testing.assert_array_equal(
            numpy_helper.to_array(anchors[name]).reshape(3, 2), ANCHORS[i]
        )
    aliases = {n.output[0]: n.input[0] for n in g.node if n.op_type == "Identity"}
    users = {name: [] for name in slots}
    constants = {"integer": 0, "grid": 0, "resize": 0, "scalar": 0}
    for n in g.node:
        if n.op_type in {"Conv", "MatMul", "BatchNormalization"}:
            for logical in n.input[1:]:
                base = aliases.get(logical, logical)
                users[base].append(logical)
        if n.op_type != "Constant":
            continue
        x = numpy_helper.to_array(n.attribute[0].t)
        if np.issubdtype(x.dtype, np.integer):
            constants["integer"] += 1
        elif x.ndim == 5 and x.shape[2] in (160, 80, 40):
            edge = x.shape[2]
            grid = np.stack(np.meshgrid(np.arange(edge), np.arange(edge)), axis=-1)
            np.testing.assert_array_equal(x, grid[None, None])
            constants["grid"] += 1
        elif x.shape == (4,):
            np.testing.assert_array_equal(x, [1, 1, 2, 2])
            constants["resize"] += 1
        elif x.ndim == 0 and x.item() in (0.5, 2, 4, 8, 16):
            constants["scalar"] += 1
        else:
            raise ValueError("Unexpected embedded float constant")
    if (len(slots), len(aliases), len(anchors), sum(map(len, users.values()))) != (
        285,
        25,
        3,
        310,
    ):
        raise ValueError("Unexpected initializer dependencies")
    if any(not v for v in users.values()):
        raise ValueError("Unresolved initializer")
    return slots, aliases, users, constants


def make_plan(source, destination):
    plan, _ = extract(source, clean=True)
    describe(plan)
    path = write_bytes(
        destination, gzip.compress(plan, compresslevel=9, mtime=0), source
    )
    if extract(path, clean=True)[0] != plan:
        raise RuntimeError("Plan round trip failed")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    path = make_plan(args.source, args.destination)
    print("architecture", SCHEMA_SHA256, path.stat().st_size, "compressed bytes")
