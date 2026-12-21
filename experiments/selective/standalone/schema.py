"""Conservative ONNX layout checks. This module never reads a path."""

import hashlib
import json

import numpy as np
import onnx
from onnx import numpy_helper as nh

MAX_MODEL_BYTES = 256 * 1024**2
MUTABLE_OPS = {"Conv", "ConvTranspose", "Gemm", "MatMul", "BatchNormalization", "PRelu"}


def digest(value):
    return hashlib.sha256(value).hexdigest()


def _inline(tensor):
    if tensor.external_data or tensor.data_location == onnx.TensorProto.EXTERNAL:
        raise ValueError("只接受單一檔案，禁止外部張量。")
    if tensor.HasField("segment"):
        raise ValueError("不支援分段張量。")


def parse(raw):
    """Parse bytes only. Do not resolve any possible ONNX external references."""
    if not raw or len(raw) > MAX_MODEL_BYTES:
        raise ValueError("ONNX 檔案為空或超過 256 MiB。")
    m = onnx.load_model_from_string(raw)
    g = m.graph
    if m.functions or m.training_info or g.sparse_initializer or not g.node:
        raise ValueError("不支援自訂函數、訓練圖、稀疏或空白模型。")
    if any(v.key in {"project_g_l4", "project_g_face_cert"} for v in m.metadata_props):
        raise ValueError("模型已含校正標記。")
    for t in g.initializer:
        _inline(t)
    for n in g.node:
        if n.domain:
            raise ValueError("不支援自訂運算域。")
        for a in n.attribute:
            if (
                a.HasField("g")
                or a.graphs
                or a.HasField("sparse_tensor")
                or a.sparse_tensors
            ):
                raise ValueError("不支援巢狀或稀疏子圖。")
            if a.HasField("t"):
                _inline(a.t)
            for t in a.tensors:
                _inline(t)
    onnx.checker.check_model(m)
    return m


def signature(m):
    """Bind decoder constants, edges, order, operator attributes and typed slots.

    Only declared learned FP32 slots may change. In particular, the DFL
    expectation filter and face selector kernels are part of the decoder.
    """
    h = hashlib.sha256()

    def add(blob):
        h.update(len(blob).to_bytes(8, "big"))
        h.update(blob)

    g = m.graph
    mutable = {
        name
        for n in g.node
        if n.op_type in MUTABLE_OPS
        for name in n.input[1:]
        if "face_select" not in name and ".dfl.conv." not in name
    }
    add(str(m.ir_version).encode())
    for seq in (m.opset_import, g.input, g.output, g.node):
        add(str(len(seq)).encode())
        for v in seq:
            add(v.SerializeToString(deterministic=True))
    for t in sorted(g.initializer, key=lambda obj: obj.name):
        if t.name in mutable:
            if t.data_type != onnx.TensorProto.FLOAT:
                raise ValueError("可變張量必須是 FP32。")
            a = nh.to_array(t)
            if not np.isfinite(a).all():
                raise ValueError(f"張量 {t.name} 含非有限數值。")
            if t.name.endswith(".running_var") and np.any(a < 0):
                raise ValueError("不允許負的批次正規化變異數。")
            add(b"parameter")
            add(json.dumps([t.name, t.data_type, list(t.dims)]).encode())
        else:
            add(b"constant")
            add(t.SerializeToString(deterministic=True))
    return h.hexdigest()
