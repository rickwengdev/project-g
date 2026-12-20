"""Single-pass 640x640 YOLO11s and YOLO12s runners with immutable upstream assets."""

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from experiments.direction.rivals import Rival
from experiments.frontier.runtime import Session

PROJECT = Path(__file__).resolve().parents[3]
ROOT = PROJECT / "data/budget/other"
OUT = PROJECT / "reports/budget/other"

UPSTREAM = {
    "yolo11s": (
        "https://huggingface.co/mobilint/YOLO11s-face/resolve/54bf8091c878b9e56c3c88bca8c7af9ae0ae1095/yolo11s-face.onnx",
        "f32d722e99d818c35d04a650a27f98e7f42a7010290542eb263fd79ae4bb148e",
        "model.model.23",
    ),
    "yolo12s": (
        "https://huggingface.co/mobilint/YOLO12s-face/resolve/07438ef88052879caf9f454666825cae3524c7c7/yolo12s-face.onnx",
        "eda67a31b399d663edb490f107ff72927ea56c8af263bccd6c9a432cc3d88b4e",
        "model.model.21",
    ),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source(name):
    url, expected, _ = UPSTREAM[name]
    ROOT.mkdir(parents=True, exist_ok=True)
    dest = ROOT / f"{name}.onnx"
    if not dest.exists():
        tmp = dest.with_suffix(".partial")
        subprocess.run(
            ["curl", "--max-time", "180", "--retry", "2", "-fsSL", url, "-o", str(tmp)], check=True
        )
        if digest(tmp) != expected:
            raise ValueError("Mismatched upstream file")
        tmp.replace(dest)
    if digest(dest) != expected:
        raise ValueError("Wrong source checksum")
    return dest


def checked(path):
    model = onnx.load(path, load_external_data=False)
    graph = model.graph
    if any(n.domain or n.op_type in ("If", "Loop", "Scan") for n in graph.node) or model.functions:
        raise ValueError("Unexpected operators")
    if any(x.data_location == onnx.TensorProto.EXTERNAL for x in graph.initializer):
        raise ValueError("External data forbidden")
    onnx.checker.check_model(model)
    return model


def heads(name):
    return [f"{UPSTREAM[name][2]}.cv2.{level}.2.bias" for level in range(3)]


def budget(path):
    """Measure actual tensor dimensions on an instrumented, disposable graph."""
    m = checked(path)
    nodes = [n for n in m.graph.node if n.op_type in {"Conv", "MatMul"}]
    shapes = []
    for i, node in enumerate(nodes):
        for j, x in enumerate((node.input[1], node.output[0])):
            label = f"budget_{i}_{j}"
            m.graph.node.append(onnx.helper.make_node("Shape", [x], [label]))
            m.graph.output.append(
                onnx.helper.make_tensor_value_info(label, onnx.TensorProto.INT64, [None])
            )
            shapes.append(label)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    s = ort.InferenceSession(m.SerializeToString(), options, providers=["CPUExecutionProvider"])
    dims = s.run(shapes, {s.get_inputs()[0].name: np.zeros((1, 3, 640, 640), "f")})
    result = {"sha256": digest(path), "conv_mac": 0, "matmul_mac": 0, "conv": 0, "matmul": 0}
    for node, w, y in zip(nodes, dims[::2], dims[1::2], strict=True):
        op = node.op_type.lower()
        result[op] += 1
        result[op + "_mac"] += int(w.prod() * y[0] * y[2:].prod() if op == "conv" else y.prod() * w[-2])
    result["total_mac"] = result["conv_mac"] + result["matmul_mac"]
    if result["total_mac"] > 24_000_000_000:
        raise ValueError("Budget exceeded")
    return result


class Detector(Rival):
    """Accept BGR uint8 HWC. Return Nx15 top-left xywh, ten zero columns, probability."""

    def __init__(self, coreml=True, *, model="candidate"):
        if model == "candidate":
            file = ROOT / "candidate.onnx"
            if digest(file) != json.loads((OUT / "frozen.json").read_text())["budget"]["sha256"]:
                raise ValueError("Unverified candidate")
        else:
            file = source(model)
        self.net = Session(model, 640, coreml, file=file)
