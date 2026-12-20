"""Independent public YOLO checkpoints with fixed 640 inputs and common postprocessing."""

import json
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import onnx
import onnxruntime as ort
from scipy.special import expit

from dataset import decode
from engine import cv2, letterbox
from experiments.frontier.runtime import Session
from experiments.single.dataset import VAL, names
from silicon import indexed_nms

from .assets import MODELS
from .base import OUT, ROOT, digest

ANCHORS = np.array(
    [[[4, 5], [8, 10], [13, 16]], [[23, 29], [43, 55], [73, 105]], [[146, 217], [231, 300], [335, 433]]],
    np.float32,
)


def file(key):
    p = ROOT / (key + ".onnx")
    if digest(p) != MODELS[key][1]:
        raise ValueError(key)
    return p


def count(key):
    # Read the runtime tensor shapes on a disposable copy. Do not time this graph.
    m = onnx.load(file(key))
    convs = [n for n in m.graph.node if n.op_type == "Conv"]
    shapes = []
    for i, node in enumerate(convs):
        for j, src in enumerate([node.input[1], node.output[0]]):
            output = f"gshape_{i}_{j}"
            m.graph.node.append(onnx.helper.make_node("Shape", [src], [output]))
            m.graph.output.append(
                onnx.helper.make_tensor_value_info(output, onnx.TensorProto.INT64, [4])
            )
            shapes.append(output)
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 1
    s = ort.InferenceSession(m.SerializeToString(), cfg, providers=["CPUExecutionProvider"])
    dims = s.run(shapes, {s.get_inputs()[0].name: np.zeros((1, 3, 640, 640), "f")})
    mac = sum(int(w.prod()) * int(y[2] * y[3]) for w, y in zip(dims[::2], dims[1::2], strict=True))
    return {
        "conv_mac": mac,
        "conv_layers": len(convs),
        "sha256": MODELS[key][1],
        "excludes": "Nonconvolution work including attention, decoding, resize and NMS",
    }


def candidates(out):
    if len(out) == 1:
        if out[0].shape != (1, 5, 8400):
            raise ValueError("Unexpected YOLO11 output")
        rows = out[0][0].T
        return rows[rows[:, 4] > 0.05].copy()
    parts = []
    for level, t in enumerate(out):
        stride = 8 << level
        if t.shape != (1, 3, 640 // stride, 640 // stride, 6):
            raise ValueError("Unexpected YOLOv5 output")
        raw = t[0]
        a, y, x = np.nonzero(raw[:, :, :, 4] > -2.945)
        v = expit(raw[a, y, x])
        scores = v[:, 4] * v[:, 5]
        xy = (2 * v[:, :2] - 0.5 + np.column_stack([x, y])) * stride
        wh = (2 * v[:, 2:4]) ** 2 * ANCHORS[level, a]
        parts.append(np.column_stack([xy, wh, scores])[scores > 0.05])
    return np.vstack(parts).astype("f")


class Rival:
    def __init__(self, key, coreml=True):
        self.net = Session(key, 640, coreml, file=file(key))

    def __call__(self, img):
        canvas, r, x, y = letterbox(img, 640, 114)
        det = candidates(self.net.run(cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True)))
        if not np.isfinite(det).all():
            raise ValueError("Invalid detections")
        if len(det) > 5000:
            det = det[np.argsort(-det[:, 4], kind="stable")[:5000]]
        rows = np.zeros((len(det), 15), "f")
        rows[:, :2] = det[:, :2] - 0.5 * det[:, 2:4]
        rows[:, 2:4] = det[:, 2:4]
        rows[:, -1] = det[:, 4]
        rows = indexed_nms(rows, 640)[:750]
        rows[:, :2] -= (x, y)
        rows[:, :4] /= r
        return rows


def collect(key):
    budget = count(key)
    result = {}
    net = Rival(key)
    start = perf_counter()
    with ZipFile(VAL) as z:
        for i, name in enumerate(names("val")):
            img = decode(z.read("WIDER_val/images/" + name))
            pred = net(img)
            if i == 1:
                cpu = Rival(key, False)(img)
                if (cpu[:, -1] > 0.5).sum() != (pred[:, -1] > 0.5).sum():
                    raise ValueError("Check CoreML decode")
                del cpu
            result[name] = pred[:, [0, 1, 2, 3, -1]].copy()
            if i % 512 == 0:
                print(key, i, round(perf_counter() - start, 1), flush=True)
    np.savez(ROOT / (key + "_val.npz"), **result)
    (OUT / (key + ".json")).write_text(json.dumps(budget, indent=2) + "\n")
    print(key, "finished", budget, flush=True)


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        collect(name)
