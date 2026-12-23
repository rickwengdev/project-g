"""CPU inference. Images are uint8 BGR; detections use xywh, 5 points, score."""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
MODELS, DATA, REPORTS = [ROOT / name for name in ("models", "data", "reports")]
cv2.setNumThreads(1)
ort.disable_telemetry_events()
TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)
CENTERED = TEMPLATE - TEMPLATE.mean(0)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def aligned(image, face):
    # Least-squares similarity transform with all five landmarks.
    pts = face[4:14].reshape(5, 2)
    center = pts.mean(0)
    p = pts - center
    denom = max(float((p * p).sum()), 1e-6)
    a = (p * CENTERED).sum() / denom
    b = (p[:, 0] @ CENTERED[:, 1] - p[:, 1] @ CENTERED[:, 0]) / denom
    rotation = np.array([[a, -b], [b, a]])
    mat = np.column_stack((rotation, TEMPLATE.mean(0) - rotation @ center))
    return cv2.warpAffine(image, mat, (112, 112))


def age_crop(image, face):
    x, y, w, h = face[:4]
    scale = 96 / (1.5 * max(w, h))
    mat = np.array([[scale, 0, 48 - (x + w / 2) * scale], [0, scale, 48 - (y + h / 2) * scale]])
    return cv2.warpAffine(image, mat, (96, 96))


def cv_path(path):
    # OpenCV on Windows may fail to open absolute paths containing CJK names.
    import os
    try:
        return os.path.relpath(path)
    except ValueError:
        return str(path)


class Net:
    def __init__(self, filename):
        opt = ort.SessionOptions()
        opt.inter_op_num_threads = opt.intra_op_num_threads = 1
        opt.log_severity_level = 3
        self.net = ort.InferenceSession(str(MODELS / filename), opt, providers=["CPUExecutionProvider"])
        self.key = self.net.get_inputs()[0].name

    def run(self, blob):
        return self.net.run(None, {self.key: blob})


def letterbox(image, size, fill=0):
    h, w = image.shape[:2]
    ratio = size / max(h, w)
    nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
    x, y = (size - nw) // 2, (size - nh) // 2
    canvas = cv2.copyMakeBorder(
        cv2.resize(image, (nw, nh)),
        y,
        size - nh - y,
        x,
        size - nw - x,
        cv2.BORDER_CONSTANT,
        value=(fill,) * 3,
    )
    return canvas, ratio, x, y


def nms(rows, threshold):
    if not len(rows):
        return np.empty((0, 15), np.float32)
    ids = cv2.dnn.NMSBoxes(rows[:, :4].tolist(), rows[:, -1].tolist(), threshold, 0.4)
    return rows[np.asarray(ids, dtype=int).ravel()]


class Detector:
    def __init__(self, name="int8", size=320, threshold=0.45):
        if size % 32 or size < 64 or name not in ("scrfd", "int8", "yunet", "yolo"):
            raise ValueError((name, size))
        self.name, self.size, self.threshold = name, size, threshold
        if name == "yunet":
            self.net = cv2.FaceDetectorYN.create(
                cv_path(MODELS / "yunet.onnx"), "", (size, size), threshold, 0.4, 5000
            )
        elif name == "yolo":
            if size != 640:
                raise ValueError("YOLOFace 8n requires 640 x 640")
            self.net = Net("yoloface_8n.onnx")
        else:
            self.net = Net("det_int8.onnx" if name == "int8" else "det_500m.onnx")
            self.grids = []
            for step in (8, 16, 32):
                n = size // step
                grid = np.indices((n, n), np.float32)[::-1].reshape(2, -1).T
                self.grids.append(np.repeat(grid, 2, axis=0) * step)

    def _scrfd(self, canvas):
        blob = cv2.dnn.blobFromImage(canvas, 1 / 128, mean=(127.5,) * 3, swapRB=True)
        out = self.net.run(blob)
        rows = []
        for j, step in enumerate((8, 16, 32)):
            ids = np.flatnonzero(out[j][:, 0] > self.threshold)
            if not len(ids):
                continue
            grid = self.grids[j][ids]
            dist = out[j + 3][ids] * step
            points = out[j + 6][ids].reshape(-1, 5, 2) * step + grid[:, None, :]
            rows.append(
                np.column_stack(
                    (grid - dist[:, :2], dist[:, :2] + dist[:, 2:], points.reshape(-1, 10), out[j][ids])
                )
            )
        return nms(np.vstack(rows) if rows else [], self.threshold)

    def _yolo(self, canvas):
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True)
        output = self.net.run(blob)[0][0].T
        pred = output[output[:, 4] > self.threshold]
        pred[:, :2] -= pred[:, 2:4] / 2
        kps = pred[:, 5:].reshape(-1, 5, 3)[:, :, :2].reshape(-1, 10)
        return nms(np.column_stack((pred[:, :4], kps, pred[:, 4])), self.threshold)

    def __call__(self, image):
        canvas, ratio, x, y = letterbox(image, self.size, 114 if self.name == "yolo" else 0)
        if self.name == "yunet":
            _, rows = self.net.detect(canvas)
            if rows is None:
                return np.empty((0, 15), np.float32)
        elif self.name == "yolo":
            rows = self._yolo(canvas)
        else:
            rows = self._scrfd(canvas)
        rows[:, :2] -= (x, y)
        rows[:, 4:14] -= (x, y) * 5
        rows[:, :14] /= ratio
        return rows


def primary(rows, shape):
    if not len(rows):
        return None
    delta = rows[:, :2] + rows[:, 2:4] / 2 - np.array(shape[1::-1]) / 2
    return rows[np.argmax(rows[:, 2] * rows[:, 3] - 2 * (delta * delta).sum(1))]


class Encoder:
    def __init__(self):
        self.id_net = Net("w600k_mbf.onnx")
        self.age_net = Net("age_features.onnx")

    def __call__(self, image, face):
        blob = cv2.dnn.blobFromImage(aligned(image, face), 1 / 127.5, mean=(127.5,) * 3, swapRB=True)
        feat = self.id_net.run(blob)[0][0]
        age = self.age_net.run(cv2.dnn.blobFromImage(age_crop(image, face), swapRB=True))
        return feat, age[0][0], float(age[1][0, 0] * 100)


class Crowd:
    """Two passes of the same small detector for scenes containing widely differing face sizes."""

    def __init__(self, threshold=0.36590604):
        self.threshold = threshold
        self.close = Detector(size=320, threshold=threshold)
        self.far = Detector(size=1024, threshold=threshold)

    def __call__(self, image):
        return nms(np.vstack((self.close(image), self.far(image))), self.threshold)
