"""Native Apple Silicon inference for close-range recognition."""

from engine import MODELS, aligned, cv2, nms, np
from model import Heads
from native import NativeEncoder, NativeSCRFD, lib, proposals
from portrait import PortraitHeads


class CloseDetector:
    def __init__(self):
        self.net = NativeSCRFD()

    def __call__(self, image):
        rows = nms(proposals(self.net, image, 256, 0.4), 0.4)
        if not len(rows):
            rows = nms(proposals(self.net, image, 160, 0.4), 0.4)
        return rows


class SymmetricEncoder(NativeEncoder):
    def __call__(self, image, face):
        crop = aligned(image, face)
        v, z = self.encode(crop)
        mv, mz = self.encode(cv2.flip(crop, 1))
        return (v + mv) * 0.5, (z + mz) * 0.5


class SiliconHeads(PortraitHeads):
    def __init__(self):
        Heads.__init__(self, MODELS / "project_g_silicon.npz")


# Constrain work per frame across aspect ratios. Round each dimension to a
# feature-pyramid stride and cap the long dimension on extreme panoramas.
def canvas_size(shape):
    h, w = shape[:2]
    ratio = min((665600 / (h * w)) ** 0.5, 1440 / max(h, w))
    return max(32, round(max(h, w) * ratio / 32) * 32)


class WideDetector:
    def __init__(self):
        self.net = NativeSCRFD()
        with np.load(MODELS / "wide.npz") as f:
            self.box = f["box"]
            self.scorer = f["scorer"]
            self.threshold = float(f["threshold"])

    def __call__(self, image):
        r = raw_boxes(self.net, image)
        result = refine(r, self.box, self.scorer)
        return result[result[:, -1] >= self.threshold]


def indexed_nms(rows, edge):
    if len(rows) > 200000:
        raise ValueError("Excessive proposal count")
    if len(rows) < 48:
        return nms(rows, 0.05)
    rows = np.ascontiguousarray(rows, dtype=np.float32)
    if rows.ndim != 2 or rows.shape[1] != 15 or edge <= 0 or not np.isfinite(rows).all():
        raise ValueError("Expected finite xywh, landmarks and score")
    keep = np.empty(len(rows), np.int32)
    count = lib().g_nms(rows.ctypes.data, len(rows), edge, keep.ctypes.data)
    return rows[keep[:count]]


def raw_boxes(net, image):
    rows = proposals(net, image, canvas_size(image.shape), 0.05)
    return indexed_nms(rows, max(image.shape[:2]))


def attributes(r):
    xy = r[:, :2]
    wh = r[:, 2:4].clip(1)
    kp = (r[:, 4:14].reshape(-1, 5, 2) - xy[:, None, :]) / wh[:, None, :]
    ar = np.log(wh[:, 0] / wh[:, 1])
    conf = r[:, -1].clip(1e-6, 1 - 1e-6)
    length = np.log(wh).mean(axis=1)
    centers = xy + wh * 0.5
    # Count spatial support from similarly sized neighboring faces, for
    # example in a line of spectators. Bound the workspace for very dense frames.
    area = wh.prod(axis=1)
    arrays = [np.ascontiguousarray(a, np.float32) for a in (centers, length, area, conf)]
    support = np.empty((len(r), 2), np.float32)
    lib().g_neighbors(*(a.ctypes.data for a in arrays), len(r), support.ctypes.data)
    mass, top = np.log1p(support[:, 0]), support[:, 1]
    peak = np.full_like(conf, np.log1p(np.sum(conf > 0.5)))
    return np.column_stack(
        (
            np.ones_like(ar),
            conf,
            np.log(conf / (1 - conf)),
            ar,
            length,
            ar * ar,
            length * length,
            conf * length,
            kp.reshape(-1, 10),
            mass,
            top,
            peak,
            mass * length,
            top * length,
            top * mass,
            mass * conf,
            top * conf,
        )
    )


def refine(boxes, box, scorer):
    if not len(boxes):
        return boxes
    feat = attributes(boxes)
    rows = boxes.copy()
    rows[:, :4] += (feat[:, :18] @ box).clip(-0.25, 0.25) * np.tile(rows[:, 2:4], 2)
    rows[:, -1] = 1 / (1 + np.exp(-np.clip(feat @ scorer, -60, 60)))
    return rows[np.argsort(-rows[:, -1])]
