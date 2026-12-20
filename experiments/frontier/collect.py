"""Reproducible frozen-model face detection. All coordinates are in original image pixels."""

from time import perf_counter
from zipfile import ZipFile

import numpy as np

from dataset import decode
from engine import DATA, cv2, letterbox
from native import decode_level
from silicon import indexed_nms
from wider import ground_truth

from .assets import LOCAL
from .runtime import Session

LOW = 0.05
TOP = 750


def priors(size):
    chunks = []
    for step, scales in ((8, (16, 32)), (16, (64, 128)), (32, (256, 512))):
        yy, xx = np.indices((size // step,) * 2)
        centroids = np.column_stack((xx.ravel(), yy.ravel())).astype("f")
        centers = np.repeat((centroids + 0.5) * step, 2, axis=0)
        sides = np.tile(scales, len(centroids)).astype("f")
        chunks.append(np.column_stack((centers, sides, sides)))
    return np.vstack(chunks)


class Detector:
    def __init__(self, model, size=640, accelerate=True, *, file=None):
        self.name, self.size = model, size
        if model == "retina50":
            self.anchors = priors(size)
        self.net = Session(model, size, accelerate, file=file)

    def __call__(self, image):
        canvas, r, x, y = letterbox(image, self.size)
        if self.name == "retina50":
            offsets, scores, kps = self.net.run(
                cv2.dnn.blobFromImage(canvas, mean=(104.0, 117.0, 123.0))
            )
            ids = scores[0, :, 1] > LOW
            pri = self.anchors[ids]
            l = offsets[0, ids]
            center = pri[:, :2] + 0.1 * l[:, :2] * pri[:, 2:]
            wh = pri[:, 2:] * np.exp(0.2 * l[:, 2:])
            pts = pri[:, None, :2] + kps[0, ids].reshape(-1, 5, 2) * 0.1 * pri[:, None, 2:]
            rows = np.column_stack((center - wh * 0.5, wh, pts.reshape(-1, 10), scores[0, ids, 1]))
        else:
            out = self.net.run(cv2.dnn.blobFromImage(canvas, 1 / 128, mean=(127.5,) * 3, swapRB=True))
            if self.name == "scrfd34plain":
                # The six-output checkpoint has no landmark head. Only boxes
                # and scores enter this benchmark. Never use it for alignment.
                if len(out) != 6:
                    raise ValueError("Expected three score and three box tensors")
                out.extend(np.zeros((p.size, 10), "f") for p in out[:3])
            levels = [
                decode_level(
                    out[i].reshape(-1, 1),
                    out[i + 3].reshape(-1, 4),
                    out[i + 6].reshape(-1, 10),
                    s,
                    self.size,
                    LOW,
                )
                for i, s in enumerate((8, 16, 32))
            ]
            rows = np.vstack([a for a in levels if a is not None] + [np.empty((0, 15), "f")])
        if len(rows) > 5000:
            rows = rows[np.argsort(-rows[:, -1], kind="stable")[:5000]]
        rows = indexed_nms(rows, self.size)[:TOP]
        rows[:, [0, 4, 6, 8, 10, 12]] -= x
        rows[:, [1, 5, 7, 9, 11, 13]] -= y
        rows[:, :14] /= r
        if self.name == "scrfd34plain":
            rows[:, 4:14] = 0
        return rows


def collect(key):
    model, size = key.split("_")
    size = int(size)
    dest = LOCAL / f"{key}.npz"
    names = list(ground_truth())
    if dest.is_file():
        with np.load(dest) as f:
            if f.files == names:
                return
        raise RuntimeError("Mismatched WIDER cache")
    net = Detector(model, size)
    data = {}
    start = perf_counter()
    with ZipFile(DATA / "val.zip") as z:
        for i, name in enumerate(names):
            img = decode(z.read("WIDER_val/images/" + name))
            rows = net(img)
            if not np.isfinite(rows).all():
                raise ValueError(name)
            data[name] = rows[:, [0, 1, 2, 3, -1]].copy()
            if i % 400 == 0:
                print(key, i, round(perf_counter() - start, 2), rows.shape, rows[:1, -1], flush=True)
    tmp = dest.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez(f, **data)
    tmp.replace(dest)
    print("done", key, len(data), round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        collect(name)
