"""Keep strong external inference isolated from tuning. Single crops, no remote calls."""

from time import perf_counter

import numpy as np

from dataset import decode, images
from engine import cv2, letterbox

from .assets import LOCAL
from .face_cache import atomic_save, crop_face
from .runtime import Session


class ArcEncoder:
    def __init__(self, name, coreml=False):
        self.net = Session(name, 112, coreml)

    def __call__(self, crop):
        return self.net.run(cv2.dnn.blobFromImage(crop, 1 / 127.5, mean=(127.5,) * 3, swapRB=True))[0][0]


class FaceAge:
    def __init__(self, coreml=False):
        self.net = Session("mivolo", 384, coreml)
        self.mean = np.float32([0.485, 0.456, 0.406])[:, None, None]
        self.std = np.float32([0.229, 0.224, 0.225])[:, None, None]
        self.empty = -self.mean / self.std

    def __call__(self, crop):
        face = letterbox(crop, 384)[0]
        pix = face[:, :, ::-1].transpose(2, 0, 1).astype("f") / 255
        stack = np.empty((1, 6, 384, 384), "f")
        stack[0, :3] = (pix - self.mean) / self.std
        stack[0, 3:] = self.empty
        return float(self.net.run(stack)[0].item())


def identity(dataset, name, both):
    dest = dataset + "_" + name + ".npz"
    model = ArcEncoder(name, True)
    with np.load(LOCAL / (dataset + "_aligned.npz")) as f:
        photos, ix, valid = f["images"], f["ix"], f["valid"]
    orig = np.zeros((len(ix), 512), "f")
    flip = np.zeros_like(orig)
    start = perf_counter()
    for i in np.flatnonzero(valid):
        orig[i] = model(photos[i])
        if both:
            flip[i] = (orig[i] + model(cv2.flip(photos[i], 1))) * 0.5
        if i % 500 == 0:
            print(dataset, name, i, round(perf_counter() - start, 1), flush=True)
    if not np.isfinite(orig).all() or not np.isfinite(flip).all():
        raise ValueError(name)
    extra = {"flip": flip} if both else {}
    atomic_save(dest, ix=ix, raw=orig, valid=valid, **extra)
    print("done", dataset, name, len(ix), flush=True)


def estimate():
    model = FaceAge(True)
    with np.load(LOCAL / "age_boxes.npz") as f:
        indices, boxes, valid = f["ix"], f["boxes"], f["valid"]
    ix = {v: k for k, v in enumerate(indices)}
    predictions = np.full(len(ix), np.nan)
    start = perf_counter()
    for j, (_, _, raw) in enumerate(images()):
        if j not in ix:
            continue
        k = ix[j]
        if not valid[k]:
            continue
        img = decode(raw)
        crop = crop_face(img, boxes[k])
        predictions[k] = model(crop)
        if k % 250 == 0:
            print("age", k, round(perf_counter() - start, 1), flush=True)
    if not np.isfinite(predictions[valid]).all():
        raise ValueError("MiVOLO nonfinite")
    atomic_save("age_mivolo.npz", ix=indices, age=predictions, valid=valid)
    print("done MiVOLO", len(indices), flush=True)


if __name__ == "__main__":
    import sys

    for key in sys.argv[1:]:
        if key == "mivolo":
            estimate()
        else:
            dataset, model = key.split("_")
            identity(dataset, model, dataset == "age")
