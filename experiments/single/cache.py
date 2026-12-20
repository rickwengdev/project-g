"""Stream raw, pre-NMS head cells. Recovery is chunked and source-checked."""

import json
import time
from zipfile import ZipFile

import numpy as np

from dataset import decode
from engine import cv2, letterbox
from experiments.frontier.assets import SPEC, get
from experiments.frontier.runtime import Session

from .dataset import LOCAL, NAME, OUT, TRAIN, VAL, names

CHUNK = 64
CELLS = 8400
# Training cache only. Dev and validation preserve all 16,800 scores and boxes.
MIN_TRAIN = 0.025


def tensor(img):
    canvas, ratio, x, y = letterbox(img, 640)
    return cv2.dnn.blobFromImage(canvas, 1 / 128, mean=(127.5,) * 3, swapRB=True), (ratio, x, y)


def flatten(outputs):
    if len(outputs) == 6:
        # Six-output checkpoints contribute no landmark features. Pad the
        # training table only. The exported graph still has six outputs.
        outputs = [*outputs, *(np.zeros((p.size, 10), np.float32) for p in outputs[:3])]
    if len(outputs) != 9:
        raise ValueError("Expected a six- or nine-output SCRFD model")
    return np.concatenate(
        [
            np.concatenate(
                [outputs[i + 3 * j].reshape(-1, width) for j, width in enumerate((2, 8, 20))], axis=1
            )
            for i in range(3)
        ],
        axis=0,
    )


def partition(key, part):
    items = names(part)
    if key == "scrfd34plain" and part == "fit":
        return items[:1024]
    return items


def manifest(key, part):
    manifest = json.loads((OUT / "splits.json").read_text())
    if key == "scrfd34plain" and part == "fit":
        return f"{SPEC[key]['sha256']}/{manifest[part]['sha256']}/first1024/{MIN_TRAIN}/640/v1"
    return f"{SPEC[key]['sha256']}/{manifest[part]['sha256']}/{MIN_TRAIN}/640/v1"


def folder(key, part):
    return LOCAL / key / part


def collect(key, parts=("fit", "dev", "val")):
    get(key)
    net = Session(key, 640, True)
    for part in parts:
        target = folder(key, part)
        target.mkdir(parents=True, exist_ok=True)
        keys = partition(key, part)
        fingerprint = manifest(key, part)
        start = time.monotonic()
        with ZipFile(VAL if part == "val" else TRAIN) as z:
            for i in range(0, len(keys), CHUNK):
                dest = target / f"{i:05}.npz"
                if dest.exists():
                    with np.load(dest) as f:
                        if f["source"].item() != fingerprint:
                            raise ValueError("Stale cache")
                    continue
                roi = []
                cells = []
                offsets = [0]
                indices = []
                for name in keys[i : i + CHUNK]:
                    im = decode(z.read(NAME[part] + "/images/" + name))
                    x, params = tensor(im)
                    raw = flatten(net.run(x))
                    if raw.shape != (CELLS, 30) or not np.isfinite(raw).all():
                        raise ValueError(name)
                    if part == "fit":
                        ids = np.flatnonzero(raw[:, :2].max(1) > MIN_TRAIN)
                        raw = raw[ids]
                        indices.append(ids.astype(np.int16))
                    roi.append(params)
                    cells.append(raw)
                    offsets.append(offsets[-1] + len(raw))
                tmp = dest.with_suffix(".partial")
                with tmp.open("wb") as file:
                    np.savez(
                        file,
                        source=fingerprint,
                        roi=roi,
                        offsets=offsets,
                        cells=np.concatenate(cells),
                        indices=np.concatenate(indices) if indices else np.array([], np.int16),
                    )
                tmp.replace(dest)
                if i % 256 == 0:
                    print(key, part, i + len(roi), round(time.monotonic() - start, 2), flush=True)
        print("done", key, part, len(keys), round(time.monotonic() - start, 2), flush=True)


def chunks(key, part):
    keys = partition(key, part)
    wanted = manifest(key, part)
    for i in range(0, len(keys), CHUNK):
        with np.load(folder(key, part) / f"{i:05}.npz") as f:
            if f["source"].item() != wanted:
                raise ValueError("Stale cache")
            yield keys[i : i + CHUNK], f["roi"], f["offsets"], f["cells"], f["indices"]


if __name__ == "__main__":
    import sys

    for key in sys.argv[1:]:
        collect(key)
