"""WIDER train-only loader and augmentation for conventional source pretraining."""

from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

import cv2
import numpy as np
import torch

if __package__:
    from .targets import match
else:
    from targets import match

cv2.setNumThreads(1)


def load(archive, labels, emit, edge=768):
    """A read-only resized RGB cache in local scratch space, no training image uploads."""
    n = len(labels["fit"])
    records = {**labels["fit"], **labels["monitor"]}
    if n + len(labels["monitor"]) != len(records):
        raise ValueError("Overlapping training and monitor frames")
    buf = np.memmap(
        "training.dat", mode="w+", dtype="u1", shape=(len(records), edge, edge, 3)
    )
    images = []

    def convert(blob):
        im = cv2.imdecode(np.frombuffer(blob, "u1"), cv2.IMREAD_COLOR)
        h, w = im.shape[:2]
        s = edge / max(h, w)
        wh = (round(w * s), round(h * s))
        y = cv2.resize(
            im, wh, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
        )
        return cv2.cvtColor(y, cv2.COLOR_BGR2RGB), np.asarray(
            [wh[0] / w, wh[1] / h] * 2, "f"
        )

    names = list(records)
    with ThreadPoolExecutor(4) as pool, ZipFile(archive) as z:
        for i in range(0, len(names), 32):
            futures = [
                pool.submit(convert, z.read("WIDER_train/images/" + k))
                for k in names[i : i + 32]
            ]
            for j, f in enumerate(futures, i):
                a, g = f.result()
                view = buf[j, : a.shape[0], : a.shape[1]]
                view[:] = a
                boxes = np.asarray(records[names[j]], "f").reshape(-1, 4)
                boxes[:, 2:] += boxes[:, :2]
                images.append((view, boxes * g))
            if i % 2048 == 0:
                emit("decode", i=i, n=len(names))
    buf.flush()
    return images, n


def paste(canvas, entry, tile, rng, factor, jitter):
    """Resize on pixel edges, clip to canvas or training-only mosaic quadrant."""
    x, y, w, h = tile
    im, boxes = entry
    H, W = im.shape[:2]
    s = factor / max(H, W)
    dw, dh = max(1, round(W * s)), max(1, round(H * s))
    if rng is None:
        xx, yy = (w - dw) // 2, (h - dh) // 2
    else:
        xx = round(
            (w - dw) * rng.uniform(0.05, 0.95) + w * rng.uniform(-jitter, jitter)
        )
        yy = round(
            (h - dh) * rng.uniform(0.05, 0.95) + h * rng.uniform(-jitter, jitter)
        )
    x0, y0 = max(xx, 0), max(yy, 0)
    x1, y1 = min(xx + dw, w), min(yy + dh, h)
    if x1 <= x0 or y1 <= y0:
        return np.empty((0, 4), "f")
    patch = cv2.resize(im, (dw, dh), interpolation=cv2.INTER_LINEAR)
    canvas[y + y0 : y + y1, x + x0 : x + x1] = patch[
        y0 - yy : y1 - yy, x0 - xx : x1 - xx
    ]
    a = boxes * np.asarray([dw / W, dh / H] * 2, "f") + np.asarray([xx, yy] * 2, "f")
    wh = (a[:, 2:] - a[:, :2]).prod(1)
    a = np.clip(a, 0, np.asarray([w, h] * 2, "f"))
    size = a[:, 2:] - a[:, :2]
    valid = (size.min(1) > 1.45) & (size.prod(1) > 0.45 * wh)
    return a[valid] + np.array([x, y] * 2, "f")


def render(images, n, idx, rng, progress, canvas):
    canvas.fill(114)
    if rng is None:
        return paste(canvas, images[idx], (0, 0, 640, 640), None, 640, 0)
    cool = np.clip((1 - progress) * 6.0, 0.0, 1.0)
    if rng.random() < 0.60 * cool:
        a, b = rng.integers(175, 466, 2).tolist()
        tiles = [
            (0, 0, a, b),
            (a, 0, 640 - a, b),
            (0, b, a, 640 - b),
            (a, b, 640 - a, 640 - b),
        ]
        ids = [idx, *rng.integers(0, n, 3)]
        rng.shuffle(ids)
        boxes = np.concatenate(
            [
                paste(canvas, images[i], t, rng, round(rng.uniform(384, 812)), 0.04)
                for i, t in zip(ids, tiles, strict=True)
            ]
        )
    else:
        fac = (
            rng.uniform(0.78 - 0.18 * cool, 1.12 + 0.68 * cool)
            if rng.random() > 0.1
            else 1.0
        )
        boxes = paste(
            canvas,
            images[idx],
            (0, 0, 640, 640),
            rng,
            round(640 * fac),
            0.025 + 0.075 * cool,
        )
    if rng.random() < 0.5:
        cv2.flip(canvas, 1, canvas)
        boxes[:, [0, 2]] = 640 - boxes[:, [2, 0]]
    if rng.random() < 0.04 * cool:
        cv2.GaussianBlur(canvas, (3, 3), 0.75, canvas)
    if rng.random() < 0.05:
        cv2.cvtColor(
            cv2.cvtColor(canvas, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB, canvas
        )
    return boxes


def batch(images, n, ids, seed, progress):
    rng = np.random.default_rng(seed) if seed is not None else None
    buf = np.empty((len(ids), 640, 640, 3), "u1")
    boxes = [
        render(images, n, i, rng, progress, x) for i, x in zip(ids, buf, strict=True)
    ]
    z = torch.from_numpy(buf)
    if seed is None:
        return z, boxes
    return z, match(boxes)


def prepare(z, device, augmented):
    x = z.to(device, non_blocking=True).permute(0, 3, 1, 2).float().mul_(1 / 255.0)
    if augmented:
        g = x.new_empty(len(x), 1, 1, 1).uniform_(0.68, 1.32)
        c = x.new_empty(len(x), 3, 1, 1).uniform_(0.9, 1.1)
        bias = x.new_empty(len(x), 1, 1, 1).uniform_(-0.06, 0.06)
        x.mul_(c * g).add_(bias).clamp_(0.0, 1.0)
    return x.contiguous(memory_format=torch.channels_last)
