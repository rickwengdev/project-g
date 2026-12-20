"""640 single pass on WIDER-train development only, no access to held-out images."""

import argparse
import json
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from dataset import decode
from engine import cv2, letterbox
from experiments.direction.metrics import PROXIES, external_sample
from experiments.frontier.collect import priors
from experiments.frontier.runtime import Session
from experiments.l4.common import finish
from experiments.l4.distance import _sparse
from experiments.l4.evaluate import measure
from experiments.robust.data import sources, truth

from .audit import DATA, OUT, digest

CANDIDATES = (
    "yv2",
    "y7tiny",
    "y7lite",
    "m6n",
    "m6s",
    "d6n",
    "metrM",
    "d10s",
    "d10m",
    "kface",
    "ys10",
    "scrfd10gn",
    "a11n",
    "pose11n",
    "d8n",
    "ys25",
    "ys05",
    "r025",
    "metrS",
    "metrT",
    "d10n",
)
COUNTS = (12800, 3200, 800)
COUNTS_Y7 = (19200, 4800, 1200)
CUMULATIVE = np.cumsum(COUNTS)[:-1]
PRIOR = priors(640)


def input_tensor(key, image):
    is_scrfd = key.startswith("ys") or key in ("scrfd10gn", "metrM")
    frame, r, x, y = letterbox(
        image, 640, 0 if is_scrfd or key == "r025" or key.startswith("metr") else 114
    )
    if is_scrfd:
        blob = cv2.dnn.blobFromImage(frame, 1 / 128, mean=(127.5,) * 3, swapRB=True)
    elif key == "r025":
        blob = cv2.dnn.blobFromImage(frame, mean=(104.0, 117.0, 123.0))
    elif key.startswith("metr"):
        blob = cv2.dnn.blobFromImage(frame)
    else:
        blob = cv2.dnn.blobFromImage(frame, 1 / 255, swapRB=True)
    return blob, r, x, y


def proposals(key, out, r, x, y):
    if any(not np.isfinite(t).all() for t in out):
        raise ValueError("Nonfinite ONNX output")
    if key == "metrM":
        return _sparse(out, r, x, y)[:, :6]
    if key.startswith("ys"):
        loc, conf, _ = out
        assert loc.shape == (1, 16800, 4) and conf.shape == (1, 16800, 1)
        return _sparse(
            [*np.split(conf[0], CUMULATIVE), *np.split(loc[0], CUMULATIVE)], r, x, y
        )[:, :6]
    if key == "scrfd10gn":
        # In this particular export the stride multiplication is already in the graph.
        scores = list(out[1::3])
        if min(p.min() for p in scores) < 0 or max(p.max() for p in scores) > 1:
            raise ValueError("Expected probability scores")
        return _sparse([*scores, *[out[3 * i] / (8 << i) for i in range(3)]], r, x, y)[
            :, :6
        ]
    if key in ("yv2", "y7tiny", "y7lite"):
        det = out[0][0]
        counts = (76800, 19200, 4800) if key == "yv2" else COUNTS_Y7
        if det.shape[0] != sum(counts) or det.shape[1] not in (6, 21):
            raise ValueError("Unexpected decoded output")
        score = det[:, 4] * det[:, 5]
        ids = np.flatnonzero(score > 0.05)
        levels = np.searchsorted(np.cumsum(counts)[:-1], ids, side="right")
        a = np.column_stack((det[ids, :4], score[ids], levels)).astype("f")
        a[:, :2] -= 0.5 * a[:, 2:4]
    elif key.startswith("m6"):
        det = out[0][0]
        if det.shape != (8400, 16) or not np.all(det[:, 14] == 1):
            raise ValueError("Unexpected Meituan YOLOv6 export")
        ids = np.flatnonzero(det[:, 15] > 0.05)
        a = np.column_stack(
            [
                det[ids, :4],
                det[ids, 15],
                np.searchsorted([6400, 8000], ids, side="right"),
            ]
        ).astype("f")
        a[:, :2] -= 0.5 * a[:, 2:4]
    elif key.startswith("d10"):
        det = out[0][0]
        assert det.shape == (300, 6) and np.all(det[:, 5] == 0)
        a = det[det[:, 4] > 0.05].copy()
        a[:, 2:4] -= a[:, :2]
        a[:, 5] = -1
    elif key == "r025":
        loc, s, _ = out
        assert loc.shape == (1, 16800, 4) and s.shape == (1, 16800, 2)
        if s.min() < 0 or s.max() > 1:
            raise ValueError("Expected softmax")
        ids = np.flatnonzero(s[0, :, 1] > 0.05)
        p = PRIOR[ids]
        b = loc[0, ids]
        wh = p[:, 2:] * np.exp(0.2 * b[:, 2:])
        xy = p[:, :2] + 0.1 * b[:, :2] * p[:, 2:] - 0.5 * wh
        a = np.column_stack(
            [xy, wh, s[0, ids, 1], np.searchsorted(CUMULATIVE, ids, side="right")]
        ).astype("f")
    elif key.startswith("metr"):
        parts = []
        for i, step in enumerate((8, 16, 32)):
            width = 640 // step
            score = np.sqrt(np.clip(out[i].ravel() * out[i + 3].ravel(), 0, 1))
            ids = np.flatnonzero(score > 0.05)
            gy, gx = np.divmod(ids, width)
            reg = out[i + 6][0, ids]
            wh = np.exp(reg[:, 2:]) * step
            center = (reg[:, :2] + np.column_stack([gx, gy])) * step
            parts.append(
                np.column_stack(
                    [center - wh * 0.5, wh, score[ids], np.full(len(ids), i)]
                )
            )
        a = np.vstack(parts).astype("f")
    else:
        if out[0].shape not in ((1, 5, 8400), (1, 20, 8400)):
            raise ValueError(out[0].shape)
        ids = np.flatnonzero(out[0][0, 4] > 0.05)
        a = np.column_stack(
            [out[0][0, :5].T[ids], np.searchsorted([6400, 8000], ids, side="right")]
        ).astype("f")
        a[:, :2] -= 0.5 * a[:, 2:4]
    a[:, :2] -= (x, y)
    a[:, :4] /= r
    return a


def detector(key, coreml=True):
    if key not in CANDIDATES:
        raise ValueError(key)
    item = json.loads((OUT / "inventory.json").read_text())[key]
    path = DATA / (key + ".onnx")
    if (
        digest(path) != item["info"]["sha256"]
        or item["status"] == "shared_conv_kernels"
        or item["mac"]["conv_mac"] > 30000000000
    ):
        raise ValueError("Excluded candidate " + key)
    if key.startswith("m6"):
        from .six import session

        net = session(key, coreml)
    else:
        net = Session(key, 640, coreml, file=path)

    def run(image):
        blob, r, x, y = input_tensor(key, image)
        return finish(proposals(key, net.run(blob), r, x, y))[:, :5]

    return run


def test(key, n, coreml):
    g = truth("wider", "dev")
    archive, items = sources("wider", "dev")
    if n > len(g) or n < 1:
        raise ValueError(n)
    keys = list(items)[:n]
    gt = {k: g[k] for k in keys}
    path = DATA / (key + ".onnx")
    t = perf_counter()
    net = detector(key, coreml)
    pred = {}
    with ZipFile(archive) as z:
        for name in keys:
            pred[name] = net(decode(z.read(items[name])))
    elapsed = perf_counter() - t
    scores = external_sample(pred, gt, {k: 0 for k in gt}, np.ones((40, 1)))[0]
    check = measure(pred, gt)[0]
    np.testing.assert_allclose(scores[0], check, atol=1e-9, rtol=0)
    ap75 = measure(pred, gt, cut=0.75)[0]
    trial = {
        "checkpoint": key,
        "images": n,
        "protocol": "WIDER train dev, height proxies in original pixels, first n images, 640x640, cutoff .05, NMS=.4",
        "sha256": digest(path),
        "backend": "coreml" if coreml else "cpu",
        "AP50": dict(zip(PROXIES, scores.tolist(), strict=True)),
        "AP75": float(ap75),
        "seconds": elapsed,
    }
    stem = f"{key}_{n}_{trial['backend']}"
    np.savez(DATA / (stem + ".npz"), **pred)
    (OUT / (stem + ".json")).write_text(json.dumps(trial, indent=2) + "\n")
    print(
        key,
        n,
        np.round(scores * 100, 3),
        round(ap75 * 100, 3),
        round(elapsed, 2),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", choices=CANDIDATES)
    p.add_argument("--coreml", action="store_true")
    p.add_argument("--n", type=int, default=128)
    args = p.parse_args()
    for k in args.models:
        try:
            test(k, args.n, args.coreml)
        except (ValueError, AssertionError, RuntimeError) as e:
            print("FAIL", k, type(e).__name__, str(e)[:132], flush=True)
