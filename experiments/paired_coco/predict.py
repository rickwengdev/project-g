"""Hash-bound, resumable local detection. No label reads during inference."""

from __future__ import annotations

import gc
import hashlib
import subprocess
import sys
import time
from functools import lru_cache
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.special import expit, softmax

from . import dataset, runtime
from .protocol import COCO_IDS, DATA, LOCK, REPORT, digest, read, seal, verify

PRED = DATA / "predictions"
PINS = REPORT / "inference_lock.json"
IDS = np.array(COCO_IDS, dtype=int)


def identity():
    return {
        "design": digest(LOCK),
        "panels": digest(dataset.AUDIT),
        "implementation": digest(__file__),
        "cv": cv2.__version__,
        "scipy": __import__("scipy").__version__,
        "runtime": runtime.ort.__version__,
        "numpy": np.__version__,
    }


def validate():
    if read(PINS) != identity():
        raise ValueError("Unapproved inference")
    return verify()


@lru_cache(maxsize=2)
def grid(side):
    values = []
    for s in (8, 16, 32):
        n = side // s
        y, x = np.indices((n, n))
        values.append(np.column_stack([x.ravel(), y.ravel(), np.full(n * n, s)]))
    return np.concatenate(values)


def input_data(k, im):
    h, w = im.shape[:2]
    side = runtime.SIDES.get(k, 640)
    x = y = 0
    if k.startswith(("x", "v10")):
        scale = side / max(h, w)
        func = int if k.startswith("x") else round
        a, b = (max(1, func(scale * n)) for n in (w, h))
        if k.startswith("v10"):
            x, y = (side - a) // 2, (side - b) // 2
        img = np.full((side, side, 3), 114, np.uint8)
        img[y : y + b, x : x + a] = cv2.resize(im, (a, b))
    else:
        img = cv2.resize(im, (side, side))
        scale = None
    blob = cv2.dnn.blobFromImage(
        img, 1.0 if k.startswith("x") else 1.0 / 255, swapRB=not k.startswith("x")
    )
    if k == "ytiny":
        blob -= np.asarray([0.485, 0.456, 0.406], "f")[None, :, None, None]
        blob /= np.asarray([0.229, 0.224, 0.225], "f")[None, :, None, None]
    return blob, (w, h, side, x, y, scale)


def tlwh(v):
    q = v.astype("d")
    q[:, :2] -= q[:, 2:4] * 0.5
    return q


def decode(k, raw, geo):
    w, h, side, x, y, scale = geo
    if not all(np.isfinite(q).all() for q in raw):
        raise ArithmeticError("Nonfinite output")
    if k.startswith("x"):
        v = raw[0][0]
        g = grid(side)
        if v.shape != (len(g), 85):
            raise ValueError("YOLOX output")
        label = v[:, 5:].argmax(1)
        s = v[:, 4] * v[np.arange(len(v)), 5 + label]
        idx = s >= 0.01
        s = s[idx]
        label = IDS[label[idx]]
        b = v[idx, :4].astype("d")
        b[:, :2] = (b[:, :2] + g[idx, :2]) * g[idx, 2:]
        b[:, 2:] = np.exp(b[:, 2:]) * g[idx, 2:]
        b = tlwh(b)
        keep = []
        for c in np.unique(label):
            ix = np.flatnonzero(label == c)
            selected = cv2.dnn.NMSBoxes(b[ix].tolist(), s[ix].tolist(), 0.0, 0.65)
            keep.extend(ix[np.asarray(selected, int).ravel()])
        ix = np.sort(np.asarray(keep, int))
        b, s, label = b[ix], s[ix], label[ix]
    elif k.startswith("v10"):
        v = raw[0][0]
        if (
            v.shape != (300, 6)
            or (v[:, 5] < 0).any()
            or (v[:, 5] >= 80).any()
            or (v[:, 5] % 1 != 0).any()
        ):
            raise ValueError("YOLOv10 output")
        b = v[:, :4].astype("d")
        b[:, 2:] -= b[:, :2]
        s = v[:, 4]
        label = IDS[v[:, 5].astype(int)]
    elif k.startswith("rt"):
        v, q = raw[0][0], raw[1][0]
        if v.shape != (300, 80) or q.shape != (300, 4):
            raise ValueError("RT-DETR output")
        flat = expit(v).ravel()
        i = np.flatnonzero(flat >= 0.01)
        b = tlwh(q[i // 80])
        s = flat[i]
        label = IDS[i % 80]
    elif k == "ytiny":
        logits, q = raw[0][0], raw[1][0]
        if logits.shape != (100, 92) or q.shape != (100, 4):
            raise ValueError("YOLOS output")
        probs = softmax(logits, axis=1)[:, IDS]
        s = probs.max(1)
        label = IDS[probs.argmax(1)]
        b = tlwh(q)
    else:
        raise ValueError(k)
    if scale is None:
        b *= np.array([w, h, w, h])
    else:
        b[:, :2] -= (x, y)
        b /= scale
    xy = np.clip(b[:, :2], 0, (w, h))
    sides = np.clip(b[:, :2] + b[:, 2:4], 0, (w, h)) - xy
    p = np.column_stack((xy, sides, s, label))
    if not np.isfinite(p).all() or (s > 1).any() or (s < 0).any():
        raise ArithmeticError("Invalid decoded output")
    p = p[(s >= 0.01) & (sides > 0).all(1)]
    return p[np.argsort(-p[:, 4], kind="stable")[:100]]


def path(k, backend, j):
    return PRED / backend / k / f"{j:03}.npz"


def read_chunk(p, keys):
    mark = p.with_suffix(".ok")
    if mark.read_text() != digest(PINS) + digest(p):
        raise ValueError("Stale detection chunk")
    with np.load(p, allow_pickle=False) as q:
        if not np.array_equal(q["keys"], keys) or len(q["p"]) != q["n"].sum():
            raise ValueError("Frame order")
        return np.split(q["p"], q["n"].cumsum()[:-1])


def order():
    return sorted(i for group in dataset.split().values() for i in group)


def infer(k, backend):
    spec = validate()
    if k not in spec["within"] or backend not in ("cpu", "coreml"):
        raise ValueError(k)
    cv2.setNumThreads(1)
    ids = order()
    sess = runtime.session(k, backend == "coreml")
    key = sess.get_inputs()[0].name
    load = dataset.check("images")
    t0 = time.monotonic()
    hashes = []
    total = 0
    pixels = hashlib.sha256()
    with ZipFile(load) as z:
        for j, t in enumerate(range(0, len(ids), 200)):
            chunk = ids[t : t + 200]
            p = path(k, backend, j)
            mark = p.with_suffix(".ok")
            if not mark.exists():
                rows = []
                for i in chunk:
                    _, im = dataset.frame(z, i)
                    blob, geom = input_data(k, im)
                    v = decode(k, sess.run(None, {key: blob}), geom)
                    rows.append(v)
                p.parent.mkdir(exist_ok=True, parents=True)
                tmp = p.with_suffix(".part")
                with tmp.open("wb") as f:
                    np.savez_compressed(
                        f,
                        p=np.vstack(rows),
                        n=np.array(list(map(len, rows))),
                        keys=chunk,
                    )
                tmp.replace(p)
                mark.write_text(digest(PINS) + digest(p))
            predictions = read_chunk(p, chunk)
            for q in predictions:
                if (
                    len(q) > 100
                    or (np.diff(q[:, 4]) > 0).any()
                    or not np.isin(q[:, 5], IDS).all()
                ):
                    raise ArithmeticError("Bad candidates")
                pixels.update(len(q).to_bytes(4, "big"))
                pixels.update(q.tobytes())
                total += len(q)
            hashes.append(digest(p))
            if j % 4 == 0:
                print(
                    k,
                    backend,
                    t + len(chunk),
                    total,
                    round(time.monotonic() - t0, 1),
                    flush=True,
                )
    if total == 0:
        raise ArithmeticError("No proposals")
    seal(
        REPORT / "predictions" / (k + ".json"),
        {
            "inference": digest(PINS),
            "key": k,
            "backend": backend,
            "side": runtime.SIDES.get(k, 640),
            "images": len(ids),
            "candidates": total,
            "sha256": pixels.hexdigest(),
            "chunks": hashes,
            "source": runtime.sources()["models"][k]["sha256"],
        },
    )


def outputs(k):
    meta = read(REPORT / "predictions" / (k + ".json"))
    if meta["key"] != k or meta["inference"] != digest(PINS):
        raise ValueError("Different execution")
    ids = order()
    batches = {}
    for j, t in enumerate(range(0, len(ids), 200)):
        p = path(k, meta["backend"], j)
        if digest(p) != meta["chunks"][j]:
            raise ArithmeticError("Hash mismatch")
        chunk = ids[t : t + 200]
        batches.update(zip(chunk, read_chunk(p, chunk), strict=True))
    return batches


def run(keys):
    methods = validate()["within"]
    for k in keys or methods:
        if k not in methods:
            raise KeyError(k)
        if (REPORT / "predictions" / (k + ".json")).exists():
            outputs(k)
            continue
        for backend in ("coreml", "coreml", "cpu"):
            job = subprocess.run(
                [sys.executable, "-Bu", "-m", __spec__.name, "infer", k, backend],
                check=False,
            )
            if not job.returncode:
                break
            print("execution error", k, backend, job.returncode, flush=True)
        job.check_returncode()
        gc.collect()


if __name__ == "__main__":
    arg = sys.argv[1]
    if arg == "freeze":
        if PINS.exists() or PRED.exists():
            raise FileExistsError("Late freeze")
        verify()
        dataset.split()
        seal(PINS, identity())
    elif arg == "infer":
        infer(*sys.argv[2:])
    elif arg == "run":
        run(sys.argv[2:])
    else:
        raise ValueError("Command")
