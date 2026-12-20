"""Standalone model recovery, preprocessing and exact deployment decoders."""

from __future__ import annotations

import ctypes as ct
import hashlib
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from zipfile import ZipFile

import cv2
import numpy as np
import onnx
from onnx import numpy_helper as nh
from scipy.special import expit

METHODS = ("cert", "field", "real")
LEVELS = ("easy", "medium", "hard")
CUTOFF = 0.05
STEPS = (8, 16, 32)
EDGES = (80, 40, 20)
LATTICE = (12800, 3200, 800)
ALLOWED = {"huggingface.co", "github.com", "media.githubusercontent.com"}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def active(entry):
    return ["base"] + [a for a in METHODS if not entry[a]["abstain"]]


def download(item, dest):
    """Strict published URL and content pins. Never download Python or pickle code."""
    dest = Path(dest)

    def verify(p):
        if p.stat().st_size != item["bytes"] or digest(p) != item["sha256"]:
            raise ValueError("Downloaded artifact mismatch: " + dest.name)

    if not dest.is_file():
        url = item["url"]
        parts = urlsplit(url)
        if (
            parts.scheme != "https"
            or parts.hostname not in ALLOWED
            or not parts.path.endswith((".zip", ".onnx"))
            or parts.username is not None
        ):
            raise ValueError("Unapproved public origin")
        with TemporaryDirectory(dir=dest.parent) as folder:
            temp = Path(folder) / "payload"
            subprocess.run(
                [
                    "curl",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "--fail",
                    "--location",
                    "--show-error",
                    "--silent",
                    "--retry",
                    "2",
                    "--retry-max-time",
                    "240",
                    "--connect-timeout",
                    "20",
                    "--max-time",
                    "240",
                    "--max-filesize",
                    str(item["bytes"]),
                    url,
                    "--output",
                    str(temp),
                ],
                check=True,
                timeout=520,
            )
            verify(temp)
            temp.replace(dest)
    verify(dest)
    return dest


def acquire(item, root):
    """Fetch either a direct model or the one pinned detector in its original archive."""
    p = root / (item["sha256"] + ".onnx")
    if "archive" not in item:
        return download(item, p)
    if not p.exists():
        archive = download(item["archive"], root / "buffalo_sc.zip")
        with ZipFile(archive) as z:
            match = [
                v for v in z.infolist() if Path(v.filename).name == "det_500m.onnx"
            ]
            if len(match) != 1 or match[0].file_size != item["bytes"]:
                raise ValueError("Detector archive layout")
            b = z.read(match[0])
            if sha(b) != item["sha256"]:
                raise ValueError("Unexpected archived detector")
            p.write_bytes(b)
    if p.stat().st_size != item["bytes"] or digest(p) != item["sha256"]:
        raise ValueError("Incorrect SCRFD detector file")
    return p


def _pruned(blob, recipe):
    """Re-create y5p from yolo5m, retained channel indices and fit-only compensation."""
    m = onnx.load_model_from_string(blob)
    g = m.graph
    values = {t.name: t for t in g.initializer}
    nodes = {n.name: n for n in g.node}

    def set_value(k, a):
        values[k].CopyFrom(nh.from_array(np.asarray(a, dtype="f"), k))

    sel = "model.23.face_select.0.weight"
    selector = nh.to_array(values[sel])[:, :, 0, 0]
    picks = (16 * np.arange(3)[:, None] + [0, 1, 2, 3, 4, 15]).ravel()
    np.testing.assert_array_equal(selector, np.eye(48)[picks])
    for i in range(3):
        src = nodes[f"/model.23/m.{i}/Conv"]
        pick = nodes[f"/model.23/face_select.{i}/Conv"]
        for name in src.input[1:]:
            set_value(name, nh.to_array(values[name])[picks])
        src.output[0] = pick.output[0]
        g.node.remove(pick)
    for n in list(g.node):
        if n.op_type == "Identity" and n.input[0] == sel:
            g.node.remove(n)
    g.initializer.remove(values[sel])
    del g.value_info[:]
    removed = np.frombuffer(recipe, dtype="<i4", count=18)
    coeff = np.frombuffer(recipe, dtype="<f8", offset=18 * 4).reshape(751, 18)
    if (
        len(np.unique(removed)) != 18
        or np.any((removed < 0) | (removed >= 384))
        or not np.isfinite(coeff).all()
    ):
        raise ValueError("Pruning recipe")
    mixer = "model.22.cv3.conv."
    cols = np.column_stack(
        (
            nh.to_array(values[mixer + "weight"])[:, :, 0, 0],
            nh.to_array(values[mixer + "bias"]),
        )
    ).astype("d")
    fit = np.delete(cols, removed, axis=1) + np.einsum(
        "ij,kj->ik", cols[:, removed], coeff, optimize=False
    )
    for suffix in ("weight", "bias"):
        name = "model.22.m.1.cv2.conv." + suffix
        set_value(name, np.delete(nh.to_array(values[name]), removed, axis=0))
    set_value(mixer + "weight", fit[:, :-1, None, None])
    set_value(mixer + "bias", fit[:, -1])
    return m.SerializeToString()


def recover(entry, src_file, read):
    blob = Path(src_file).read_bytes()
    if sha(blob) != entry["source"]["sha256"]:
        raise ValueError("Source checksum failed")
    if "recipe" in entry:
        recipe = read(entry["recipe"])
        if sha(recipe) != entry["recipe_sha256"]:
            raise ValueError("Pruning coefficients changed")
        blob = _pruned(blob, recipe)
    if sha(blob) != entry["base"]["sha256"]:
        raise ValueError("Base graph checksum failed")
    return blob


def xor_bytes(x, y):
    if len(x) != len(y):
        raise ValueError("Payload sizes differ")
    return np.bitwise_xor(np.frombuffer(x, "u1"), np.frombuffer(y, "u1")).tobytes()


def physical(entry, arm, base, read):
    if sha(base) != entry["base"]["sha256"] or arm not in active(entry):
        raise ValueError("Unapproved graph or redundant run")
    if arm == "base":
        return base
    update = entry[arm]
    diff = read(update["patch"])
    if sha(diff) != update["patch_sha256"]:
        raise ValueError("Corrupt patch")
    m = onnx.load_model_from_string(base)
    params = {t.name: t for t in m.graph.initializer}
    offset = 0
    for name in update["changes"]:
        p = params[name]
        end = offset + len(p.raw_data)
        if p.data_type != 1 or end - offset != 4 * math.prod(p.dims):
            raise ValueError("Expected FP32 initializer payloads")
        p.raw_data = xor_bytes(p.raw_data, diff[offset:end])
        offset = end
    if offset != len(diff):
        raise ValueError("Wrong patch size")
    out = m.SerializeToString()
    if sha(out) != update["sha256"] or out == base:
        raise ValueError("Changed arm checksum failed")
    return out


def center(im):
    if im is None or im.dtype != np.uint8 or im.ndim != 3 or im.shape[2] != 3:
        raise ValueError("Expected uint8 BGR")
    h, w = im.shape[:2]
    r = 640 / max(h, w)
    nw, nh = max(1, round(w * r)), max(1, round(h * r))
    x, y = (640 - nw) // 2, (640 - nh) // 2
    canvas = np.zeros((640, 640, 3), np.uint8)
    canvas[y : y + nh, x : x + nw] = cv2.resize(im, (nw, nh))
    return canvas, (r, x, y, nw, nh)


def blob(canvas, mode, scale):
    if mode == "rgb":
        _, x, y, w, h = scale
        buff = canvas.copy()
        buff[:y] = 114
        buff[y + h :] = 114
        buff[:, :x] = 114
        buff[:, x + w :] = 114
        return cv2.dnn.blobFromImage(buff, 1 / 255, swapRB=True)
    if mode == "centered":
        return cv2.dnn.blobFromImage(canvas, 1 / 128, mean=(127.5,) * 3, swapRB=True)
    if mode == "retina":
        return cv2.dnn.blobFromImage(canvas, mean=(104.0, 117.0, 123.0))
    if mode == "bgr":
        return cv2.dnn.blobFromImage(canvas)
    raise ValueError(mode)


def _priors():
    parts = []
    for level, s in enumerate(STEPS):
        y, x = np.indices((640 // s, 640 // s))
        centers = np.repeat(
            (np.column_stack((x.ravel(), y.ravel())).astype("f") + 0.5) * s, 2, axis=0
        )
        side = np.tile([16 * 4**level, 32 * 4**level], x.size).astype("f")
        parts.append(np.column_stack((centers, side, side)))
    return np.vstack(parts)


PRIOR = _priors()


def _anchors(out, anchor, scale):
    # Mirror deployment cast order, including the FP32 coordinate cache.
    r, x, y = scale
    if len(out) != 3:
        raise ValueError("Expected three raw outputs")
    parts = []
    for i, (a, step, n) in enumerate(zip(out, STEPS, EDGES, strict=True)):
        if a.shape != (1, 3, n, n, 6):
            raise ValueError("Anchor output shape")
        ai, gy, gx = np.nonzero(a[0, ..., 4] > -2.945)
        v = expit(a[0, ai, gy, gx])
        scores = v[:, 4] * v[:, 5]
        size = (2 * v[:, 2:4]) ** 2 * anchor[i, ai]
        ctr = (2 * v[:, :2] - 0.5 + np.column_stack((gx, gy))) * step
        q = np.empty((len(ai), 5), "f")
        q[:, :2] = ctr
        q[:, :2] -= 0.5 * size
        q[:, :2] -= np.asarray((x, y), "f")
        q[:, 2:4] = size
        q[:, :4] /= np.float32(r)
        q[:, 4] = scores
        parts.append(q[scores > CUTOFF])
    return np.concatenate(parts)


def _distance(out, scale, combined):
    r, x, y = scale
    if combined:
        if len(out) != 3 or [v.shape for v in out] != [
            (1, 16800, 4),
            (1, 16800, 1),
            (1, 16800, 10),
        ]:
            raise ValueError("Merged SCRFD output shape")
        d, s, _ = out
        ids = np.flatnonzero(s[0, :, 0] > CUTOFF)
        level = np.searchsorted([12800, 16000], ids, side="right")
        step = 8 << level
        offset = np.array([0, 12800, 16000])[level]
        gy, gx = np.divmod((ids - offset) // 2, 640 // step)
        dist = d[0, ids] * step[:, None]
        q = np.empty((len(ids), 5), "f")
        q[:, :2] = np.column_stack((gx * step, gy * step)) - dist[:, :2]
        q[:, 2:4] = dist[:, :2] + dist[:, 2:]
        q[:, :2] -= (x, y)
        q[:, :4] /= r
        q[:, 4] = s[0, ids, 0]
        return q
    if len(out) not in (6, 9):
        raise ValueError("Expected SCRFD 6/9 outputs")
    parts = []
    for i, (step, n, c) in enumerate(zip(STEPS, EDGES, LATTICE, strict=True)):
        scores = out[i].reshape(-1)
        boxes = out[i + 3].reshape(-1, 4)
        if len(boxes) != c or len(scores) != c:
            raise ValueError("SCRFD output lattice")
        ids = np.flatnonzero(scores > CUTOFF)
        gy, gx = np.divmod(ids // 2, n)
        d = boxes[ids] * step
        q = np.empty((len(ids), 5), "f")
        q[:, 0] = gx * step
        q[:, 1] = gy * step
        q[:, :2] -= d[:, :2]
        q[:, 2:4] = d[:, :2] + d[:, 2:]
        q[:, :2] -= (x, y)
        q[:, :4] /= r
        q[:, 4] = scores[ids]
        parts.append(q)
    return np.concatenate(parts)


def _exponential(out, scale, retina):
    r, x, y = scale
    if retina:
        if (
            len(out) != 3
            or out[0].shape != (1, 16800, 4)
            or out[1].shape != (1, 16800, 2)
        ):
            raise ValueError("Unexpected RetinaFace outputs")
        ids = np.flatnonzero(out[1][0, :, 1] > CUTOFF)
        p = PRIOR[ids]
        q = np.column_stack(
            (
                (p[:, :2] - (x, y)) / r,
                p[:, 2:4] / r,
                out[0][0, ids],
                out[1][0, ids, 1],
                np.ones(len(ids)),
            )
        ).astype("f")
    else:
        if len(out) != 12:
            raise ValueError("Unexpected YuNet outputs")
        parts = []
        for i, (step, n) in enumerate(zip(STEPS, EDGES, strict=True)):
            obj = out[i + 3].ravel().clip(0, 1)
            cls = out[i].ravel().clip(0, 1)
            if (
                obj.size != n * n
                or cls.size != n * n
                or out[i + 6].shape != (1, n * n, 4)
            ):
                raise ValueError("YuNet lattice")
            ids = np.flatnonzero(np.sqrt(obj * cls) > CUTOFF)
            gy, gx = np.divmod(ids, n)
            ps = np.full(len(ids), step / r)
            parts.append(
                np.column_stack(
                    (
                        (gx * step - x) / r,
                        (gy * step - y) / r,
                        ps,
                        ps,
                        out[i + 6][0, ids],
                        obj[ids],
                        cls[ids],
                    )
                )
            )
        q = np.vstack(parts).astype("f")
    shift = (q[:, 4:6] * 0.1 if retina else q[:, 4:6]).astype("d")
    mid = q[:, :2] + shift * q[:, 2:4]
    size = np.exp(((0.2 if retina else 1.0) * q[:, 6:8]).astype("d")) * q[:, 2:4]
    scores = q[:, 8].astype("d")
    if not retina:
        scores = np.sqrt(scores * q[:, 9])
    result = np.column_stack((mid - 0.5 * size, size, scores)).astype("f")
    return result[result[:, 4] > CUTOFF]


def decode(entry, out, geometry):
    if not out or any(t.dtype != np.float32 or not np.isfinite(t).all() for t in out):
        raise ValueError("Invalid FP32 output")
    role = entry["decoder"]
    scale = geometry[:3]
    if role == "anchors":
        return _anchors(out, np.asarray(entry["anchors"], "f"), scale)
    if role in ("scrfd", "yakhyo"):
        return _distance(out, scale, role == "yakhyo")
    if role in ("retina", "yunet"):
        return _exponential(out, scale, role == "retina")
    if role == "dfl":
        if len(out) != 1 or out[0].shape not in ((1, 5, 8400), (1, 20, 8400)):
            raise ValueError("Invalid decoded DFL output")
        a = out[0][0, :5].T
    elif role == "meituan":
        if (
            len(out) != 1
            or out[0].shape != (1, 8400, 16)
            or not np.all(out[0][0, :, 14] == 1)
        ):
            raise ValueError("Invalid Meituan output")
        a = out[0][0, :, [0, 1, 2, 3, 15]].T
    else:
        raise ValueError(role)
    q = a[a[:, 4] > CUTOFF].copy()
    q[:, :2] -= 0.5 * q[:, 2:4]
    q[:, :2] -= scale[1:]
    q[:, :4] /= scale[0]
    return q


class Suppression:
    """Use the frozen C++ grid NMS and the same OpenCV branch below 48 proposals."""

    def __init__(self, cpp, root):
        with TemporaryDirectory(dir=root) as d:
            lib = Path(d) / "nms.so"
            kind = "-dynamiclib" if sys.platform == "darwin" else "-shared"
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-O3",
                    "-fPIC",
                    "-ffp-contract=off",
                    kind,
                    str(cpp),
                    "-o",
                    str(lib),
                ],
                check=True,
                timeout=90,
            )
            self._api = ct.CDLL(str(lib))
        self._api.g_nms.argtypes = [ct.c_void_p, ct.c_int, ct.c_float, ct.c_void_p]
        self._api.g_nms.restype = ct.c_int

    def __call__(self, raw):
        if (
            raw.ndim != 2
            or raw.shape[1] != 5
            or raw.dtype != np.float32
            or not np.isfinite(raw).all()
        ):
            raise ValueError("Bad xywh score rows")
        if not len(raw):
            return raw
        if len(raw) > 5000:
            raw = raw[np.argsort(-raw[:, 4], kind="stable")[:5000]]
        if len(raw) < 48:
            ids = np.asarray(
                cv2.dnn.NMSBoxes(raw[:, :4].tolist(), raw[:, 4].tolist(), CUTOFF, 0.4),
                dtype=int,
            ).ravel()
            return raw[ids]
        rows = np.zeros((len(raw), 15), "f")
        rows[:, :4] = raw[:, :4]
        rows[:, 14] = raw[:, 4]
        ids = np.empty(len(rows), "i")
        count = self._api.g_nms(rows.ctypes.data, len(rows), 1024, ids.ctypes.data)
        if not 0 < count <= len(rows):
            raise ValueError("NMS count")
        return raw[ids[: min(count, 750)]]
