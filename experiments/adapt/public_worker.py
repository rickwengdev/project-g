"""Executed entirely in an ephemeral Colab VM on the public WIDER validation split."""

import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from local_wider import annotations, evaluate
from scipy.special import expit

cv2.setNumThreads(1)
ort.preload_dlls()
info = json.loads(Path("public.json").read_text())
manifest = info["models"]
W = info["val"]
start = time.monotonic()


def emit(phase, **kw):
    print(
        json.dumps(
            dict(phase=phase, seconds=round(time.monotonic() - start, 3), **kw),
            allow_nan=False,
        ),
        flush=True,
    )


def get(url, sha, path):
    if not path.exists():
        subprocess.run(
            [
                "curl",
                "-fLsS",
                "--retry",
                "2",
                "--max-time",
                "150",
                url,
                "-o",
                str(path),
            ],
            check=True,
        )
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(path)
    return path


def fetch(k):
    entry = manifest[k]
    p = Path(k + ".onnx")
    if k == "y5p":
        return
    if "archive" in entry:
        archive = get(*entry["archive"], Path("archive.zip"))
        with ZipFile(archive) as z:
            key = next(i for i in z.namelist() if i.endswith("det_500m.onnx"))
            p.write_bytes(z.read(key))
    get(entry["url"], entry["base"], p)


def patch(k, arm):
    entry = manifest[k]
    if k == "y5p":
        src = onnx.load("yolo5m.onnx")
        tensors = {p.name: p for p in src.graph.initializer}
        m = onnx.load("thin.onnx")
        for p in m.graph.initializer:
            if not p.dims and not p.raw_data and p.data_type == 0:
                p.CopyFrom(tensors[p.name])
    else:
        m = onnx.load(k + ".onnx")
    if arm != "base":
        tensors = {p.name: p for p in m.graph.initializer}
        for i, name in enumerate(entry["changed"][arm]):
            tensors[name].ParseFromString(
                Path(k + "_" + arm + "_" + str(i) + ".pb").read_bytes()
            )
    if hashlib.sha256(m.SerializeToString()).hexdigest() != entry[arm]:
        raise ValueError(f"Weight mismatch {k} {arm}")
    return m.SerializeToString()


def inputs():
    path = get(*W, Path("val.zip"))
    keys = list(annotations())
    # Store only the 640 px letterbox, then normalize one image at a time.
    cache = np.empty((len(keys), 640, 640, 3), "uint8")
    scales = []
    with ZipFile(path) as z:
        for i, key in enumerate(keys):
            im = cv2.imdecode(
                np.frombuffer(z.read("WIDER_val/images/" + key), np.uint8),
                cv2.IMREAD_COLOR,
            )
            h, w = im.shape[:2]
            ratio = 640 / max(h, w)
            nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
            x, y = (640 - nw) // 2, (640 - nh) // 2
            cache[i].fill(0)
            cache[i, y : y + nh, x : x + nw] = cv2.resize(im, (nw, nh))
            scales.append((ratio, x, y, nw, nh))
    return keys, cache, scales


def blob(img, f, rxy):
    if f in ("anchors", "distribution"):
        _, x, y, w, h = rxy
        img = img.copy()
        img[:y] = 114
        img[y + h :] = 114
        img[:, :x] = 114
        img[:, x + w :] = 114
        return cv2.dnn.blobFromImage(img, 1 / 255, swapRB=True)
    if f == "distance":
        return cv2.dnn.blobFromImage(img, 1 / 128, mean=(127.5,) * 3, swapRB=True)
    if f == "retina50":
        return cv2.dnn.blobFromImage(img, mean=(104.0, 117.0, 123.0))
    return cv2.dnn.blobFromImage(img)


def grid():
    ss = []
    for l, stride in enumerate([8, 16, 32]):
        y, x = np.indices((640 // stride, 640 // stride))
        p = (np.column_stack([x.ravel(), y.ravel()]).astype("f") + 0.5) * stride
        ss.append(
            np.column_stack(
                (np.repeat(p, 2, axis=0), np.tile([16 * 4**l, 32 * 4**l], len(p)))
            )
        )
    return np.vstack(ss).astype("f")


PRIOR = grid()
ANCH = {k: np.asarray(v["anchors"], "f") for k, v in manifest.items() if "anchors" in v}


def decode(k, f, out, rxy):
    r, x, y, _, _ = rxy
    rows = []
    if f == "distribution":
        a = out[0][0, :5].T
        det = a[a[:, 4] > 0.05].copy()
        det[:, :2] -= 0.5 * det[:, 2:4]
    elif f == "retina50":
        ids = np.flatnonzero(out[1][0, :, 1] > 0.05)
        prior = PRIOR[ids]
        b = out[0][0, ids]
        size = prior[:, 2:] * np.exp(0.2 * b[:, 2:])
        tl = prior[:, :2] + 0.1 * b[:, :2] * prior[:, 2:] - 0.5 * size
        det = np.column_stack([tl, size, out[1][0, ids, 1]])
    else:
        for i, step in enumerate((8, 16, 32)):
            w = 640 // step
            if f == "distance":
                s = out[i].ravel()
                ids = np.flatnonzero(s > 0.05)
                gy, gx = np.divmod(ids // 2, w)
                d = out[i + 3].reshape(-1, 4)[ids] * step
                rows.append(
                    np.column_stack(
                        [
                            gx * step - d[:, 0],
                            gy * step - d[:, 1],
                            d[:, 2] + d[:, 0],
                            d[:, 3] + d[:, 1],
                            s[ids],
                        ]
                    )
                )
            elif f == "anchors":
                z = out[i][0]
                a, gy, gx = np.nonzero(z[:, :, :, 4] > -2.945)
                v = expit(z[a, gy, gx])
                s = v[:, 4] * v[:, 5]
                center = (2 * v[:, :2] - 0.5 + np.column_stack([gx, gy])) * step
                size = (2 * v[:, 2:4]) ** 2 * ANCH[k][i, a]
                rows.append(np.column_stack([center - 0.5 * size, size, s])[s > 0.05])
            elif f == "yunet":
                s = np.sqrt(out[i].ravel().clip(0, 1) * out[i + 3].ravel().clip(0, 1))
                ids = np.flatnonzero(s > 0.05)
                gy, gx = np.divmod(ids, w)
                b = out[i + 6][0, ids]
                size = np.exp(b[:, 2:]) * step
                center = (b[:, :2] + np.column_stack([gx, gy])) * step
                rows.append(np.column_stack([center - 0.5 * size, size, s[ids]]))
            else:
                raise ValueError(f)
        det = np.vstack(rows).astype("f")
    if not len(det):
        return np.empty((0, 5), "f")
    det[:, :2] -= (x, y)
    det[:, :4] /= r
    if len(det) > 5000:
        det = det[np.argsort(-det[:, 4], kind="stable")[:5000]]
    idx = cv2.dnn.NMSBoxes(det[:, :4].tolist(), det[:, 4].tolist(), 0.05, 0.4)
    return det[np.asarray(idx, dtype=int).reshape(-1)[:750]]


def score(k, arm, keys, images, scales):
    f = manifest[k]["adapter"]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    provider = (
        "CUDAExecutionProvider",
        {
            "cudnn_conv_algo_search": "HEURISTIC",
            "use_tf32": "0",
            "do_copy_in_default_stream": "1",
        },
    )
    net = ort.InferenceSession(
        patch(k, arm), opts, providers=[provider, "CPUExecutionProvider"]
    )
    if net.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("GPU unavailable")
    input_name = net.get_inputs()[0].name
    pred = {}
    for i, name in enumerate(keys):
        out = net.run(None, {input_name: blob(images[i], f, scales[i])})
        pred[name] = decode(k, f, out, scales[i])
    return evaluate(pred)


def run():
    emit(
        "gpu",
        gpu=torch.cuda.get_device_name(),
        ort=ort.__version__,
        torch=str(torch.__version__),
    )
    can_reuse = (
        torch.cuda.get_device_name() == "NVIDIA L4" and ort.__version__ == "1.32.0"
    )
    with ThreadPoolExecutor(4) as pool:
        tasks = {k: pool.submit(fetch, k) for k in manifest}
        keys, images, scales = inputs()
        emit("loaded", n=len(keys))
        report = {}
        for k in manifest:
            try:
                tasks[k].result()
                old = manifest[k].get("cached")
                record = {}
                if can_reuse and old and k not in ("y5n", "scrfd05", "yolo11s", "y5p"):
                    record["base"] = old
                    record["cached"] = True
                else:
                    record["base"] = score(k, "base", keys, images, scales)
                    record["cached"] = False
                    if (
                        old
                        and max(abs(old[j] - record["base"][j]) for j in old) > 0.0001
                    ):
                        can_reuse = False
                for arm in ("pure", "adapt"):
                    record[arm] = score(k, arm, keys, images, scales)
                    emit("arm", key=k, arm=arm, ap=record[arm])
                report[k] = record
                emit("pair", key=k, ap=record)
            except (
                ValueError,
                KeyError,
                RuntimeError,
                subprocess.CalledProcessError,
                FileNotFoundError,
            ) as e:
                emit("failed", key=k, error=str(e)[:155])
                if "GPU unavailable" in str(e):
                    raise
            Path("wider.json").write_text(json.dumps(report))
    emit("complete", count=len(report))


if __name__ == "__main__":
    run()
