"""Prespecified, exploratory small-face coverage on old WIDER train development images.

No new blind set, benchmark validation set or adaptation labels are loaded.
This study uses only the raw original graphs after the M/L study was sealed.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import onnx
import onnxruntime as ort

from experiments.selective.common import digest, save
from experiments.selective.public.audit import _mac
from experiments.single.dataset import TRAIN, names

from . import models as m
from . import resolution as r

HERE = Path(__file__).resolve().parent
PLAN = m.OUT / "views_plan.json"
ROOT = m.DATA / "views"
OUT = m.OUT / "views"
N = 64
SEED = 24122027
SOURCE = {"m6l": m.FILES["m6l"], "y7": m.BASE / "data/l4/anchors/y7.onnx"}
LOCK = "aed5bce87fd1ce4bd4654b5e53433f9de9bcf37347aa00cb05c03e3195b0ff17"
CONTROL = {
    "s640": ["s640"],
    "s640_mirror": ["s640", "f640"],
    "s960": ["s960"],
    "rect1280": ["rect1280"],
    "s1280": ["s1280"],
    "tile2": ["tile2"],
    "s640_s960": ["s640", "s960"],
    "s640_rect1280": ["s640", "rect1280"],
    "s640_s1280": ["s640", "s1280"],
    "s640_tile2": ["s640", "tile2"],
    "s1600": ["s1600"],
    "s640_s960_s1280": ["s640", "s960", "s1280"],
    "s640_s1600": ["s640", "s1600"],
    "s1280_mirror": ["s1280", "f1280"],
    "tile2_s1280": ["tile2", "s1280"],
    "tile3": ["tile3"],
    "s640_tile3": ["s640", "tile3"],
    "all_views": [
        "s640",
        "f640",
        "s960",
        "rect1280",
        "s1280",
        "f1280",
        "s1600",
        "tile2",
        "tile3",
    ],
}
SCHEDULE = {
    (640, 640): ("s640", "f640", "tile2", "tile3"),
    (960, 960): ("s960",),
    (1280, 1280): ("s1280", "f1280"),
    (960, 1280): ("landscape",),
    (1280, 960): ("portrait",),
    (1600, 1600): ("s1600",),
}
OVERLAP = 0.25
MAX_DISK = 1_800_000_000


def sample():
    seq = names("dev")
    rank = lambda key: hashlib.sha256(f"views/{SEED}/{key}".encode()).digest()
    selected = sorted(seq, key=rank)[:N]
    if len(set(selected)) != N or set(selected) & set(names("fit")):
        raise ValueError("Development membership")
    return selected


def plan():
    if digest(m.OUT / "freeze.json") != LOCK:
        raise ValueError("Freeze M/L before separate exploration")
    data = {
        "scope": "Exploratory, old WIDER training development sample only. No validation, test or blind images.",
        "heavy_lock": LOCK,
        "sources": {k: digest(p) for k, p in SOURCE.items()},
        "seed": SEED,
        "sampling": "first 64 by SHA256(views/24122027/image_key) on old WIDER train-dev list",
        "count": N,
        "keys_sha256": hashlib.sha256("\n".join(sample()).encode()).hexdigest(),
        "graphs": [[h, w, list(group)] for (h, w), group in SCHEDULE.items()],
        "controls": CONTROL,
        "overlap": OVERLAP,
        "proposal_floor": 0.005,
        "primary_floor": 0.05,
        "topk": 5000,
        "nms": 0.4,
        "maximum": 750,
        "display": 0.5,
        "bootstrap_images": 4000,
        "strata": "all valid, height <20, height <10 in source pixels",
        "protocol": "Letterbox centered 114, RGB/255. No score fitting. Project all boxes into original image pixels and run a single common greedy NMS.",
        "cost": "Two floating operations per convolutional MAC. Includes transposed convolutions, excludes other ops, preprocessing and NMS.",
        "coverage": "Before NMS, at least one candidate at inclusive IoU >=0.5 per GT, no one-to-one constraint. Report separately from post-NMS recall.",
    }
    if data["sources"] != {k: r.DIGEST[k] for k in SOURCE}:
        raise ValueError("Unexpected detector SHA")
    if PLAN.exists():
        if json.loads(PLAN.read_text()) != data:
            raise ValueError("View protocol changed")
    else:
        save(PLAN, data)
    return data


def truth(keys):
    """Parse only the selected public train annotations and never open a held-out panel."""
    need = set(keys)
    if not need <= set(sample()):
        raise ValueError("Only registered development frames")
    out = {}
    with (
        ZipFile(m.BASE / "data/split.zip") as z,
        z.open("wider_face_split/wider_face_train_bbx_gt.txt") as f,
    ):
        for line in f:
            key = line.decode().strip()
            n = int(next(f))
            rows = [next(f) for _ in range(max(1, n))]
            if key not in need:
                continue
            x = np.asarray([list(map(int, b.split())) for b in rows[:n]], "d").reshape(
                -1, 10
            )
            valid = (x[:, 7] == 0) & (x[:, 2] > 0) & (x[:, 3] > 0)
            mask = np.column_stack(
                (valid, valid & (x[:, 3] < 20), valid & (x[:, 3] < 10))
            )
            out[key] = (x[:, :4], mask)
    if need != set(out):
        raise ValueError("Missing train labels")
    return {key: out[key] for key in keys}


def images(keys):
    if not set(keys) <= set(sample()):
        raise ValueError("Only registered train-dev views")
    with ZipFile(TRAIN) as z:
        return [
            cv2.imdecode(
                np.frombuffer(z.read("WIDER_train/images/" + k), "u1"), cv2.IMREAD_COLOR
            )
            for k in keys
        ]


def operation_count(blob):
    model = onnx.load_model_from_string(blob)
    g = onnx.shape_inference.infer_shapes(model, strict_mode=True, data_prop=True).graph
    dims = {
        v.name: tuple(d.dim_value for d in v.type.tensor_type.shape.dim)
        for v in (*g.input, *g.value_info, *g.output)
    }
    dims.update({v.name: tuple(v.dims) for v in g.initializer})
    cost = 0
    for node in g.node:
        if node.op_type in {"Conv", "ConvTranspose", "MatMul"}:
            cost += _mac(
                node, dims[node.input[0]], dims[node.input[1]], dims[node.output[0]]
            )
    return cost


def prepare(img, h, w):
    height, width = img.shape[:2]
    ratio = min(h / height, w / width)
    nw = max(1, round(ratio * width))
    nh = max(1, round(ratio * height))
    x, y = (w - nw) // 2, (h - nh) // 2
    canvas = np.full((h, w, 3), 114, "u1")
    canvas[y : y + nh, x : x + nw] = cv2.resize(img, (nw, nh))
    return cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True), (ratio, x, y)


class Runner:
    def __init__(self, k, h, w, coreml=True):
        self.k = k
        self.h = h
        self.w = w
        b, self.info = r.resize(k, SOURCE[k].read_bytes(), h, w, coreml=coreml)
        exact = operation_count(b)
        if exact != self.info["estimated_mac"]:
            raise ValueError("Inconsistent shape MACs")
        self.info["mac"] = exact
        cfg = ort.SessionOptions()
        cfg.intra_op_num_threads = cfg.inter_op_num_threads = 1
        cfg.log_severity_level = 3
        providers = ["CPUExecutionProvider"]
        if coreml:
            providers.insert(
                0,
                (
                    "CoreMLExecutionProvider",
                    {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"},
                ),
            )
        self.net = ort.InferenceSession(b, cfg, providers=providers)
        self.name = self.net.get_inputs()[0].name
        self.net.disable_fallback()
        self.info["providers"] = self.net.get_providers()
        if coreml and self.info["providers"][0] != "CoreMLExecutionProvider":
            raise RuntimeError("Core ML required for these views")

    def __call__(self, image):
        data, scale = prepare(image, self.h, self.w)
        out = self.net.run(None, {self.name: data})
        return r.proposals(self.k, out, self.h, self.w, scale), scale[0]


def windows(size, n):
    length = min(size, math.ceil(size / (n - (n - 1) * OVERLAP)))
    return [(round(q), round(q) + length) for q in np.linspace(0, size - length, n)]


def predict(net, image, view):
    h, w = image.shape[:2]
    if view.startswith("tile"):
        n = int(view[-1])
        parts = []
        ratios = []
        for y0, y1 in windows(h, n):
            for x0, x1 in windows(w, n):
                a, r = net(image[y0:y1, x0:x1])
                a[:, :2] += (x0, y0)
                parts.append(a)
                ratios.append(r)
        return np.concatenate(parts), np.mean(ratios), n * n
    flip = view.startswith("f")
    a, ratio = net(cv2.flip(image, 1) if flip else image)
    if flip:
        a[:, 0] = w - a[:, 0] - a[:, 2]
    return a, ratio, 1


def coverage(a, boxes):
    """Best confidence per GT at inclusive IoU >=.5. Diagnostic only."""
    lo = a[:, :2].astype("d")
    hi = lo + a[:, 2:4] + 1
    area = (hi - lo).prod(1)
    result = np.zeros(len(boxes), "f")
    for i, row in enumerate(boxes):
        gl = row[:2]
        gh = gl + row[2:] + 1
        gt = (gh - gl).prod()
        ids = np.flatnonzero(
            (area >= 0.5 * gt)
            & (area <= 2 * gt)
            & (hi[:, 0] > gl[0])
            & (lo[:, 0] < gh[0])
            & (hi[:, 1] > gl[1])
            & (lo[:, 1] < gh[1])
        )
        if len(ids):
            inter = np.maximum(
                0, np.minimum(hi[ids], gh) - np.maximum(lo[ids], gl)
            ).prod(1)
            good = inter / np.maximum(gt + area[ids] - inter, 1.0e-12) >= 0.5
            if good.any():
                result[i] = a[ids[good], 4].max()
    return result


def item(key, view):
    return ROOT / f"{key}_{view}.npz"


def token():
    return {
        "plan": digest(PLAN),
        "script": digest(Path(__file__)),
        "graph": digest(Path(r.__file__)),
    }


def verified(key, view):
    p = item(key, view)
    receipt = p.with_suffix(".ok")
    if not receipt.exists():
        return False
    data = json.loads(receipt.read_text())
    if data["token"] != token() or data["sha256"] != digest(p):
        raise ValueError("Changed exploratory evidence")
    return True


def collect(k, net, view, keys, imgs, gt):
    ids = list(range(len(keys)))
    if view in ("portrait", "landscape"):
        ids = [
            i
            for i in ids
            if (imgs[i].shape[0] > imgs[i].shape[1]) == (view == "portrait")
        ]
    rows = []
    best = []
    scales = []
    n_raw = []
    calls = 0
    started = time.monotonic()
    for j, i in enumerate(ids):
        a, scale, n = predict(net, imgs[i], view)
        rows.append(a[a[:, 4] > 0.05])
        best.append(coverage(a, gt[keys[i]][0]))
        n_raw.append(len(a))
        scales.append(scale)
        calls += n
        if (j + 1) % 16 == 0:
            print(
                k,
                view,
                j + 1,
                len(ids),
                round(time.monotonic() - started, 1),
                flush=True,
            )
    matrix = np.concatenate(rows) if rows else np.empty((0, 6), "f")
    cov = np.concatenate(best) if best else np.empty(0, "f")
    arrays = {
        "idx": np.asarray(ids, dtype="i4"),
        "raw": matrix,
        "counts": np.asarray(list(map(len, rows)), "i4"),
        "best": cov,
        "targets": np.asarray(list(map(len, best)), "i4"),
        "scales": np.array(scales, "d"),
        "low_counts": np.asarray(n_raw, "i4"),
    }
    used = sum(q.stat().st_size for q in m.DATA.rglob("*") if q.is_file())
    if used + sum(a.nbytes for a in arrays.values()) + 2_000_000 > MAX_DISK:
        raise RuntimeError("Heavy disk budget")
    p = item(k, view)
    temp = p.with_suffix(".partial")
    with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=2) as z:
        for name, value in arrays.items():
            with z.open(name + ".npy", "w") as f:
                np.lib.format.write_array(f, value, allow_pickle=False)
    temp.replace(p)
    save(
        p.with_suffix(".ok"),
        {
            "token": token(),
            "key": k,
            "view": view,
            "frames": len(ids),
            "calls": calls,
            "sha256": digest(p),
            "input": net.info,
            "n_low": sum(n_raw),
            "n_primary": len(matrix),
        },
    )
    print("captured", k, view, calls, p.stat().st_size, flush=True)


def run(keys):
    plan()
    cv2.setNumThreads(1)
    ROOT.mkdir(parents=True, exist_ok=True)
    samples = sample()
    gt = truth(samples)
    imgs = images(samples)
    for k in keys:
        for (h, w), views in SCHEDULE.items():
            todo = [v for v in views if not verified(k, v)]
            if not todo:
                continue
            net = Runner(k, h, w)
            for v in todo:
                collect(k, net, v, samples, imgs, gt)
            del net
            gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--keys", nargs="+", choices=list(SOURCE), default=["y7", "m6l"])
    p.add_argument("--plan", action="store_true")
    args = p.parse_args()
    if args.plan:
        print(json.dumps(plan(), indent=2))
    else:
        run(args.keys)
