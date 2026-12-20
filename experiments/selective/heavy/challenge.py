"""Conditional tiny-face sensitivity on disjoint old WIDER training-development IDs.

This follow-up was designed after observing concentration in the random group.
Filter by annotation counts only, never by model results. No blind data access.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from experiments.selective.common import digest, save
from experiments.single.dataset import TRAIN, names

from . import models as m
from . import resolution as r
from . import views

ROOT = m.DATA / "tiny_sensitivity"
OUT = m.OUT / "tiny_sensitivity"
PLAN = m.OUT / "tiny_plan.json"
LIMIT = 48


@lru_cache(maxsize=1)
def _eligible():
    remaining = set(names("dev")) - set(views.sample())
    if remaining & set(names("fit")):
        raise ValueError("Calibration overlap")
    eligible = {}
    with (
        ZipFile(m.BASE / "data/split.zip") as z,
        z.open("wider_face_split/wider_face_train_bbx_gt.txt") as f,
    ):
        for line in f:
            k = line.decode().strip()
            n = int(next(f))
            block = [next(f) for _ in range(max(1, n))]
            if k not in remaining:
                continue
            x = np.asarray([list(map(int, b.split())) for b in block[:n]], "d").reshape(
                -1, 10
            )
            valid = (x[:, 7] == 0) & (x[:, 2] > 0) & (x[:, 3] > 0)
            mask = np.column_stack(
                (valid, valid & (x[:, 3] < 20), valid & (x[:, 3] < 10))
            )
            if 1 <= mask[:, 2].sum() <= 50:
                eligible[k] = x[:, :4], mask
    return eligible


def sample():
    def rank(k):
        return hashlib.sha256(f"tiny_sensitivity/{views.SEED}/{k}".encode()).digest()

    return sorted(_eligible(), key=rank)[:LIMIT]


def truth(keys):
    if keys != sample():
        raise ValueError("Wrong sensitivity membership")
    return {k: _eligible()[k] for k in keys}


def images(keys):
    if keys != sample():
        raise ValueError("Wrong sensitivity membership")
    with ZipFile(TRAIN) as z:
        return [
            cv2.imdecode(
                np.frombuffer(z.read("WIDER_train/images/" + k), "u1"), cv2.IMREAD_COLOR
            )
            for k in keys
        ]


def plan():
    base = views.plan()
    keys = sample()
    gt = truth(keys)
    counts = np.stack([mask.sum(0) for _, mask in gt.values()])
    record = {
        "primary_view_plan": digest(views.PLAN),
        "count": len(keys),
        "eligible": len(_eligible()),
        "sampling": "Disjoint old WIDER train-dev with between 1 and 50 valid faces under 10 pixels high. First 48 by SHA256(tiny_sensitivity/24122027/image_key).",
        "scope": "Post hoc conditional sensitivity. Same graph, thresholds, views and NMS as the previous random panel. No generalization or benchmark claims.",
        "keys_sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest(),
        "targets": counts.sum(0).tolist(),
        "largest_image_fraction": (counts.max(0) / counts.sum(0)).tolist(),
        "bootstrap_images": base["bootstrap_images"],
        "views_code": digest(Path(views.__file__)),
    }
    if PLAN.exists():
        if json.loads(PLAN.read_text()) != record:
            raise ValueError("Changed conditional sample")
    else:
        save(PLAN, record)
    return record


def token():
    return {
        "plan": digest(PLAN),
        "script": digest(Path(__file__)),
        "graph": digest(Path(r.__file__)),
    }


def item(key, view):
    return ROOT / f"{key}_{view}.npz"


def verified(key, view):
    p = item(key, view)
    if not p.with_suffix(".ok").exists():
        return False
    stamp = json.loads(p.with_suffix(".ok").read_text())
    if stamp["sha256"] != digest(p) or stamp["token"] != token():
        raise ValueError("Sensitivity cache changed")
    return True


def capture(k, net, view, keys, frames, gt):
    ids = []
    raw = []
    lower = []
    ratios = []
    support = []
    n_low = calls = 0
    for i, (key, img) in enumerate(zip(keys, frames, strict=True)):
        h, w = img.shape[:2]
        if (view == "portrait" and h <= w) or (view == "landscape" and h > w):
            continue
        p, ratio, n = views.predict(net, img, view)
        ids.append(i)
        raw.append(p[p[:, 4] > 0.05])
        # Retain the remaining candidates separately. Primary scoring still
        # uses only 'raw', with no access to this secondary analysis stream.
        lower.append(p[p[:, 4] <= 0.05, :5])
        support.append(views.coverage(p, gt[key][0]))
        ratios.append(ratio)
        n_low += len(p)
        calls += n
    p = item(k, view)
    before = sum(path.stat().st_size for path in m.DATA.rglob("*") if path.is_file())
    if before + sum(a.nbytes for a in raw + lower) + 2_000_000 > views.MAX_DISK:
        raise ValueError("Heavy storage budget")
    tmp = p.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            idx=np.asarray(ids, "i4"),
            raw=np.concatenate(raw) if raw else np.empty((0, 6), "f"),
            counts=np.asarray(list(map(len, raw)), "i4"),
            lower=np.concatenate(lower) if lower else np.empty((0, 5), "f"),
            lower_counts=np.asarray(list(map(len, lower)), "i4"),
            best=np.concatenate(support) if support else np.empty(0, "f"),
            targets=np.asarray(list(map(len, support)), "i4"),
            scales=np.asarray(ratios, "d"),
        )
    tmp.replace(p)
    save(
        p.with_suffix(".ok"),
        {
            "token": token(),
            "sha256": digest(p),
            "key": k,
            "view": view,
            "calls": calls,
            "frames": len(ids),
            "n_low": n_low,
            "n_primary": sum(map(len, raw)),
            "input": net.info,
        },
    )
    print(k, view, len(ids), calls, p.stat().st_size, flush=True)


def run(models):
    plan()
    ROOT.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    keys = sample()
    gt = truth(keys)
    frames = images(keys)
    for model in models:
        for (h, w), modes in views.SCHEDULE.items():
            todo = [key for key in modes if not verified(model, key)]
            if not todo:
                continue
            net = views.Runner(model, h, w)
            for mode in todo:
                capture(model, net, mode, keys, frames, gt)
            del net
            gc.collect()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("operation", choices=("plan", "run", "score"))
    cli.add_argument(
        "--keys", nargs="+", choices=list(views.SOURCE), default=["y7", "m6l"]
    )
    args = cli.parse_args()
    if args.operation == "plan":
        print(plan())
    elif args.operation == "run":
        run(args.keys)
    else:
        from . import view_scores

        for key in args.keys:
            view_scores.summarize(key, bootstrap_ap=True, suite=sys.modules[__name__])
