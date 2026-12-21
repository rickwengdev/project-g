"""Freeze scalar corrections on the old calibration set and construct validation curves."""

from __future__ import annotations

import json
import sys
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.frontier.wider_ap import annotations
from experiments.selective.explore import transfer, warm
from experiments.selective.public import results

from ..common import DATA, OUT, digest, read, save
from ..face import calibrate as cal
from ..face import public_report as pub
from ..face import wider
from . import curve, events, optimize

HERE = Path(__file__).parent
WORK = DATA / "ranking"
REPORT = OUT / "ranking"
LOCK = REPORT / "fit.json"
AXES = ("x", "y")
ARMS = ("zero", "median", "grid", "nominal", "robust")
LIMIT = Q(3, 2)
RADIUS = Q(1, 2)


def pins():
    return {
        k: digest(HERE / k)
        for k in ("study.py", "curve.py", "events.py", "optimize.py", "plan.json")
    }


def calibrate(k, gt):
    p = [transfer.detections(k)[s] for s in gt]
    supervised = transfer.supervised(list(zip(gt, p, strict=True)), gt)
    target = [
        (
            x[:, :4],
            np.repeat(((x[:, 4] == 0) & (x[:, 2:4] > 0).all(1))[:, None], 3, axis=1),
        )
        for x in gt.values()
    ]
    fits = {}
    for i, name in enumerate(AXES):
        c, meta = events.sweep(p, target, axis=i, radius=2, iou=75)
        f = c.scalar(2)
        solution = optimize.maximize(f, uncertainty=RADIUS, bound=LIMIT)
        grid = max([Q(n, 4) for n in range(-6, 7)], key=lambda d: (f.at(-d), -abs(d)))
        median = max(-1.5, min(1.5, float(supervised["shift"][i])))
        d = {
            "zero": 0.0,
            "median": round(median * 1024) / 1024,
            "grid": float(grid),
            "nominal": solution["nominal_deploy"],
            "robust": solution["deploy"],
        }
        fits[name] = {
            "sweep": meta,
            "proof": solution,
            "shifts": d,
            "nominal": {a: float(f.at(-Q(v))) for a, v in d.items()},
            "minimum": {a: optimize.worst(f, Q(v), RADIUS)[0] for a, v in d.items()},
        }
    return fits


def fit():
    gt = transfer.split_labels(0, 160)
    if len(gt) != 160 or set(gt) & set(annotations()):
        raise ValueError("Incorrect fit set")
    saved = {}
    for k in sorted(cal.KEYS):
        saved[k] = calibrate(k, gt)
        print("fit", k, [saved[k][a]["shifts"]["robust"] for a in AXES], flush=True)
    save(LOCK, {"heads": digest(cal.LOCK), "pins": pins(), "models": saved}, once=True)


@lru_cache(maxsize=1)
def lock():
    a = read(LOCK)
    if a["pins"] != pins() or a["heads"] != digest(cal.LOCK):
        raise ValueError("Changed calibration code")
    return digest(LOCK)


def path(k, name, axis, iou):
    return WORK / f"{k}_{name}_{axis}_{iou}.npz"


def cached(k, arm, axis, iou):
    dest = path(k, arm, axis, iou)
    if dest.with_suffix(".ok").read_text() != lock() + digest(dest):
        raise ValueError("Stale event archive")
    with np.load(dest, allow_pickle=False) as z:
        f = curve.Curve(tuple(map(Q, z["locations"].tolist())), z["ap"])
        return f, json.loads(str(z["meta"]))


def capture(k, arm, axis, iou, boxes, targets, ref=None):
    dest = path(k, arm, axis, iou)
    if dest.with_suffix(".ok").is_file():
        cached(k, arm, axis, iou)
        return
    now = perf_counter()
    f, info = events.sweep(
        boxes, targets, axis=AXES.index(axis), radius=2 if arm == "base" else 1, iou=iou
    )
    if ref is not None:
        np.testing.assert_allclose(f.at(Q(0)), ref, atol=1.0e-8, rtol=0)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".partial")
    with temp.open("wb") as stream:
        np.savez_compressed(
            stream, locations=[str(t) for t in f.x], ap=f.y, meta=json.dumps(info)
        )
    temp.replace(dest)
    dest.with_suffix(".ok").write_text(lock() + digest(dest))
    print(k, arm, axis, iou, len(f.x), round(perf_counter() - now, 2), flush=True)


def capture_all(selected):
    lock()
    gt = annotations()
    names, counts = results.references()
    if list(gt) != names or len(gt) != 3226:
        raise ValueError("Validation order mismatch")
    wh = warm.shapes()
    forecasts = read(cal.LOCK)["models"]
    original = read(pub.REPORT / "post.json")["models"]
    for k in selected or sorted(cal.KEYS):
        raw = results.read_evidence(k, boxes=True)
        boxes = pub.recover(raw, names)
        for axis in AXES:
            for i, iou in enumerate((50, 75)):
                capture(
                    k,
                    "base",
                    axis,
                    iou,
                    list(boxes.values()),
                    list(gt.values()),
                    original[k]["base"][i],
                )
        for arm in ("constant4", "worst4"):
            p = [cal.apply(forecasts[k], arm, boxes[n], wh[n]) for n in names]
            for axis in AXES:
                capture(k, arm, axis, 75, p, list(gt.values()), original[k][arm][1])


def physical(selected):
    lock()
    gt = annotations()
    real = read(pub.REPORT / "physical.json")
    for k in selected or sorted(cal.KEYS):
        if not real["parity"][k]["input"]:
            raise ValueError("Different frame set")
        for arm in ("base", "folded"):
            if arm == "base" and real["parity"][k]["output"]:
                continue
            p = list(pub.recover(wider.load(k, arm), list(gt)).values())
            for axis in AXES:
                capture(
                    k,
                    "paired" if arm == "base" else arm,
                    axis,
                    75,
                    p,
                    list(gt.values()),
                    real["models"][k][arm][1],
                )


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit()
    elif sys.argv[1] == "capture":
        capture_all(sys.argv[2:])
    elif sys.argv[1] == "physical":
        physical(sys.argv[2:])
    else:
        raise ValueError("Expected fit, capture or physical")
