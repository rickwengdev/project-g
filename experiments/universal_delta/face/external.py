"""Bind calibration and decision rules, then capture public external cohorts locally."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.l4.common import finish
from experiments.selective import models
from experiments.selective.consensus import improved
from experiments.selective.explore import compare, local, pool, warm
from experiments.selective.finalset import panels
from experiments.selective.reserve import statistics as st

from ..common import BASE, HERE, digest, read, save
from . import build
from . import calibrate as cal

SPLITS = panels.SPLITS
READERS = {"primary": panels.primary, "confirm": panels.confirm}
PLAN = HERE / "face/external.json"
ORDER = (*cal.KEYS, "high", "tiny")
VIEWS = ("y7", "high", "wide", "tiny")
FUSION = ("vote", "dynamic", "consensus", "dynamic_worst")
WORK = cal.WORK / "outside"
REPORT = cal.REPORT / "outside"


def pins():
    files = [
        Path(i)
        for i in [
            __file__,
            cal.__file__,
            build.__file__,
            PLAN,
            HERE / "face/score.py",
            HERE / "face/fewshot.py",
            st.__file__,
            panels.__file__,
            pool.__file__,
            warm.__file__,
            local.__file__,
            improved.__file__,
            *improved.FILES,
            compare.__file__,
            BASE / "experiments/frontier/collect.py",
            BASE / "experiments/frontier/runtime.py",
            BASE / "experiments/frontier/pyramid.py",
            BASE / "experiments/l4/common.py",
            BASE / "silicon.py",
            BASE / "kernels.cpp",
        ]
    ]
    return {str(f.relative_to(BASE)): digest(f) for f in files}


def seal():
    if any(r.GATE.exists() for r in READERS.values()) or WORK.exists():
        raise FileExistsError("Never replace a gate")
    data = read(cal.LOCK)
    build.check(data["models"], deep=True)
    spec = {
        "heads": digest(cal.LOCK),
        "code": pins(),
        "design": read(PLAN),
        "methods": cal.ARMS,
        "fusion": FUSION,
        "inventory": {k: r.EXPECTED for k, r in READERS.items()},
    }
    for r in READERS.values():
        if digest(r.LOCK) != r.EXPECTED:
            raise ValueError("Data lock drift")
    for name, r in READERS.items():
        save(r.GATE, {"finalset": r.EXPECTED, "stage": name, **spec}, once=True)
        print("Gated", name, digest(r.GATE), flush=True)


def state(stage):
    r = READERS[stage]
    gate = read(r.GATE)
    if (
        gate["code"] != pins()
        or gate["heads"] != digest(cal.LOCK)
        or gate["stage"] != stage
        or gate["finalset"] != r.EXPECTED
        or gate["design"] != read(PLAN)
    ):
        raise ValueError("Stale external gate")
    entries = read(cal.LOCK)["models"]
    build.check(entries)
    return r, entries


def archive(r, key, s, arm):
    return WORK / r.stage / f"{key}_{s}_{arm}.npz"


def ready(r, key, s, arm):
    file = archive(r, key, s, arm)
    token = file.with_suffix(".ok")
    if not token.is_file():
        return False
    if not file.is_file() or token.read_text() != digest(r.GATE) + digest(file):
        raise ValueError(("Corrupt prediction bank", key, s, arm))
    return True


def write(r, key, s, arm, preds):
    file = archive(r, key, s, arm)
    if ready(r, key, s, arm):
        raise FileExistsError(file)
    if len(preds) != r.sizes[s] or set(preds) != set(r.table(s)):
        raise ValueError("Missing frames")
    for a in preds.values():
        if (
            a.ndim != 2
            or a.shape[1] != 5
            or not np.isfinite(a).all()
            or np.any(np.diff(a[:, 4]) > 0)
        ):
            raise ValueError("Unexpected detections")
    compare.store(file, preds)
    file.with_suffix(".ok").write_text(digest(r.GATE) + digest(file))


def load(r, k, s, a="base"):
    if not ready(r, k, s, a):
        raise FileNotFoundError(archive(r, k, s, a))
    return compare.read(archive(r, k, s, a))


def detector(k, entry, a):
    if k in ("high", "tiny"):
        return local.detector(k, True)
    path = models.FILES[k] if a == "base" else build.physical(k, entry)
    net = models.capture(k, path, coreml=True)

    def call(image):
        return finish(models.replay(k, net(image)))[:, :5]

    return call


def capture(r, entries, k):
    e = entries.get(k)
    arms = ("base",) if e is None or e["refused"] else ("base", "folded")
    for a in arms:
        todo = [s for s in SPLITS if not ready(r, k, s, a)]
        if not todo:
            continue
        net = detector(k, e, a)
        for s in todo:
            t = perf_counter()
            p = {i: net(im) for i, im in r.images(s)}
            write(r, k, s, a, p)
            print(r.stage, k, a, s, len(p), round(perf_counter() - t, 2), flush=True)
        del net


def fusion(r, entries, s):
    if all(ready(r, "fusion", s, a) for a in FUSION):
        return
    src = {a: load(r, "scrfd34" if a == "wide" else a, s) for a in VIEWS}
    preds = {a: {} for a in FUSION}
    for key, info in r.table(s).items():
        w, h = info["wh"]
        rows = warm.bank(src, VIEWS, key, (w, h))
        shifted = rows.copy()
        for j, a in enumerate(VIEWS):
            k = warm.SOURCES[a][0]
            mask = rows[:, 5] == j
            shifted[mask, :5] = cal.apply(entries[k], "worst4", rows[mask, :5], (w, h))
        for a in ("vote", "dynamic"):
            preds[a][key] = pool.predict(rows, w, h, a)
        preds["consensus"][key] = improved.fuse(rows, w, h)
        preds["dynamic_worst"][key] = pool.dynamic(shifted, w, h)
    for a, p in preds.items():
        if not ready(r, "fusion", s, a):
            write(r, "fusion", s, a, p)
    print("fused", r.stage, s, flush=True)


def ordered(k):
    # Put the four fusion ingredients first. Keep model memory bounded.
    return ({"y7": 0, "wide": 1, "scrfd34": 1, "high": 2, "tiny": 3}.get(k, 4), k)


def run(stage, keys):
    r, e = state(stage)
    r.verify(check_images=True)
    for k in keys or sorted(ORDER, key=ordered):
        if k not in ORDER:
            raise ValueError(k)
        capture(r, e, k)
        if k == "tiny" and not keys:
            for s in SPLITS:
                fusion(r, e, s)
    if not keys:
        for s in SPLITS:
            fusion(r, e, s)
        marks = sorted((WORK / stage).glob("*.ok"))
        save(
            REPORT / (stage + "_inference.json"),
            {
                "gate": digest(r.GATE),
                "backend": "Core ML with CPU fallback",
                "archives": len(marks),
                "sha256": hashlib.sha256(
                    "".join(p.read_text() for p in marks).encode()
                ).hexdigest(),
            },
            once=True,
        )


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal()
    else:
        run(sys.argv[1], sys.argv[2:])
