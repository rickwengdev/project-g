"""Pinned public-data multi-resolution acquisition. No train or validation GT in the worker."""

from __future__ import annotations

import json
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from experiments.single import dataset
from fetch import FILES

from .. import runtime
from ..common import HERE, OUT, ROOT, digest, save
from ..heavy import models as heavy
from ..public import catalog
from ..public.pg_models import sha
from . import local, pool

WORK = ROOT / "explore/bank"
REPORT = OUT / "explore/bank"
PHASES = {
    "primary": [
        "y7_640",
        "y7_1280",
        "y7_1920",
        "m6l_640",
        "m6l_1280",
        "y7_1280f",
        "m6l_1280f",
    ],
    "secondary": [
        "scrfd10_1280",
        "scrfd34_640",
        "scrfd05_1920",
        "scrfd34_1280",
        "scrfd10_1920",
        "m6m_640",
    ],
    "density": ["y7_960", "y7_1536", "y7_640f", "y7_1920f", "m6l_640f", "m6l_1920"],
}
PARTS = ("val", "check", "train")


def parse(view):
    k, edge = view.split("_")
    flip = edge.endswith("f")
    return k, int(edge.removesuffix("f")), flip


def view_name(k, n, flip):
    return f"{k}_{n}" + ("f" if flip else "")


def splits():
    src = json.loads((ROOT / "scratch" / "labels.json").read_text())
    names = np.random.default_rng(52431).permutation(sorted(src["fit"])).tolist()
    parts = local.train_lists()
    parts["train"].extend(names[2560:4608])
    parts = {
        "val": dataset.names("val"),
        "check": parts["check"],
        "train": parts["train"],
    }
    if list(map(len, parts.values())) != [3226, 512, 4096] or sum(
        map(len, parts.values())
    ) != len(set().union(*parts.values())):
        raise ValueError("Contaminated split")
    return parts


def recipe(phase):
    views = PHASES[phase]
    base = catalog.freeze()
    sources = {}
    for k, n, flip in map(parse, views):
        if k in heavy.KEYS:
            sources[k] = {
                "url": heavy.URL[k],
                "sha256": heavy.SHA[k],
                "bytes": heavy.BYTES[k],
            }
        else:
            sources[k] = catalog.describe(base, k)["source"]
    parts = splits()
    return {
        "version": "hv1",
        "sources": sources,
        "keys": parts,
        "dataset": {"val": "val", "check": "train", "train": "train"},
        "files": {
            "val": {
                "url": FILES["data/val.zip"][0],
                "sha256": FILES["data/val.zip"][1],
                "bytes": dataset.VAL.stat().st_size,
            },
            "train": {
                "url": dataset.PLAN["train_url"],
                "sha256": dataset.PLAN["train_sha256"],
                "bytes": dataset.TRAIN.stat().st_size,
            },
        },
        "packages": list(catalog.PACKAGES),
    }


def files():
    inputs = {"nms.cpp": catalog.nms_code()}
    inputs.update(
        {
            p: HERE / "public" / p
            for p in ["pg_models.py", "pg_worker.py", "pg_metrics.py"]
        }
    )
    inputs.update({p: HERE / "explore" / p for p in ["worker.py", "views.py"]})
    inputs["resolution.py"] = HERE / "heavy/resolution.py"
    return inputs


def hashes():
    return {n: digest(f) if isinstance(f, Path) else sha(f) for n, f in files().items()}


def current(view, total):
    cursor = 0
    for f in sorted((WORK / view).glob("*.npz")):
        start, stop = map(int, f.stem.split("-"))
        if (
            start != cursor
            or stop > total
            or start >= stop
            or digest(f) != f.with_suffix(".ok").read_text()
        ):
            raise ValueError(("Bad checkpoint", f))
        cursor = stop
    return cursor


def packet(phase, seconds):
    cfg = recipe(phase)
    total = sum(map(len, cfg["keys"].values()))
    tasks = []
    for v in PHASES[phase]:
        start = current(v, total)
        if start < total:
            tasks.append([*parse(v), start, total])
    cfg.update(jobs=tasks, seconds=seconds, code=hashes())
    return cfg


def run(tag, phase, seconds):
    if (REPORT / f"{tag}.json").exists() or (WORK / f"{tag}_plan.json").exists():
        raise ValueError("Use a new job tag")
    cfg = packet(phase, seconds)
    if not cfg["jobs"]:
        print("All views acquired")
        return
    raw = json.dumps(cfg, allow_nan=False)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / f"{tag}_plan.json").write_text(raw)
    save(
        REPORT / (tag + "_plan.json"),
        {
            **{k: v for k, v in cfg.items() if k != "keys"},
            "cfg_sha256": sha(raw.encode()),
            "splits": {
                k: [len(v), sha("\n".join(v).encode())] for k, v in cfg["keys"].items()
            },
        },
    )
    folder = runtime.job(
        tag,
        {**files(), "bank.json": raw},
        ["worker.py"],
        ["result.json", "bank.zip"],
        devices=("L4",),
        limit=seconds + 510,
        packages=catalog.PACKAGES,
    )
    ingest(tag, folder)


def ingest(tag, folder):
    path = WORK / f"{tag}_plan.json"
    cfg = json.loads(path.read_text())
    if cfg["keys"] != splits() or cfg["code"] != hashes():
        raise ValueError("Unexpected acquisition configuration")
    report = json.loads((folder / "result.json").read_text())
    if report["cfg_sha256"] != digest(path) or report["backend"]["gpu"] != "NVIDIA L4":
        raise ValueError("Unbound GPU output")
    n = sum(map(len, cfg["keys"].values()))
    if not report["chunks"]:
        raise ValueError("No completed work in packet")
    with ZipFile(folder / "bank.zip") as z:
        wh = np.load(BytesIO(z.read("wh.npy")), allow_pickle=False)
        if wh.shape != (n, 2) or not np.isfinite(wh).all() or wh.min() <= 0:
            raise ValueError("Unexpected shapes")
        if (WORK / "wh.npy").exists():
            np.testing.assert_array_equal(wh, np.load(WORK / "wh.npy"))
        else:
            np.save(WORK / "wh.npy", wh)
        jobs = {
            view_name(k, edge, flip): [start, stop]
            for k, edge, flip, start, stop in cfg["jobs"]
        }
        for r in report["chunks"]:
            name = r["name"]
            v = view_name(r["key"], r["edge"], r["flip"])
            start, stop = r["first"], r["stop"]
            if not (jobs[v][0] == start < stop <= jobs[v][1] and stop - start <= 512):
                raise ValueError("Unplanned or overlapping evaluations")
            jobs[v][0] = stop
            raw = z.read(name)
            if sha(raw) != r["sha256"]:
                raise ValueError("Wrong NPZ content")
            with np.load(BytesIO(raw), allow_pickle=False) as arr:
                x, counts = arr["x"], arr["n"]
            if (
                x.shape != (counts.sum(), 6)
                or len(x) != r["detections"]
                or len(counts) != stop - start
                or counts.min() < 0
                or counts.max() > 750
                or not np.isfinite(x).all()
                or not np.isin(x[:, 5], [8, 16, 32]).all()
                or (x[:, 4] <= 0.005).any()
                or (x[:, 4] > 1).any()
            ):
                raise ValueError(("Malformed predictions", name))
            for y in np.split(x, counts[:-1].cumsum()):
                if np.any(np.diff(y[:, 4]) > 0):
                    raise ValueError("Incorrect per-view ordering")
            f = WORK / v / f"{start:05d}-{stop:05d}.npz"
            f.parent.mkdir(parents=True, exist_ok=True)
            if f.exists() and digest(f) != sha(raw):
                raise ValueError("Conflicting acquisition")
            f.write_bytes(raw)
            f.with_suffix(".ok").write_text(sha(raw))
    report["job"] = folder.name
    report["zip"] = digest(folder / "bank.zip")
    report["packet"] = digest(folder / "job.zip")
    save(REPORT / f"{tag}.json", report)
    print("verified", tag, len(report["chunks"]), {v: current(v, n) for v in jobs})


def records(part, view, threshold=0.05):
    parts = splits()
    start = sum(len(parts[s]) for s in PARTS[: PARTS.index(part)])
    stop = start + len(parts[part])
    n = sum(map(len, parts.values()))
    if current(view, n) < stop:
        raise ValueError(("Incomplete view", view, part))
    frames = []
    for path in sorted((WORK / view).glob("*.npz")):
        a, b = map(int, path.stem.split("-"))
        if b <= start or a >= stop:
            continue
        with np.load(path, allow_pickle=False) as d:
            frames.extend(
                np.split(d["x"], d["n"][:-1].cumsum())[max(0, start - a) : stop - a]
            )
    return dict(zip(parts[part], (v[v[:, 4] > threshold] for v in frames), strict=True))


def stream(part, views, threshold=0.05):
    parts = splits()
    source = {v: records(part, v, threshold) for v in views}
    prior = sum(len(parts[s]) for s in PARTS[: PARTS.index(part)])
    wh = np.load(WORK / "wh.npy")
    for i, item in enumerate(parts[part], prior):
        w, h = map(int, wh[i])
        rows = []
        for j, v in enumerate(views):
            k, edge, f = parse(v)
            d = source[v][item]
            rows.append(
                pool.annotate(
                    d, j, pool.MODEL_IDS[k], f, edge / max(w, h), [0, 0, w, h], d[:, 5]
                )
            )
        yield item, (w, h), np.concatenate(rows)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif sys.argv[1] == "ingest":
        ingest(sys.argv[2], ROOT / "jobs" / sys.argv[3])
    elif sys.argv[1] == "plan":
        for phase in PHASES:
            print(phase, packet(phase, 4000)["jobs"])
    else:
        raise ValueError("Bad operation")
