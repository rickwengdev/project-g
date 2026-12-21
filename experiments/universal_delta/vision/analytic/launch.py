"""Precommit the UNLABELLED projection protocol and verify each returned subcase."""

from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from ... import cloud
from ...common import DATA, HERE, OUT, digest, read, save
from ..internal import launch as original

PATH = Path(__file__).resolve().parent
REPORT = OUT / "vision/analytic"
ROOT = DATA / "analytic"
LOCK = REPORT / "lock.json"
SOURCES = read(PATH / "sources.json")
NETS = tuple(SOURCES["weights"])
PANELS = ("threshold", "r", "sketch")


def files():
    shared = original.packet()
    asset = {
        k: shared[k]
        for k in (
            "surgery.py",
            "worker.py",
            "repair.py",
            "torch_delta.py",
            "solver.py",
            "trust.py",
        )
    }
    for file in ("analytic_op.py", "benchmark_data.py", "run_remote.py"):
        asset[file] = (PATH / file).read_bytes()
    asset["prior.py"] = (HERE / "prior.py").read_bytes()
    asset["analytic.json"] = (PATH / "sources.json").read_bytes()
    for name, b in asset.items():
        if name.endswith(".py"):
            compile(b, name, "exec")
    return asset


def config():
    return {
        "study": read(PATH / "plan.json"),
        "files": {k: hashlib.sha256(b).hexdigest() for k, b in files().items()},
        "report": digest(PATH / "report.py"),
        "comparison": digest(original.REPORT / "result.json"),
        "exploration": digest(OUT / "vision/spectrum/diagnostics.json"),
    }


def seal():
    if LOCK.exists() or ROOT.exists():
        raise ValueError("Existing evidence")
    save(LOCK, config(), once=True)


def check():
    if config() != read(LOCK):
        raise ValueError("Analytic protocol changed")


def extract(folder, *, companion=None):
    check()
    folder = Path(folder).resolve()
    if not folder.is_relative_to(cloud.DATA.resolve()):
        raise ValueError("Unrecognized job")
    with ZipFile(folder / "job.zip") as z:
        filemap = files()
        if companion is not None:
            if set(filemap) & set(companion):
                raise ValueError("Companion cannot replace original files")
            filemap.update(companion)
        if set(z.namelist()) != set(filemap) or any(
            z.read(n) != blob for n, blob in filemap.items()
        ):
            raise ValueError("Packet drift")
    pins = read(LOCK)["files"]
    orig = read(original.REPORT / "mobilenet_v3_large.json")["metadata"]
    with ZipFile(folder / "trial.zip") as z:
        info = json.loads(z.read("manifest.json"))
        if (
            info["worker"] != pins["run_remote.py"]
            or info["sources"] != pins["analytic.json"]
            or info["calibration"] != orig["calibration"]
        ):
            raise ValueError("Source drift")
        if "threshold" in info["data"] and info["old_pixels"] != orig["test"]:
            raise ValueError("Old matched comparison sample mismatch")
        if (
            set(info["models"]) != set(NETS)
            or len(info["arms"]) != 17
            or info["gpu"] != "NVIDIA L4"
        ):
            raise ValueError("Unexpected model set")
        for k, model in info["models"].items():
            if model["file"] != SOURCES["weights"][k][2]:
                raise ValueError("Different source model")
            for a, h in model["pure"].items():
                if h != model["conditions"][a]:
                    raise ValueError(
                        "Pure method differs before and after reading images"
                    )
            for name in ("mac", "parameters"):
                physical = model["physical"]
                if not all(
                    physical[a][name]
                    == physical["analytic"][name]
                    < physical["original"][name]
                    for a in info["arms"][1:]
                ):
                    raise ValueError("Cost mismatch")
        base = {
            k: {"file": m["file"], "pure": m["pure"]} for k, m in info["models"].items()
        }
        if (
            hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest()
            != info["weight_only_digest"]
        ):
            raise ValueError("Calibration affected weights")
        ROOT.mkdir(parents=True, exist_ok=True)
        for d, v in info["data"].items():
            if d not in PANELS or not all(d + "/" + k in info["scores"] for k in NETS):
                continue
            names = [d + "_metadata.npz", *[d + "_" + k + ".npz" for k in NETS]]
            for filename in names:
                raw = z.read(filename)
                if hashlib.sha256(raw).hexdigest() != info["files"][filename]:
                    raise ValueError("Score archive digest mismatch")
                with np.load(io.BytesIO(raw), allow_pickle=False) as payload:
                    if filename == names[0]:
                        labels = payload["labels"]
                        ids = payload["ids"]
                        if (
                            labels.shape != (v["retained"],)
                            or ids.shape != (len(labels), 32)
                            or not np.isin(labels, np.arange(1000)).all()
                        ):
                            raise ValueError("Incorrect label set")
                        if (
                            hashlib.sha256(ids.tobytes()).hexdigest()
                            != v["pixel_digest"]
                            or hashlib.sha256(labels.tobytes()).hexdigest()
                            != v["label_digest"]
                        ):
                            raise ValueError("Pixel or label evidence drift")
                    elif not valid(payload, v["retained"], info["arms"]):
                        raise ValueError("Invalid outcomes")
                path = ROOT / filename
                if not path.exists():
                    path.write_bytes(raw)
                if digest(path) != info["files"][filename]:
                    raise ValueError("Cannot overwrite previous cohort")
            save(
                ROOT / (d + ".json"),
                {
                    "receipt": folder.name,
                    "lock": digest(LOCK),
                    "files": {n: info["files"][n] for n in names},
                },
                once=True,
            )
            print("verified", d, v, flush=True)
        save(
            REPORT / (folder.name + ".json"),
            {
                "lock": digest(LOCK),
                "packet": digest(folder / "job.zip"),
                "archive": digest(folder / "trial.zip"),
                "info": info,
            },
            once=True,
        )


def valid(payload, n, arms):
    f, v = payload["flags"], payload["errors"]
    return (
        f.shape == (n, len(arms), 4)
        and v.shape == f.shape[:2]
        and np.isfinite(v).all()
        and v.min() >= 0
        and np.isin(f, (0, 1)).all()
        and np.all(f[:, :, 0] <= f[:, :, 1])
        and np.all(f[:, 0, 2] == 1)
        and np.all(v[:, 0] == 0.0)
        and np.array_equal(f[:, arms.index("diag")], f[:, arms.index("naive")])
    )


def run(datasets):
    check()
    todo = [d for d in datasets if not (ROOT / (d + ".json")).exists()]
    if not todo:
        return
    if len(set(todo)) != len(todo) or not set(todo) <= set(PANELS):
        raise ValueError("Unknown benchmark")
    job = cloud.launch(
        "analytic",
        files(),
        ["run_remote.py", *todo],
        ["trial.zip"],
        9300,
        packages=("scipy>=1.13",),
    )
    extract(job)


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal()
    elif sys.argv[1] == "ingest":
        extract(sys.argv[2])
    elif sys.argv[1] == "run":
        run(sys.argv[2:] or PANELS)
    else:
        raise ValueError("Unknown operation")
