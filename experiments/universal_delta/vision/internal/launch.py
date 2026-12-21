"""Trace and validate the complete internal operator study."""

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

PATH = Path(__file__).resolve().parent
REPORT = OUT / "vision/internal"
WORK = DATA / "vision/internal"
LOCK = REPORT / "lock.json"
NETS = tuple(read(PATH / "sources.json")["weights"])
BASE = ("ols", "white_bound", "white_bound_mean")


def packet():
    files = {
        x: (PATH / x).read_bytes()
        for x in ["plan.json", "surgery.py", "repair.py", "evaluation.py", "remote.py"]
    }
    files["internal.json"] = (PATH / "sources.json").read_bytes()
    files["worker.py"] = (PATH.parent / "worker.py").read_bytes()
    for k in ("solver", "trust", "torch_delta"):
        files[k + ".py"] = (HERE / (k + ".py")).read_bytes()
    # Equivalent top-level import for a worker with no installed repository.
    original = b"from .solver import validate"
    if files["trust.py"].count(original) != 1:
        raise ValueError("Unrecognized constraint module")
    files["trust.py"] = files["trust.py"].replace(
        original, b"from solver import validate"
    )
    for name, data in files.items():
        if name.endswith(".py"):
            compile(data, name, "exec")
    return files


def description():
    return {
        "files": {k: hashlib.sha256(p).hexdigest() for k, p in packet().items()},
        "report": digest(PATH / "report.py"),
        "plan": read(PATH / "plan.json"),
        "sources": read(PATH / "sources.json"),
    }


def seal():
    if LOCK.exists() or list(WORK.glob("*.npz")):
        raise ValueError("Only seal before inference")
    save(LOCK, description(), once=True)


def validate():
    if read(LOCK) != description():
        raise ValueError("Drift from protocol")


def extract(folder):
    validate()
    folder = Path(folder).resolve()
    if not folder.is_relative_to(cloud.DATA.resolve()):
        raise ValueError("Unrecognized job path")
    with ZipFile(folder / "job.zip") as z:
        for name, raw in packet().items():
            if z.read(name) != raw:
                raise ValueError("Packet changed")
    exp = read(LOCK)
    with ZipFile(folder / "internal.zip") as z:
        receipt = json.loads(z.read("receipt.json"))
        if (
            receipt["plan"] != exp["files"]["plan.json"]
            or receipt["worker"] != exp["files"]["remote.py"]
            or receipt["sources"] != exp["files"]["internal.json"]
            or receipt["dataset"] != exp["sources"]["v2"][2]
        ):
            raise ValueError("Unverified remote receipt")
        for k, s in receipt["models"].items():
            if k not in NETS or s["sha256"] != exp["sources"]["pins"][k]:
                raise ValueError("Unrecognized weights")
            f = k + ".npz"
            buf = z.read(f)
            sha = hashlib.sha256(buf).hexdigest()
            if sha != receipt["files"][f]:
                raise ValueError("Predictions changed")
            with np.load(io.BytesIO(buf), allow_pickle=False) as q:
                scores = q["scores"]
                if (
                    scores.shape != (10000, 14, 6)
                    or not np.isfinite(scores).all()
                    or int(q["repeat"].sum()) != receipt["repeated"]
                    or not np.isin(scores[:, :, :3], [0.0, 1.0]).all()
                    or np.any(scores[:, :, 0] > scores[:, :, 1])
                    or not np.all(scores[:, 0, 2] == 1.0)
                    or np.any(scores[:, 0, 3:5] != 0)
                ):
                    raise ValueError("Corrupted outcomes")
                ix = q["indices"]
                if (
                    not np.all(np.diff(ix) > 0)
                    or len(ix) * 2 != s["fit"]["original_width"]
                    or ix.min() < 0
                    or ix.max() >= 2 * len(ix)
                ):
                    raise ValueError("Unexpected indices")
                for m in BASE:
                    if (
                        hashlib.sha256(q[m].tobytes()).hexdigest()
                        != s["physical"][m]["weight"]
                    ):
                        raise ValueError("Unmatched matrix")
                for a in receipt["arms"]:
                    p = s["physical"][a]
                    assert p["weight"] == s["calibration_physical"][a]["weight"]
                    if a != "original":
                        for metric in ("mac", "parameters"):
                            assert (
                                p[metric]
                                == s["physical"]["ols"][metric]
                                < s["physical"]["original"][metric]
                            )
                    if a in s["fit"]["fits"]:
                        u = s["fit"]["fits"][a]
                        if u["step"] == 0 and not np.array_equal(
                            scores[:, receipt["arms"].index(a)],
                            scores[:, receipt["arms"].index("ols")],
                        ):
                            raise ValueError("Rejected weights changed outcomes")
                        if u["step"] and (not u["witness"] or max(u["witness"]) >= 1.0):
                            raise ValueError("Witness violation")
                        if (
                            a.endswith(("bound", "radial", "bound_mean"))
                            and max(u["cost"]) > 0.05 + 1.0e-8
                        ):
                            raise ValueError("Fit cap exceeded")
            WORK.mkdir(exist_ok=True, parents=True)
            path = WORK / f
            if not path.exists():
                path.write_bytes(buf)
            if digest(path) != sha:
                raise ValueError("Cannot replace evidence")
            save(
                REPORT / (k + ".json"),
                {
                    "lock": digest(LOCK),
                    "metadata": {
                        a: v for a, v in receipt.items() if a not in ("models", "files")
                    },
                    "input": sha,
                    "fit": s,
                    "packet": digest(folder / "job.zip"),
                    "archive": digest(folder / "internal.zip"),
                },
                once=True,
            )
            print("verified", k, sha, flush=True)


def run():
    validate()
    keys = [k for k in NETS if not (REPORT / (k + ".json")).exists()]
    if not keys:
        return
    folder = cloud.launch(
        "imagenet",
        packet(),
        ["remote.py", *keys],
        ["internal.zip"],
        3400,
        packages=("scipy>=1.13",),
    )
    extract(folder)


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal()
    elif sys.argv[1] == "ingest":
        extract(sys.argv[2])
    elif sys.argv[1] == "run":
        run()
    else:
        raise ValueError("Select study operation")
