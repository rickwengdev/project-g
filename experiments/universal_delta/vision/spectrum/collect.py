"""Data collection for the already-observed MobileNet failure, not another blind test."""

from __future__ import annotations

import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from ... import cloud
from ...common import DATA, OUT, digest, read, save
from ..internal import launch as study

ROOT = DATA / "spectrum"
REPORT = OUT / "vision/spectrum"
HERE = Path(__file__).resolve().parent
CONFIG = HERE.parent / "generalization/sources.json"
MODEL = "mobilenet_v3_large"


def package():
    study.validate()
    return {
        **study.packet(),
        "features.py": (HERE / "features.py").read_bytes(),
        "diverse.json": CONFIG.read_bytes(),
    }


def collect(folder):
    folder = Path(folder).resolve()
    if not folder.is_relative_to(cloud.DATA.resolve()):
        raise ValueError("Job path")
    with ZipFile(folder / "job.zip") as job:
        for k, b in package().items():
            if b != job.read(k):
                raise ValueError("Changed source")
    receipt = read(folder / "feature.json")
    original = read(study.REPORT / (MODEL + ".json"))
    if (
        receipt["test_images"] != original["metadata"]["test"]
        or receipt["stl_images"] != original["metadata"]["calibration"]
        or receipt["model"] != original["fit"]["sha256"]
    ):
        raise ValueError("Unmatched data")
    ROOT.mkdir(exist_ok=True, parents=True)
    for name, file in (("calibration", "calibration.npz"), ("test", "validation.npz")):
        path = folder / file
        if digest(path) != receipt[name]:
            raise ValueError("Mismatched artifact")
        if not (ROOT / file).exists():
            (ROOT / file).hardlink_to(path)
        if digest(ROOT / file) != receipt[name]:
            raise ValueError("Prior evidence conflict")
    with np.load(ROOT / "calibration.npz") as q:
        for name in ("stl", "mix"):
            if q[name].shape != (3, 1024, 960) or not np.isfinite(q[name]).all():
                raise ValueError("Unexpected features")
    with (
        np.load(ROOT / "validation.npz") as q,
        np.load(study.WORK / (MODEL + ".npz")) as p,
    ):
        if q["z"].shape != (10000, 960) or not np.array_equal(
            q["reference"] == q["y"], p["scores"][:, 0, 0]
        ):
            raise ValueError("Reference predictions drift")
    save(
        REPORT / "features.json",
        {
            "receipt": receipt,
            "packet": digest(folder / "job.zip"),
            "scope": "Post-hoc study of the MobileNetV3 failure using the existing ImageNet-V2 MatchedFrequency images. No new independent test.",
        },
        once=True,
    )
    print("verified", receipt, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        collect(
            cloud.launch(
                "spectrum",
                package(),
                ["features.py"],
                ["feature.json", "calibration.npz", "validation.npz"],
                1700,
                packages=("scipy>=1.13",),
            )
        )
    elif sys.argv[1] == "ingest":
        collect(sys.argv[2])
    else:
        raise ValueError("Need run or ingest")
