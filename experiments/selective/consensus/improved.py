"""C++ geometric consensus variant calibrated on public development predictions."""

import ctypes
import hashlib
import platform
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[2] / "data/selective/consensus"
FILES = (HERE / "improved.cpp", HERE / "context.hpp")
# Confidence/overlap/precision powers, detector precision multipliers, horizontal
# bias, y/width/height biases by model, extent increment, score transforms.
DEFAULTS = np.asarray(
    [
        2.5,
        0.75,
        1.5,
        1.75,
        0.9,
        0.5,
        1.0,
        -0.125,
        -0.20,
        0.175,
        -0.5,
        -0.075,
        0.075,
        -0.5,
        -0.30,
        -0.15,
        0.0,
        -0.70,
        0.15,
        0.925,
        0.6,
        0.925,
        1 / 3,
        1.15,
        0.70,
        1.0,
        0.16,
        0.045,
        0.050,
        0.60,
        0.40,
        0.50,
        1.0,
    ],
    dtype="d",
)
DEFAULTS.setflags(write=False)
DISABLE = {
    "x": 1,
    "y": 2,
    "size": 4,
    "ranking": 8,
    "context": 16,
    "extent_prior": 32,
    "precision": 64,
    "orientation": 128,
    "resize": 256,
}


def source_hash():
    return hashlib.sha256(b"".join(x.read_bytes() for x in FILES)).hexdigest()


@lru_cache(maxsize=1)
def library():
    work = WORK / "lib"
    work.mkdir(exist_ok=True, parents=True)
    target = (
        work / f"consensus_{platform.machine()}_{sys.platform}_{source_hash()[:20]}.so"
    )
    if not target.exists():
        cxx = shutil.which("clang++") or shutil.which("g++")
        if not cxx:
            raise RuntimeError("Install a C++17 compiler first")
        flag = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            scratch = Path(tmp) / target.name
            subprocess.run(
                [
                    cxx,
                    "-std=c++17",
                    "-fPIC",
                    "-O3",
                    flag,
                    str(FILES[0]),
                    "-o",
                    str(scratch),
                ],
                check=True,
            )
            scratch.replace(target)
    routine = ctypes.CDLL(str(target)).consensus_v2
    ptr = ctypes.c_void_p
    routine.argtypes = [
        ptr,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ptr,
        ctypes.c_int,
        ptr,
    ]
    routine.restype = ctypes.c_int
    return routine


def _invoke(a, width, height, params, flags):
    out = np.empty((min(750, len(a)), 5), dtype="f")
    count = library()(
        a.ctypes.data, len(a), width, height, params.ctypes.data, flags, out.ctypes.data
    )
    if count < 0 or count > len(out):
        raise ValueError("Invalid native solver result")
    z = out[:count].copy()
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite consensus output")
    return z


def solve(rows, width, height, *, disable=(), parameters=DEFAULTS):
    """Use the same Nx14 convention as fusion.fuse. Return sorted xywh-score."""
    a = np.ascontiguousarray(rows, dtype="f")
    if a.size == 0 and a.shape in ((0,), (0, 14)):
        return np.empty((0, 5), "f")
    if a.ndim != 2 or a.shape[1] != 14 or len(a) > 200_000:
        raise ValueError("Expected [N,14] with at most 200000 candidates")
    if not (
        np.isfinite(width)
        and np.isfinite(height)
        and width > 0
        and height > 0
        and np.isfinite(a).all()
    ):
        raise ValueError("Invalid image dimensions or candidate values")
    metadata = a[:, 5:8]
    if (
        np.any(abs(metadata) >= 2**24)
        or np.any(metadata != np.floor(metadata))
        or np.any((a[:, 7] != 1) & (a[:, 7] != 0))
        or np.any(a[:, 8] <= 0)
        or np.any(a[:, 4] > 1.000001)
        or np.any(abs(a[:, 13]) >= 2**24)
        or np.any(a[:, 13] < 0)
        or np.any(a[:, 9:11] >= a[:, 11:13])
    ):
        raise ValueError("Invalid view metadata")
    settings = np.ascontiguousarray(parameters, dtype="d")
    if (
        settings.shape != (33,)
        or not (
            0 < settings[30] <= 1
            and 0 < settings[31] <= 1
            and 0 <= settings[32] <= 1.25
        )
        or not np.isfinite(settings).all()
    ):
        raise ValueError("Invalid settings")
    flags = 0
    for name in disable:
        flags |= DISABLE[name]
    return _invoke(a, width, height, settings, flags)


def fuse(rows, width, height):
    return solve(rows, width, height)
