"""Atomic NPZ and JSON writing, so that an interrupted job never leaves a file that looks finished."""

import json
import os

import numpy as np


def save_arrays(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + f".{os.getpid()}.part")
    with open(part, "wb") as f:
        np.savez(f, **arrays)
    part.replace(path)


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + f".{os.getpid()}.part")
    part.write_text(json.dumps(value, indent=1, default=float) + "\n")
    part.replace(path)
