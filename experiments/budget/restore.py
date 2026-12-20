"""Restore small, folded changes from the pinned originals, without retraining."""

import argparse
import hashlib
import io
import json
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from experiments.robust.data import digest

from .light.export import compose
from .run import HERE, LOCK, MODELS, OUT, ROOT
from .yolo.rebuild import RECIPE, validate


def recover(path, content, sha):
    if hashlib.sha256(content).hexdigest() != sha:
        raise ValueError(f"Reconstruction differs from freeze for {path.name}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(content)
    if digest(path) != sha:
        raise ValueError(f"Existing {path.name} differs, refusing to overwrite")
    print(path.name, sha)


def pack():
    """Reproduce the original job ZIP bytes even if checkout mtimes differ."""
    colab = ROOT.parent / "colab"
    entries = {
        "graph.py": (23, 48, 0),
        "train.py": (23, 54, 56),
        "inputs.json": (23, 54, 58),
        "head.npz": (23, 54, 58),
    }
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as z:
        for k, clock in entries.items():
            src = HERE.parent / "colab" / k if k.endswith(".py") else colab / k
            info = ZipInfo(k, (2026, 12, 20, *clock))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(
                info, src.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=6
            )
    expected = json.loads((OUT.parent / "colab/graph.json").read_text())[
        "bundle_sha256"
    ]
    recover(colab / "job.zip", buffer.getvalue(), expected)


def rebuild(k):
    ref = json.loads(LOCK.read_text())["cost"][k]["sha256"]
    if k == "yolo":
        blob = validate(json.loads(RECIPE.read_text()))
    elif k == "light":
        coeff = json.loads((OUT / "light/correction.json").read_text())
        blob = compose(
            np.asarray(coeff["geom"], "f"), np.asarray(coeff["rank"], "f")
        ).SerializeToString()
    elif k == "other":
        from .other.restore import restore

        restore()
        blob = MODELS[k].read_bytes()
    elif k == "compact":
        receipt = ROOT / (ROOT / "latest").read_text().strip()
        blob = (receipt / "student.onnx").read_bytes()
    else:
        raise KeyError(k)
    recover(MODELS[k], blob, ref)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "parts", choices=("yolo", "light", "other", "compact", "pack"), nargs="+"
    )
    for key in cli.parse_args().parts:
        if key == "pack":
            pack()
        else:
            rebuild(key)
