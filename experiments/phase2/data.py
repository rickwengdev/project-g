"""Fetch the pre-specified UCR series and preserve the official test split."""

import hashlib
import io
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / "data/phase2"
OUT = ROOT / "reports/phase2"
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
SOURCES = json.loads((HERE / "sources.json").read_text())
TASKS = PROTOCOL["external_tasks"]
SEEDS = PROTOCOL["seeds"]
MODES = ["anchored", *PROTOCOL["controls"]]


def prepare(name):
    path = CACHE / (name + ".zip")
    if not path.exists():
        url = f"https://www.timeseriesclassification.com/aeon-toolkit/{name}.zip"
        subprocess.run(
            ["curl", "-fsSL", "--max-time", "90", "--retry", "2", url, "-o", str(path)], check=True
        )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SOURCES[name]:
        raise ValueError(f"Archive mismatch: {name}")
    with ZipFile(path) as z:
        tr, te = [
            np.loadtxt(io.BytesIO(z.read(name + "_" + split + ".txt"))) for split in ("TRAIN", "TEST")
        ]
    if tr.shape[1] != te.shape[1] or not all(np.isfinite(x).all() for x in (tr, te)):
        raise ValueError(f"Unexpected shape or missing data: {name}")
    labels, y = np.unique(tr[:, 0], return_inverse=True)
    if not np.isin(te[:, 0], labels).all():
        raise ValueError(f"Class missing from training set: {name}")
    yt = np.searchsorted(labels, te[:, 0])
    length = tr.shape[1] - 1
    target = max(32, 8 * round(length / 8))
    axis = np.linspace(0, 1, length)
    locations = np.linspace(0, 1, target)

    def transform(x):
        return np.stack([np.interp(locations, axis, row[1:]) for row in x])

    x, xt = transform(tr), transform(te)
    mean, sd = x.mean(), max(x.std(), 1e-6)
    np.savez(
        CACHE / (name + ".npz"),
        x=((x - mean) / sd).astype("f")[..., None],
        xt=((xt - mean) / sd).astype("f")[..., None],
        y=y,
        yt=yt,
        raw=tr[:, 1:].astype("f"),
        raw_test=te[:, 1:].astype("f"),
        source=digest,
    )
    return {"train": len(x), "test": len(xt), "classes": len(labels), "length": length, "input": target}


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True, mode=0o700)
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {name: prepare(name) for name in TASKS}
    (OUT / "datasets.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta)
