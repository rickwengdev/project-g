"""Prepare a separate 20-task check from previously unused public UCR archives."""

from __future__ import annotations

import io
import subprocess
from concurrent.futures import ThreadPoolExecutor
from zipfile import BadZipFile, ZipFile

import numpy as np
from sklearn.model_selection import train_test_split

from .common import DATA, OUT, digest, read, save

NAMES = (
    "ACSF1",
    "Adiac",
    "Car",
    "ChlorineConcentration",
    "Computers",
    "Earthquakes",
    "ECG5000",
    "FiftyWords",
    "FreezerSmallTrain",
    "Fungi",
    "InsectWingbeatSound",
    "MedicalImages",
    "PowerCons",
    "Rock",
    "SwedishLeaf",
    "TwoPatterns",
    "UMD",
    "UWaveGestureLibraryX",
    "Wafer",
    "Yoga",
)
DIR = DATA / "new_series"
MANIFEST = OUT / "new_series.json"
ROOT = "https://www.timeseriesclassification.com/aeon-toolkit/"


def parse(z, key, split):
    file = key + "_" + split
    for ext in (".txt", ".ts"):
        path = file + ext
        if path not in z.namelist():
            continue
        if z.getinfo(path).file_size > 150_000_000:
            raise ValueError("Unbounded content")
        blob = z.read(path)
        if ext == ".txt":
            row = np.loadtxt(io.BytesIO(blob))
            return row[:, 1:], row[:, 0]
        data = []
        labels = []
        seen = False
        for line in blob.decode("utf-8-sig").splitlines():
            if line.strip().lower() == "@data":
                seen = True
                continue
            if not seen or not line.strip() or line.lstrip().startswith("#"):
                continue
            raw, label = line.rsplit(":", 1)
            if ":" in raw or "?" in raw:
                raise ValueError("Need complete univariate data")
            data.append([float(s) for s in raw.split(",")])
            labels.append(label.strip())
        return np.array(data), np.asarray(labels)
    raise ValueError([v for v in z.namelist()][:7])


def prepare(k):
    path = DIR / (k + ".zip")
    if not path.exists():
        tmp = path.with_suffix(".part")
        subprocess.run(
            [
                "curl",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--max-time",
                "190",
                "--retry",
                "2",
                "--max-filesize",
                "95000000",
                "-fsSL",
                ROOT + k + ".zip",
                "-o",
                tmp,
            ],
            check=True,
            timeout=600,
        )
        with ZipFile(tmp) as z:
            if not z.namelist():
                raise ValueError("Empty archive")
        tmp.replace(path)
    h = digest(path)
    if MANIFEST.is_file() and read(MANIFEST)[k]["source"] != h:
        raise ValueError("Changed archive")
    with ZipFile(path) as z:
        train, y = parse(z, k, "TRAIN")
        test, yt = parse(z, k, "TEST")
    classes, y = np.unique(y, return_inverse=True)
    if (
        not np.isin(yt, classes).all()
        or test.shape[1] != train.shape[1]
        or not np.isfinite(train).all()
        or not np.isfinite(test).all()
    ):
        raise ValueError(k)
    yt = np.searchsorted(classes, yt)
    length = train.shape[1]
    n_original = len(train)
    if len(train) > 1024:
        idx, _ = train_test_split(
            np.arange(len(y)), train_size=1024, stratify=y, random_state=4669
        )
        train, y = train[idx], y[idx]
    size = min(256, max(32, 8 * round(length / 8)))
    t = np.linspace(0, 1, length)
    v = np.linspace(0, 1, size)

    def shape(a):
        return np.stack([np.interp(v, t, r) for r in a])

    a = shape(train)
    b = shape(test)
    mu, sig = a.mean(), max(1.0e-6, a.std())
    dest = DIR / (k + ".npz")
    if not dest.exists():
        np.savez(
            dest,
            x=((a - mu) / sig).astype("f")[:, :, None],
            xt=((b - mu) / sig).astype("f")[:, :, None],
            y=y.astype("i8"),
            yt=yt.astype("i8"),
            source=h,
        )
    out = {
        "source": h,
        "url": ROOT + k + ".zip",
        "train_all": n_original,
        "train_used": len(a),
        "test": len(b),
        "original_length": length,
        "input_length": size,
        "classes": len(classes),
        "sha256": digest(dest),
    }
    print(k, n_original, len(a), len(b), length, size, len(classes), flush=True)
    return out


def safe(k):
    try:
        return prepare(k)
    except (
        OSError,
        subprocess.SubprocessError,
        ValueError,
        KeyError,
        BadZipFile,
    ) as error:
        print("failed", k, type(error).__name__, str(error)[:130], flush=True)


if __name__ == "__main__":
    DIR.mkdir(parents=True, exist_ok=True)
    if set(read(OUT / "bench_lock.json")["ucr"]) & set(NAMES):
        raise ValueError("Study overlap")
    with ThreadPoolExecutor(3) as pool:
        rows = dict(zip(NAMES, pool.map(safe, NAMES), strict=True))
    if not all(rows.values()):
        raise RuntimeError("Incomplete inventory")
    save(MANIFEST, rows, once=True)
