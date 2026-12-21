"""Prepare unrelated univariate and multivariate problems on their archive splits."""

from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor
from zipfile import BadZipFile, ZipFile

import numpy as np
from sklearn.model_selection import train_test_split

from . import fetch_series
from .common import DATA, OUT, digest, read, save

ROOT = DATA / "unseen"
MANIFEST = OUT / "unseen.json"
UCR = (
    "BirdChicken",
    "CricketX",
    "ElectricDevices",
    "EOGHorizontalSignal",
    "EthanolLevel",
    "HandOutlines",
    "Haptics",
    "HouseTwenty",
    "InlineSkate",
    "Mallat",
    "MixedShapesSmallTrain",
    "Phoneme",
)
UEA = (
    "ArticularyWordRecognition",
    "BasicMotions",
    "Epilepsy",
    "ERing",
    "FingerMovements",
    "HandMovementDirection",
    "Handwriting",
    "Heartbeat",
    "Libras",
    "NATOPS",
    "RacketSports",
    "SelfRegulationSCP1",
)
NAMES = UCR + UEA


def parse(z, k, split):
    if k in UCR:
        x, y = fetch_series.parse(z, k, split)
        return x[:, :, None], y
    name = k + "_" + split + ".ts"
    if z.getinfo(name).file_size > 180_000_000:
        raise ValueError("Oversized input")
    started = False
    x, y = [], []
    for line in z.read(name).decode("utf-8-sig").splitlines():
        s = line.strip()
        if s.lower() == "@data":
            started = True
        elif started and s and not s.startswith("#"):
            *channels, label = s.split(":")
            if len(channels) < 2 or "?" in s or "(" in s:
                raise ValueError("Incomplete or irregular signal")
            x.append(
                np.stack([np.array(c.split(","), float) for c in channels], axis=1)
            )
            y.append(label.strip())
    return np.stack(x), np.array(y)


def prepare(k):
    path = ROOT / (k + ".zip")
    url = fetch_series.ROOT + path.name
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
                "200",
                "--retry",
                "2",
                "--max-filesize",
                "110000000",
                "-fsSL",
                url,
                "-o",
                str(tmp),
            ],
            check=True,
            timeout=650,
        )
        with ZipFile(tmp) as z:
            if not z.namelist():
                raise ValueError("Empty archive")
        tmp.replace(path)
    if MANIFEST.exists() and read(MANIFEST)[k]["archive"] != digest(path):
        raise ValueError("Changed data")
    with ZipFile(path) as z:
        x, y = parse(z, k, "TRAIN")
        t, v = parse(z, k, "TEST")
    classes, y = np.unique(y, return_inverse=True)
    if (
        not np.isin(v, classes).all()
        or x.shape[1:] != t.shape[1:]
        or not np.isfinite(x).all()
        or not np.isfinite(t).all()
    ):
        raise ValueError("Data error")
    v = np.searchsorted(classes, v)
    n_train = len(x)
    if n_train > 1024:
        idx, _ = train_test_split(
            np.arange(len(x)), train_size=1024, stratify=y, random_state=4669
        )
        x, y = x[idx], y[idx]
    length = x.shape[1]
    size = min(256, max(32, 8 * round(length / 8)))
    q, p = np.linspace(0, 1, size), np.linspace(0, 1, length)

    def shape(b):
        return np.stack(
            [np.stack([np.interp(q, p, c) for c in r.T], axis=1) for r in b]
        )

    a, b = shape(x), shape(t)
    mu, sd = a.mean((0, 1)), a.std((0, 1)).clip(1e-6)
    arrays = {
        "x": ((a - mu) / sd).astype("f"),
        "xt": ((b - mu) / sd).astype("f"),
        "y": y.astype("i8"),
        "yt": v.astype("i8"),
    }
    dest = ROOT / (k + ".npz")
    if not dest.exists():
        np.savez(dest, **arrays)
    with np.load(dest, allow_pickle=False) as z:
        for name, val in arrays.items():
            np.testing.assert_array_equal(z[name], val)
    print(k, len(a), len(b), size, len(classes), x.shape[-1], flush=True)
    return {
        "url": url,
        "archive": digest(path),
        "data": digest(dest),
        "group": "UCR" if k in UCR else "UEA",
        "train": n_train,
        "used": len(a),
        "test": len(b),
        "original_length": length,
        "length": size,
        "classes": len(classes),
        "channels": x.shape[-1],
    }


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    if (
        set(NAMES)
        & (
            set(read(OUT / "bench_lock.json")["ucr"])
            | set(read(OUT / "new_series.json"))
        )
        or len(set(NAMES)) != 24
    ):
        raise ValueError("Archive reuse")
    items = {}
    with ThreadPoolExecutor(3) as ex:
        jobs = {k: ex.submit(prepare, k) for k in NAMES}
        for k, j in jobs.items():
            try:
                items[k] = j.result()
            except (
                ValueError,
                OSError,
                KeyError,
                subprocess.SubprocessError,
                BadZipFile,
            ) as e:
                print("failed", k, type(e).__name__, str(e)[:140], flush=True)
    if set(items) != set(NAMES):
        raise ValueError("Missing sources")
    save(MANIFEST, items, once=True)


if __name__ == "__main__":
    main()
