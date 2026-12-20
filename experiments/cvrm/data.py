"""Small recognition benchmarks. Only public input archives are downloaded."""

import hashlib
import io
import re
import subprocess
import zipfile
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cross"
FILES = {
    195: ("spoken+arabic+digit", "3c8c83404289c49631605421830872be337d92d887e61798385aacbe9423010d"),
    240: (
        "human+activity+recognition+using+smartphones",
        "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031",
    ),
}


def archive(n):
    name, digest = FILES[n]
    path = CACHE / f"{n}.zip"
    if not path.exists():
        url = f"https://archive.ics.uci.edu/static/public/{n}/{name}.zip"
        subprocess.run(
            ["curl", "--max-time", "180", "--retry", "2", "-fsSL", url, "-o", str(path)], check=True
        )
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected UCI archive")
    return zipfile.ZipFile(path)


def speech():
    out = []
    with archive(195) as z:
        for part, n in [("Train", 6600), ("Test", 2200)]:
            text = z.read(part + "_Arabic_Digit.txt").decode().strip()
            blocks = re.split(r"\n[ \t\r]*\n(?:\s*\n)*", text)
            assert len(blocks) == n
            x = []
            for block in blocks:
                seq = np.fromstring(block, sep=" ", dtype=np.float32).reshape(-1, 13)
                xp = np.linspace(0, 1, len(seq))
                x.append(np.stack([np.interp(np.linspace(0, 1, 32), xp, col) for col in seq.T], -1))
            out.extend((np.array(x), np.arange(n) // (n // 10)))
    return out


def activity():
    out = []
    with archive(240) as z, zipfile.ZipFile(io.BytesIO(z.read("UCI HAR Dataset.zip"))) as inner:
        for part in ("train", "test"):
            prefix = "UCI HAR Dataset/" + part + "/"

            def array(key, base=prefix):
                return np.loadtxt(io.BytesIO(inner.read(base + key)), dtype=np.float32)

            x = np.stack(
                [
                    array(f"Inertial Signals/{sig}_{axis}_{part}.txt")
                    for sig in ("total_acc", "body_acc", "body_gyro")
                    for axis in "xyz"
                ],
                -1,
            )
            y = array(f"y_{part}.txt").astype(np.int64) - 1
            out.extend((x.reshape(len(x), 32, 4, 9).mean(2), y))
    return out


def digits():
    x, y = load_digits(return_X_y=True)
    a, b = train_test_split(np.arange(len(y)), test_size=0.25, random_state=1729, stratify=y)
    x = x.reshape(-1, 8, 8, 1)
    return x[a], y[a], x[b], y[b]


def age():
    from dataset import partitions

    with (
        np.load(CACHE / "age.npz") as f,
        np.load(ROOT / "data/portraits.npz") as labels,
        np.load(ROOT / "data/curated.npz") as curated,
    ):
        if not np.array_equal(f["hashes"], labels["hashes"]):
            raise ValueError("Age cache mismatch")
        tr, _, _, te = partitions(labels["ids"])
        if not np.isin(curated["rows"], tr).all():
            raise ValueError("Unexpected train IDs")
        tr = curated["rows"]
        x, y, ok = f["x"], labels["ages"].astype(np.float32), f["valid"]
        tr, te = tr[ok[tr]], te[ok[te]]
        return x[tr], y[tr], x[te], y[te]


def ford():
    # Resampled nowhere: use all 500 original positions in the prescribed split.
    result = []
    for split, n, checksum in [
        ("TRAIN", 3601, "f80f6df3336194b2d52bb29fc41c980e7f0a809c80a5c5b79121d74622e0a7de"),
        ("TEST", 1320, "02a17aab8794822957f7d50e3f6904f10b7dfa5c858bbb2b8047c4b0c64bbefe"),
    ]:
        path = CACHE / f"FordA_{split}.tsv"
        if not path.exists():
            url = "https://raw.githubusercontent.com/hfawaz/cd-diagram/master/FordA/" + path.name
            subprocess.run(
                ["curl", "--max-time", "120", "--retry", "2", "-fsSL", url, "-o", str(path)], check=True
            )
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError("Unexpected FordA checksum")
        data = np.loadtxt(path, dtype=np.float32)
        if data.shape != (n, 501) or set(data[:, 0]) != {-1.0, 1.0}:
            raise ValueError("Unexpected FordA data")
        result.extend((data[:, 1:, None], (data[:, 0] > 0).astype(np.int64)))
    return result


def prepare(task):
    x, y, a, b = {"speech": speech, "digits": digits, "activity": activity, "age": age, "ford": ford}[
        task
    ]()
    dims = tuple(range(x.ndim - 1))
    mean, std = x.mean(dims, dtype=np.float64), x.std(dims, dtype=np.float64).clip(1e-6)
    x = ((x - mean) / std).astype(np.float32)
    a = ((a - mean) / std).astype(np.float32)
    np.savez(CACHE / f"input_{task}.npz", train=x, y=y, test=a, labels=b)
    print(task, x.shape, a.shape, flush=True)


if __name__ == "__main__":
    import sys

    CACHE.mkdir(mode=0o700, exist_ok=True, parents=True)
    for name in sys.argv[1:] or ("digits", "speech", "activity", "age", "ford"):
        prepare(name)
