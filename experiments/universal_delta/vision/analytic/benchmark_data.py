"""Image loading is local to a disposable Colab worker. Never extract archive paths."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tarfile
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq
import torch
import worker
from PIL import Image

SOURCES = json.loads(Path("analytic.json").read_text())
INDEX = {q: i for i, q in enumerate(SOURCES["wnids"])}
N = {"r": 30000, "sketch": 50889, "matched": 10000, "threshold": 10000}


def rgb(raw):
    with Image.open(BytesIO(raw)) as im:
        w, h = im.size
        if max(w, h) > 18000 or min(w, h) < 2:
            raise ValueError("Unexpected dimensions")
        s = 256 / min(w, h)
        a, b = max(256, round(s * w)), max(256, round(s * h))
        if max(a, b) > 12000:
            raise ValueError("Unbounded aspect ratio")
        x, y = (a - 224) // 2, (b - 224) // 2
        img = im.convert("RGB").resize((a, b), Image.Resampling.BILINEAR)
        return np.array(img.crop((x, y, x + 224, y + 224)), dtype=np.uint8)


def reference():
    table = pq.read_table(
        worker.get("train.parquet", *SOURCES["calibration"]), columns=["image"]
    )
    idx = np.random.default_rng(5304149).permutation(len(table))[:1024]
    if len(table) != 5000:
        raise ValueError("STL10 train drift")
    x = np.stack([rgb(q["bytes"]) for q in table["image"].take(idx).to_pylist()])
    h = [hashlib.sha256(a).digest() for a in x]
    return torch.from_numpy(x), h


def v2(key):
    i = 0 if key == "matched" else 1
    info = SOURCES["sets"]["v2"][i]
    if ("matched-frequency" if i == 0 else "threshold0.7") not in info[0]:
        raise ValueError("Variant order")
    path = worker.get(key + ".tar", *info)
    with tarfile.open(path, mode="r:*") as archive:
        for item in archive:
            f = PurePosixPath(item.name)
            if (
                not item.isfile()
                or f.name.startswith(".")
                or f.suffix.lower() not in (".jpg", ".jpeg", ".png")
            ):
                continue
            if not f.parent.name.isdigit() or not 0 < item.size < 25_000_000:
                raise ValueError("Unexpected variant member")
            with archive.extractfile(item) as image:
                yield rgb(image.read()), int(f.parent.name)


def renditions():
    for i, spec in enumerate(SOURCES["sets"]["r"]):
        path = worker.get(f"render{i}.parquet", *spec)
        for batch in pq.ParquetFile(path).iter_batches(64, columns=["image", "wnid"]):
            for row in batch.to_pylist():
                yield rgb(row["image"]["bytes"]), INDEX[row["wnid"].lower()]


def sketches():
    url, size, sha = SOURCES["sets"]["sketch"][0]
    archive = Path("sketch.zip")
    if (
        not url.startswith(
            "https://huggingface.co/datasets/songweig/imagenet_sketch/resolve/"
        )
        or size > 8_000_000_000
    ):
        raise ValueError("Unexpected archive")
    if not archive.exists():
        subprocess.run(
            [
                "curl",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--retry",
                "2",
                "--retry-max-time",
                "900",
                "--max-time",
                "1200",
                "--max-filesize",
                str(size),
                url,
                "-o",
                str(archive),
            ],
            check=True,
            timeout=2300,
        )
    if archive.stat().st_size != size or worker.digest(archive) != sha:
        raise ValueError("Sketch archive drift")
    with ZipFile(archive) as z:
        for f in z.infolist():
            p = PurePosixPath(f.filename)
            if (
                f.is_dir()
                or not p.name.endswith(".JPEG")
                or p.name.startswith(".")
                or "__MACOSX" in p.parts
            ):
                continue
            if not 0 < f.file_size < 30_000_000 or not re.fullmatch(
                "n[0-9]{8}", p.parent.name.lower()
            ):
                raise ValueError("Unexpected image or class")
            yield rgb(z.read(f)), INDEX[p.parent.name.lower()]


def dataset(key, calibration, matched=None):
    if key == "threshold" and matched is None:
        raise ValueError("Need old variant exclusion hashes")
    excluded = set(calibration)
    if matched is not None:
        excluded.update(matched)
    parser = renditions() if key == "r" else sketches() if key == "sketch" else v2(key)
    valid = []
    labels = []
    all_hashes = []
    if key != "matched":
        rows = np.memmap(
            key + ".rgb", mode="w+", dtype=np.uint8, shape=(N[key], 224, 224, 3)
        )
    for image, label in parser:
        pin = hashlib.sha256(image).digest()
        all_hashes.append(pin)
        if len(all_hashes) > N[key]:
            raise ValueError("Too many rows")
        if pin not in excluded:
            if key != "matched":
                rows[len(valid)] = image
            valid.append(pin)
            labels.append(label)
        if len(all_hashes) % 5000 == 0:
            worker.log("decoded", data=key, rows=len(all_hashes))
    if len(all_hashes) != N[key] or not valid or min(labels) < 0 or max(labels) >= 1000:
        raise ValueError((key, len(all_hashes), len(labels)))
    if key == "matched":
        return all_hashes
    if (key == "r" and len(set(labels)) != 200) or (
        key == "sketch" and len(set(labels)) != 1000
    ):
        raise ValueError("Missing original categories")
    rows.flush()
    return (
        torch.from_numpy(rows[: len(valid)]),
        np.asarray(labels, dtype=np.int64),
        valid,
        {
            "all": len(all_hashes),
            "retained": len(valid),
            "duplicates_inside": len(valid) - len(set(valid)),
            "excluded": len(all_hashes) - len(valid),
            "pixel_digest": hashlib.sha256(b"".join(valid)).hexdigest(),
            "label_digest": hashlib.sha256(
                np.array(labels, dtype="<i8").tobytes()
            ).hexdigest(),
        },
    )
