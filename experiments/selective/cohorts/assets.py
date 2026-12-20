"""Pin and download public annotation tables and the original DARK FACE archive."""

import csv
import hashlib
import os
import re
import shutil
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

PROJECT = Path(__file__).resolve().parents[3]
ROOT = PROJECT / "data/selective/cohorts"
OUT = PROJECT / "reports/selective/cohorts"
SEED = 24122027
OI_BASE = "https://storage.googleapis.com/openimages/v5/"
OI_S3 = "https://open-images-dataset.s3.amazonaws.com/test/"
OI_FACE = "/m/0dzct"
BOXES = "test-annotations-bbox.csv"
LABELS = "test-annotations-human-imagelabels-boxable.csv"
CSV_SHA = {
    BOXES: "fe22e579b9453875601576859d14ef3304058165de139c66b725e599202bd7b1",
    LABELS: "f293c5f7cf5ec61b9ff2eb3e986b8bafac135c930b87d80c8f3a081a7ec5b6d2",
}
DARK_REV = "e5da0d1b33edb06d1e5acc2858a6eca56d0daa21"
DARK_URL = f"https://huggingface.co/datasets/hieupth/dark_face/resolve/{DARK_REV}/dark_face_part001.zip"
DARK_SHA = "30244fab28c6729e089e039098d078297714dbb4b5d7348a3b96f205bb5c0a54"
DARK = ROOT / "dark_face_part001.zip"
DARK_SIZE = 4379512535


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def order(seq):
    return sorted(seq, key=lambda k: hashlib.sha256(f"{SEED}:{k}".encode()).digest())


def get_csv():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, expected in CSV_SHA.items():
        p = ROOT / name
        if not p.exists():
            temp = p.with_suffix(".part")
            subprocess.run(
                [
                    "curl",
                    "--retry",
                    "3",
                    "--max-time",
                    "300",
                    "-fLsS",
                    OI_BASE + name,
                    "-o",
                    str(temp),
                ],
                check=True,
            )
            if sha(temp) != expected:
                raise ValueError("Unexpected Google CSV")
            temp.replace(p)
        if sha(p) != expected:
            raise ValueError(p)


def get_dark():
    ROOT.mkdir(parents=True, exist_ok=True)
    if DARK.exists():
        if sha(DARK) != DARK_SHA:
            raise ValueError("DARK FACE mismatch")
        return
    if shutil.disk_usage(ROOT).free < 7_000_000_000:
        raise RuntimeError("Insufficient free space")
    chunk = 32 * 1024**2
    tmp = DARK.with_suffix(".part")
    with tmp.open("w+b") as f:
        f.truncate(DARK_SIZE)

        def part(offset):
            last = min(offset + chunk, DARK_SIZE) - 1
            expected = f"bytes {offset}-{last}/{DARK_SIZE}"
            for attempt in range(5):
                try:
                    with requests.get(
                        DARK_URL,
                        headers={
                            "Range": f"bytes={offset}-{last}",
                            "Accept-Encoding": "identity",
                        },
                        stream=True,
                        timeout=(30, 100),
                    ) as r:
                        if (
                            r.status_code != 206
                            or r.headers.get("Content-Range") != expected
                        ):
                            raise ValueError(
                                f"{offset} unexpected HTTP {r.status_code} {r.headers.get('Content-Range')}"
                            )
                        pos = offset
                        for block in r.iter_content(1024**2):
                            if pos + len(block) > last + 1:
                                raise ValueError("Oversize segment")
                            if os.pwrite(f.fileno(), block, pos) != len(block):
                                raise OSError("Short write")
                            pos += len(block)
                        if pos != last + 1:
                            raise ValueError("Short range")
                    return pos - offset
                except (ValueError, requests.RequestException):
                    if attempt == 4:
                        raise
                    time.sleep(2**attempt)

        done = 0
        with ThreadPoolExecutor(5) as pool:
            for size in pool.map(part, range(0, DARK_SIZE, chunk)):
                done += size
                print("dark", done, DARK_SIZE, flush=True)
    if done != DARK_SIZE or tmp.stat().st_size != DARK_SIZE or sha(tmp) != DARK_SHA:
        raise ValueError("Archive integrity failed")
    tmp.replace(DARK)


def oi_candidates():
    get_csv()
    boxes = defaultdict(list)
    avoid = set()
    labels = {}
    with (ROOT / BOXES).open() as f:
        for row in csv.DictReader(f):
            if row["LabelName"] != OI_FACE:
                continue
            key = row["ImageID"]
            if (
                any(row[s] != "0" for s in ("IsGroupOf", "IsDepiction", "IsInside"))
                or row["Confidence"] != "1"
            ):
                avoid.add(key)
            x, y, a, b = [float(row[q]) for q in ("XMin", "YMin", "XMax", "YMax")]
            if not (0 <= x < a <= 1 and 0 <= y < b <= 1):
                avoid.add(key)
            boxes[key].append([x, y, a - x, b - y])
    with (ROOT / LABELS).open() as f:
        for row in csv.DictReader(f):
            if row["Source"] != "verification" or row["LabelName"] != OI_FACE:
                continue
            key = row["ImageID"]
            label = int(row["Confidence"])
            if key in labels and label != labels[key]:
                raise ValueError("Contradictory labels")
            labels[key] = label
    return [
        order(
            k
            for k, v in labels.items()
            if v == c and k not in avoid and (k in boxes) == bool(c)
        )
        for c in [0, 1]
    ], dict(boxes)


def retrieve(key):
    if not re.fullmatch(r"[0-9a-f]{16}", key):
        raise ValueError(key)
    img = ROOT / "test" / (key + ".jpg")
    if img.exists():
        return img
    img.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with requests.get(OI_S3 + img.name, timeout=(8, 30), stream=True) as r:
                if r.status_code in (403, 404):
                    return None
                r.raise_for_status()
                temp = img.with_suffix(".part")
                with temp.open("wb") as f:
                    for block in r.iter_content(128 * 1024):
                        if f.tell() + len(block) > 12 * 1024 * 1024:
                            raise ValueError("Unexpectedly large test JPEG")
                        f.write(block)
                temp.replace(img)
            return img
        except requests.RequestException:
            time.sleep(1 << attempt)
    return None


def prefetch():
    groups, _ = oi_candidates()
    print("OI test pools", list(map(len, groups)), flush=True)
    with ThreadPoolExecutor(12) as pool:
        for keys in groups:
            for i in range(0, 832, 32):
                arr = list(pool.map(retrieve, keys[i : i + 32]))
                print(
                    "test",
                    i,
                    sum(p is not None for p in arr),
                    sum(p.stat().st_size for p in arr if p),
                    flush=True,
                )


if __name__ == "__main__":
    import sys

    {"dark": get_dark, "test": prefetch}[sys.argv[1]]()
