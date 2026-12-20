"""Public Open Images V5 validation leftovers. Human verification required both ways."""

import csv
import json
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import requests

from .assets import BASE, DATA, ordered, sha

TABLES = {
    "validation-annotations-bbox.csv": "d8bbd59410af14835d7733165a7bb8a3f0213981b22dd5077b0b9f7878991ff2",
    "validation-annotations-human-imagelabels-boxable.csv": "d5ff236d3cdbba36dac1ee6f7fdf9a26934205cbec5b933b0872722e2b6d3417",
}
HISTORICAL = (
    "robust/oi.json",
    "robust/extra.json",
    "colab/oi.json",
    "colab/audit_oi.json",
    "budget/audit_oi.json",
    "l4/audit_oi.json",
    "l4/confirm/oi.json",
    "adapt/panels/oi.json",
)
CACHE = DATA / "oi"
URL = "https://open-images-dataset.s3.amazonaws.com/validation/"
FACE = "/m/0dzct"


def labels():
    ids = set()
    for key in HISTORICAL:
        old = json.loads((BASE / "data" / key).read_bytes())
        if ids.intersection(old):
            raise ValueError("Prior duplicate")
        ids.update(old)
    if len(ids) != 5040:
        raise ValueError("Wrong prior validation count")
    boxes = defaultdict(list)
    verified = {}
    omit = set(ids)
    for source, digest in TABLES.items():
        file = BASE / "data/robust" / source
        if sha(file) != digest:
            raise ValueError("OI validation changed")
        with file.open() as f:
            for row in csv.DictReader(f):
                if row["LabelName"] != FACE:
                    continue
                k = row["ImageID"]
                if not re.fullmatch("[a-f0-9]{16}", k):
                    raise ValueError("Invalid OI identifier")
                if "XMin" in row:
                    x, y, a, b = [
                        float(row[n]) for n in ("XMin", "YMin", "XMax", "YMax")
                    ]
                    if (
                        row["Confidence"] != "1"
                        or any(
                            row[q] != "0"
                            for q in ("IsDepiction", "IsGroupOf", "IsInside")
                        )
                        or not (0 <= x < a <= 1 and 0 <= y < b <= 1)
                    ):
                        omit.add(k)
                    boxes[k].append([x, y, a - x, b - y])
                elif row["Source"] == "verification":
                    v = int(row["Confidence"])
                    if v not in (0, 1) or verified.setdefault(k, v) != v:
                        raise ValueError("Contradictory labels")
    return {
        k: boxes.get(k, [])
        for k, v in verified.items()
        if k not in omit and (k in boxes) == bool(v)
    }


def fetch(k):
    p = CACHE / (k + ".jpg")
    if p.is_file():
        return sha(p)
    for attempt in range(4):
        try:
            with requests.get(URL + p.name, stream=True, timeout=(10, 30)) as r:
                if r.status_code in (403, 404):
                    return None
                r.raise_for_status()
                tmp = p.with_suffix(".part")
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(2**17):
                        if f.tell() + len(chunk) > 12 * 2**20:
                            raise ValueError("Oversize Open Images image")
                        f.write(chunk)
                tmp.replace(p)
                return sha(p)
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(1 << attempt)


def prepare():
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = labels()
    keys = ordered(rows, "oi")
    print("Eligible OI", len(keys), sum(bool(rows[k]) for k in keys), flush=True)
    with ThreadPoolExecutor(10) as pool:
        inventory = dict(zip(keys, pool.map(fetch, keys), strict=True))
    path = CACHE / "source.json"
    blob = json.dumps(inventory, separators=(",", ":")).encode()
    if not path.exists():
        path.write_bytes(blob)
    if path.read_bytes() != blob:
        raise ValueError("Changed OI inventory")
    print(
        "OI downloaded", sum(bool(h) for h in inventory.values()), sha(path), flush=True
    )


if __name__ == "__main__":
    prepare()
