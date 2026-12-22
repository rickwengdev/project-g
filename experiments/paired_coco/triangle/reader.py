"""Load only COCO instance JSON streams. Geometry and image identifiers stay in data/."""

from __future__ import annotations

import sys
from array import array
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import ijson
import numpy as np

from .. import dataset
from ..sources import digest, read, seal
from . import acquire, measure
from .acquire import DATA, INPUTS, LOCK
from .stats import REPORT, SOURCES, SPLITS

INVENTORY = REPORT / "inventory.json"


def members(z, key):
    files = sorted(
        n
        for n in z.namelist()
        if n.endswith(".json") and "__MACOSX" not in Path(n).parts
    )
    if key == "coco":
        files = ["annotations/instances_train2017.json"]
    elif key == "rem":
        files = [n for n in files if Path(n).name == "instances_trainrem.json"]
    elif key == "sama":
        files = [n for n in files if "train" in Path(n).stem.lower()]
    else:
        raise ValueError("Unknown source")
    if (
        not files
        or len(set(files)) != len(files)
        or sum(z.getinfo(n).file_size for n in files) > 3_000_000_000
    ):
        raise ValueError(f"Unexpected training archive member list for {key}")
    return files


def arrays(z, files, canonical):
    dims = {}
    indices = []
    flat = array("d")
    crowd = degenerate = valid = total = 0
    for name in files:

        def items(key, name=name):
            with z.open(name) as stream:
                yield from ijson.items(
                    stream, key + ".item", use_float=True, buf_size=512 * 1024
                )

        byid = {}
        for image in items("images"):
            q = int(Path(image["file_name"]).stem)
            w, h = image["width"], image["height"]
            if q in dims or image["id"] in byid or w < 1 or h < 1:
                raise ValueError(f"Duplicate or malformed image in {name}")
            byid[image["id"]] = q
            dims[q] = (w, h)
        if not byid:
            raise ValueError("Missing images")
        local = {x["id"]: x["name"] for x in items("categories")}
        if local != canonical:
            raise ValueError(f"Ontology mismatch in {name}")
        for ann in items("annotations"):
            q = byid[ann["image_id"]]
            label = ann["category_id"]
            is_crowd = ann.get("iscrowd", 0)
            x, y, w, h = map(float, ann["bbox"])
            if (
                label not in canonical
                or is_crowd not in (0, 1)
                or not np.isfinite([x, y, w, h]).all()
            ):
                raise ValueError("Bad annotation")
            total += 1
            if is_crowd:
                crowd += 1
                continue
            if w <= 0 or h <= 0:
                degenerate += 1
                continue
            indices.append(q)
            flat.extend((x, y, w, h, label))
            valid += 1
    ids = np.array(sorted(dims), dtype=np.int64)
    sizes = np.asarray([dims[i] for i in ids], dtype=np.int32)
    unsorted = np.asarray(indices, dtype=np.int64)
    order = np.argsort(unsorted, kind="stable")
    offsets = np.searchsorted(unsorted[order], ids)
    lengths = np.append(offsets, valid)
    boxes = np.frombuffer(flat, dtype=np.float64).reshape(-1, 5)[order]
    if (
        len(boxes) != valid
        or np.min(np.diff(lengths)) < 0
        or valid + crowd + degenerate != total
    ):
        raise ValueError("Counts")
    return {"ids": ids, "sizes": sizes, "ptr": lengths, "boxes": boxes}, {
        "images": len(ids),
        "members": len(files),
        "total": total,
        "crowd": crowd,
        "nonpositive_noncrowd": degenerate,
        "valid": valid,
        "empty_after_filter": int(np.sum(np.diff(lengths) == 0)),
    }


def path(key):
    if key not in SOURCES:
        raise KeyError(key)
    return DATA / (key + "_labels.npz")


def cache(key, canonical):
    p = path(key)
    source = acquire.archive(key)
    anchor = read(acquire.SPEC)[key]
    if not source.is_file() or source.stat().st_size != anchor["size"]:
        raise ValueError(f"Missing {key} archives")
    h = digest(source)
    if h != anchor.get("sha256", h):
        raise ValueError("SHA mismatch")
    if key != "coco" and (not INPUTS.exists() or read(INPUTS)["files"][key] != h):
        raise ValueError("Pending receipt")
    mark = p.with_suffix(".json")
    if mark.exists():
        prior = read(mark)
        if (
            prior["source"] != h
            or prior["file"] != digest(p)
            or prior["reader"] != digest(__file__)
        ):
            raise ValueError("Stale local cache")
        return prior
    print("Reading", key, flush=True)
    with ZipFile(source) as z:
        saved, stats = arrays(z, members(z, key), canonical)
    DATA.mkdir(exist_ok=True, parents=True)
    with p.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f, **saved)
    p.with_suffix(".tmp").replace(p)
    entry = {
        "file": digest(p),
        "source": h,
        "reader": digest(__file__),
        "counts": stats,
    }
    seal(mark, entry)
    print(key, stats, flush=True)
    return entry


class Table:
    def __init__(self, k, record):
        p = path(k)
        if digest(p) != record["file"]:
            raise ValueError("Training cache changed")
        with np.load(p, allow_pickle=False) as data:
            self.index = {int(q): i for i, q in enumerate(data["ids"])}
            self.sizes = data["sizes"]
            self.ptr = data["ptr"]
            self.box = data["boxes"]
            self.box.setflags(write=False)

    def at(self, k):
        i = self.index[k]
        return self.box[self.ptr[i] : self.ptr[i + 1]]


def splits(tables):
    shared = set.intersection(*(set(v.index) for v in tables.values()))
    val_ids = {q for ids in dataset.split().values() for q in ids}
    if len(shared) < 116000 or any(
        val_ids.intersection(v.index) for v in tables.values()
    ):
        raise ValueError("Insufficient coverage or ID overlap")
    ids = sorted(shared, key=measure.order)
    sizes = [v.sizes[[v.index[i] for i in ids]] for v in tables.values()]
    if any(not np.array_equal(sizes[0], t) for t in sizes[1:]):
        raise ValueError("Different image sizes")
    mid = len(ids) // 2
    return {SPLITS[0]: ids[:mid], SPLITS[1]: ids[mid:]}


def inventory(key=None):
    acquire.verify()
    canonical = dataset.source("coco")[2]
    if key == "coco":
        return cache(key, canonical)
    if read(INPUTS)["lock"] != digest(LOCK):
        raise ValueError("Wrong source receipt")
    summary = {k: cache(k, canonical) for k in SOURCES}
    tables = {k: Table(k, v) for k, v in summary.items()}
    ids = splits(tables)
    seal(DATA / "split.json", ids)
    meta = {
        "source": digest(INPUTS),
        "code": digest(__file__),
        "lock": digest(LOCK),
        "val_split": digest(dataset.SPLIT),
        "split": digest(DATA / "split.json"),
        "sources": summary,
        "common": sum(map(len, ids.values())),
        "images": {k: len(v) for k, v in ids.items()},
        "overlap_by_id": 0,
        "ijson": version("ijson"),
        "backend": ijson.backend,
    }
    seal(INVENTORY, meta)
    print("Validated", meta["images"], flush=True)


if __name__ == "__main__":
    inventory("coco" if sys.argv[1:] == ["coco"] else None)
