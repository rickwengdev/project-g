"""Public sources to fixed feature arrays. No private data or local photos."""

from __future__ import annotations

import gc
import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

if __package__:
    from .. import worker
else:
    import worker


def pixels(z):
    raw = z["bytes"]
    with Image.open(BytesIO(raw)) as im:
        if min(im.size) < 8 or max(im.size) > 9000:
            raise ValueError("Invalid image dimensions")
        return np.asarray(
            im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )


def data(name, spec, classes, seed):
    def table(split):
        info = spec["files"][split]
        f = worker.get(name + split + ".parquet", *info)
        t = pq.read_table(f, columns=["image", "label"])
        if len(t) != spec["sizes"][split]:
            raise ValueError("Inventory drift")
        return t

    src = table("train")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(src))
    q = min(4096, len(src) // 3)
    query, rest = order[:q], order[q:]
    y = src["label"].to_numpy()
    groups = [rest[y[rest] == i][:30] for i in range(classes)]
    if min(map(len, groups)) < 30:
        raise ValueError("Insufficient support for disjoint training repetitions")
    labelled = np.stack(groups, 1).ravel()
    ix = np.r_[labelled, query]
    if len(np.unique(ix)) != len(ix):
        raise ValueError("Training index overlap")
    test = table("test")
    whole = len(ix) + len(test)
    # Disk-backed CPU arrays keep peak memory independent of benchmark size.
    cache = np.memmap(
        name + ".rgb", dtype=np.uint8, mode="w+", shape=(whole, 224, 224, 3)
    )
    hashes = []
    for start, t in [(0, src["image"].take(ix)), (len(ix), test["image"])]:
        for i in range(0, len(t), 100):
            for offset, z in enumerate(t.slice(i, 100).to_pylist(), start + i):
                a = pixels(z)
                hashes.append(hashlib.sha256(a).digest())
                cache[offset] = a
            if i % 2000 == 0:
                worker.log("decode", dataset=name, index=i + start, total=whole)
    cache.flush()
    source_hash = set(hashes[: len(ix)])
    repeat = np.array([h in source_hash for h in hashes[len(ix) :]])
    meta = {
        "train": y[labelled].astype(np.int64),
        "query_ids": query,
        "source_ids": labelled,
        "test": test["label"].to_numpy().astype(np.int64),
        "test_repeat": repeat,
        "pixel_sha": np.array(hashlib.sha256(b"".join(hashes)).hexdigest()),
        "counts": np.array([len(labelled), len(query), len(test)]),
    }
    return torch.from_numpy(cache), meta


def run():
    cfg = json.loads(Path("general.json").read_text())
    origin = json.loads(Path("sources.json").read_text())
    protocol = json.loads(Path("plan.json").read_text())
    loaded = {}
    report = {
        "artifacts": {},
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "worker": worker.digest(__file__),
        "plan": worker.digest("plan.json"),
        "preset": worker.digest("general.json"),
    }
    for key in sys.argv[1:]:
        number = list(protocol["sets"]).index(key)
        worker.log("starting", domain=key)
        images, info = data(
            key, cfg[key], protocol["sets"][key], protocol["seed"] + number
        )
        estimates = {}
        for k, spec in origin["weights"].items():
            if k not in loaded:
                loaded[k] = worker.backbone(k, spec)
            model, pin, width = loaded[k]
            if pin != cfg["encoders"][k]:
                raise ValueError("Unexpected weight bytes")
            estimates[k] = worker.extract(k, model, images, width)
            worker.log("features", domain=key, model=k)
        filename = key + ".npz"
        np.savez_compressed(filename, **info, **estimates)
        report["artifacts"][key] = {
            "sha256": worker.digest(filename),
            "n": len(images),
            "overlap": int(info["test_repeat"].sum()),
        }
        Path("receipt.json").write_text(json.dumps(report, indent=2) + "\n")
        worker.log(
            "complete",
            name=key,
            total=len(images),
            overlap=int(info["test_repeat"].sum()),
        )
        del images, estimates, info
        gc.collect()


if __name__ == "__main__":
    run()
