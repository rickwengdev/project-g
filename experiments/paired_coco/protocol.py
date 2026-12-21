"""Immutable design and local public data receipts, not a third-party preregistration."""

import hashlib
import platform
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnxruntime as ort

from .sources import DATA, HERE, PINS, REPORT, digest, download, read, seal, sources

PLAN = HERE / "protocol.json"
LOCK = REPORT / "design_lock.json"
RECEIPT = REPORT / "downloads.json"
COCO_IDS = tuple(
    i for i in range(1, 91) if i not in (12, 26, 29, 30, 45, 66, 68, 69, 71, 83)
)


def family(k):
    return (
        "YOLOv10"
        if k.startswith("v10")
        else (
            "YOLOX"
            if k.startswith("x")
            else "RT-DETR"
            if k.startswith("rt")
            else "YOLOS"
        )
    )


def partition_key(i):
    return hashlib.sha256(("projectg-shared-v1|" + str(int(i))).encode()).digest()


def specification():
    model = sources()
    spec = read(PLAN)
    within = spec["within"]
    pairs = spec["across"]
    if (
        len(within) != len(pairs)
        or len(within) != 10
        or set(within) != set(model["models"])
        or len({tuple(sorted(t)) for t in pairs}) != 10
        or not all(
            a in within and b in within and family(a) != family(b) for a, b in pairs
        )
    ):
        raise ValueError("Pair design invalid")
    return {
        "plan": spec,
        "files": {
            n.name: digest(n)
            for n in [
                PLAN,
                PINS,
                HERE / "runtime.py",
                HERE / "sources.py",
                HERE / "protocol.py",
            ]
        },
        "architecture": {k: family(k) for k in within},
        "models": model["models"],
        "data": model["data"],
        "categories": list(COCO_IDS),
    }


def verify():
    record = read(LOCK)
    if record["design"] != specification():
        raise ValueError("Study definition changed")
    return record["design"]["plan"]


def freeze():
    if LOCK.exists() or any((DATA / (n + ".zip")).exists() for n in sources()["data"]):
        raise FileExistsError("No late lock allowed")
    logs = {}
    for k, info in sources()["models"].items():
        p = DATA / f"probe_{k}.log"
        if (
            not p.is_file()
            or not all(
                a in p.read_text() for a in (k + " False ", k + " True ", k + " peak")
            )
            or digest(DATA / (k + ".onnx")) != info["sha256"]
        ):
            raise ValueError("Model not preflighted")
        logs[k] = digest(p)
    seal(
        LOCK,
        {
            "design": specification(),
            "smoke_random_only": logs,
            "host": platform.platform(),
            "numpy": np.__version__,
            "onnxruntime": ort.__version__,
            "scope": "Protocol and inputs before acquiring images or annotations. Evaluation code frozen separately before scoring. No AP results in model probes.",
        },
    )
    print("design", digest(LOCK))


def acquire():
    verify()

    def obtain(item):
        k, entry = item
        p = download(k, entry, "zip")
        return k, {"sha256": digest(p), "bytes": p.stat().st_size}

    with ThreadPoolExecutor(3) as pool:
        records = dict(pool.map(obtain, sources()["data"].items()))
    seal(RECEIPT, {"design": digest(LOCK), "inputs": records})


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze()
    elif sys.argv[1] == "acquire":
        acquire()
    else:
        raise ValueError("Use freeze or acquire")
