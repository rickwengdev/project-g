"""Acquire or resume pinned, label-independent public image features."""

import json
import sys
from pathlib import Path

import numpy as np

from .. import cloud
from ..common import DATA, OUT, digest, read, save

HERE = Path(__file__).resolve().parent
ROOT = DATA / "vision"
REPORT = OUT / "vision"
CFG = HERE / "sources.json"
WEIGHTS = read(CFG)["weights"]


def ingest(path):
    path = Path(path).resolve()
    if not path.is_relative_to(DATA.resolve()):
        raise ValueError("Use a local, bounded experimental job")
    r = read(path / "receipt.json")
    if (
        r["config"] != digest(CFG)
        or r["worker"] != digest(HERE / "worker.py")
        or r["labels"] != digest(path / "labels.npz")
    ):
        raise ValueError("Unexpected receipt")
    d = r["dataset"]
    dest = ROOT / d
    dest.mkdir(parents=True, exist_ok=True)
    with np.load(path / "labels.npz", allow_pickle=False) as record:
        if d not in ("c10", "c100") or "query" in record.files:
            raise ValueError("Bad task or query labels present")
        if not np.array_equal(
            record["counts"],
            [1000, 4096, 10000, 2000] if d == "c10" else [10000, 4096, 10000],
        ):
            raise ValueError("Unexpected partition")
        n = int(record["counts"].sum())
        if len(set(record["query_ids"]) & set(record["source_ids"])):
            raise ValueError("Overlapping sets")
        if (dest / "labels.npz").exists():
            with np.load(dest / "labels.npz") as old:
                for k in record.files:
                    np.testing.assert_array_equal(record[k], old[k])
        else:
            (dest / "labels.npz").hardlink_to(path / "labels.npz")
    for k, row in r["models"].items():
        name = k + ".npz"
        if not (path / name).is_file():
            continue
        if digest(path / name) != row["sha256"] or not row["pretrained"].startswith(
            WEIGHTS[k][2].split("-")[-1].split(".")[0]
        ):
            raise ValueError("Wrong features")
        with np.load(path / name, allow_pickle=False) as z:
            y = z["features"]
            if (
                y.dtype != np.float16
                or y.shape != (n, WEIGHTS[k][-1])
                or not np.isfinite(y).all()
            ):
                raise ValueError(name)
        if (dest / name).exists():
            if digest(dest / name) != row["sha256"]:
                raise ValueError("Do not replace a previous artifact")
        else:
            (dest / name).hardlink_to(path / name)
    r["job"] = path.name
    save(REPORT / (path.name + ".json"), r, once=True)
    print("verified", d, list(r["models"]), flush=True)


def main(d):
    if d not in ("c10", "c100"):
        raise KeyError(d)
    models = [k for k in WEIGHTS if not (ROOT / d / (k + ".npz")).is_file()]
    if not models:
        return
    path = cloud.launch(
        d,
        {
            "sources.json": CFG,
            "options.json": json.dumps({"models": models}),
            "worker.py": HERE / "worker.py",
        },
        ["worker.py", d],
        ["receipt.json", "labels.npz"] + [k + ".npz" for k in models],
        2600,
    )
    ingest(path)


if __name__ == "__main__":
    if sys.argv[1] == "ingest":
        ingest(sys.argv[2])
    else:
        main(sys.argv[1])
