"""Retrieve split-verified feature evidence. No images in returned archives."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from ... import cloud
from ...common import digest, read, save
from .. import launch as first

HERE = Path(__file__).resolve().parent
ROOT = first.ROOT / "generalization"
REPORT = first.REPORT / "generalization"
PLAN = HERE / "plan.json"
LOCK = REPORT / "lock.json"
DATASETS = read(PLAN)["sets"]


def sources():
    previous = list(first.REPORT.glob("delta-c10-*.json"))
    if len(previous) != 1:
        raise ValueError("Expected a single verified CIFAR-10 encoder receipt")
    data = read(HERE / "sources.json")
    data["encoders"] = {
        k: v["pretrained"] for k, v in read(previous[0])["models"].items()
    }
    return json.dumps(data, sort_keys=True)


def pins():
    return {
        str(x.relative_to(first.HERE.parent)): digest(x)
        for x in [
            PLAN,
            HERE / "sources.json",
            HERE / "features_remote.py",
            HERE / "transfer.py",
            HERE / "report.py",
            first.CFG,
            first.HERE / "worker.py",
            first.HERE / "head.py",
            first.HERE.parent / "solver.py",
        ]
    }


def seal():
    if LOCK.exists() or list(ROOT.glob("*.npz")):
        raise FileExistsError("Prior scoring")
    save(
        LOCK,
        {
            "plan": read(PLAN),
            "sources": pins(),
            "weight_pins": json.loads(sources())["encoders"],
        },
        once=True,
    )


def validate():
    a = read(LOCK)
    if a["sources"] != pins() or a["weight_pins"] != json.loads(sources())["encoders"]:
        raise ValueError("Study drift")


def collect(folder):
    folder = Path(folder).resolve()
    if not folder.is_relative_to(cloud.DATA.resolve()):
        raise ValueError("Unexpected experiment path")
    validate()
    r = read(folder / "receipt.json")
    if r["plan"] != digest(PLAN) or r["worker"] != digest(HERE / "features_remote.py"):
        raise ValueError("Remote worker changed")
    for k, v in r["artifacts"].items():
        n = DATASETS[k]
        p = folder / (k + ".npz")
        if not p.is_file():
            continue
        if digest(p) != v["sha256"]:
            raise ValueError("Prediction digest")
        with np.load(p, allow_pickle=False) as z:
            if (
                not np.array_equal(z["train"], np.tile(np.arange(n), 30))
                or "query" in z.files
            ):
                raise ValueError("Invalid labelled subset")
            if len(np.unique(np.r_[z["query_ids"], z["source_ids"]])) != sum(
                z["counts"][:2]
            ):
                raise ValueError("Training overlap")
            if z["test"].min() < 0 or z["test"].max() >= n:
                raise ValueError("Test ontology")
            for model, meta in first.WEIGHTS.items():
                f = z[model]
                if f.shape != (sum(z["counts"]), meta[3]) or not np.isfinite(f).all():
                    raise ValueError("Wrong embeddings")
        dest = ROOT / p.name
        if dest.exists():
            if digest(dest) != v["sha256"]:
                raise ValueError("Refuse to overwrite")
        else:
            dest.hardlink_to(p)
        print("verified", k, v["n"], flush=True)
    save(
        REPORT / (folder.name + ".json"),
        dict(r, lock=digest(LOCK), packet=digest(folder / "job.zip")),
        once=True,
    )


def run(keys):
    validate()
    todo = [k for k in keys if not (ROOT / (k + ".npz")).exists()]
    if len(set(todo)) != len(todo) or not set(todo) <= set(DATASETS):
        raise ValueError("Unknown experiment")
    if not todo:
        return
    files = {
        "sources.json": first.CFG,
        "worker.py": first.HERE / "worker.py",
        "plan.json": PLAN,
        "general.json": sources(),
        "features_remote.py": HERE / "features_remote.py",
    }
    folder = cloud.launch(
        "general",
        files,
        ["features_remote.py", *todo],
        ["receipt.json", *[k + ".npz" for k in todo]],
        3200,
    )
    collect(folder)


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal()
    elif sys.argv[1] == "ingest":
        collect(sys.argv[2])
    else:
        run(sys.argv[1:])
