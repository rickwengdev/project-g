"""Prepare a minimal job containing code, public training labels and the frozen head only."""

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

from experiments.direction.base import KEY
from experiments.robust.data import sources, truth
from experiments.single.head import load_graph

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEST = ROOT / "data/colab"


def prepare():
    DEST.mkdir(mode=0o700, parents=True, exist_ok=True)
    source = ROOT / "data/robust/motion.onnx"
    fp = hashlib.sha256(source.read_bytes()).hexdigest()
    if fp != json.loads((ROOT / "reports/robust/final.json").read_text())["exports"]["motion"]["sha256"]:
        raise ValueError("Wrong source weights")
    stock = load_graph(KEY)
    frozen = onnx.load(source)
    updates = {
        a.name: numpy_helper.to_array(b)
        for a, b in zip(stock.graph.initializer, frozen.graph.initializer, strict=True)
        if a != b
    }
    if set(updates) != {"bbox_head.stride_reg.0.weight", "bbox_head.stride_reg.0.bias"}:
        raise RuntimeError("Unexpected initialization")
    np.savez_compressed(DEST / "head.npz", **updates)
    assets = json.loads((ROOT / "experiments/frontier/assets.json").read_text())[KEY]
    train = json.loads((ROOT / "experiments/single/protocol.json").read_text())
    ufdd = json.loads((ROOT / "experiments/direction/protocol.json").read_text())["external"]
    files = {
        "stock.onnx": [assets["url"], assets["sha256"]],
        "wider.zip": [train["train_url"], train["train_sha256"]],
        "ufdd.zip": [
            f"https://huggingface.co/datasets/{ufdd['repo']}/resolve/{ufdd['revision']}/images.zip",
            ufdd["images.zip"],
        ],
    }
    items = {}
    for domain in ("wider", "ufdd"):
        for part in ("fit", "dev"):
            _, members = sources(domain, part)
            labels = truth(domain, part)
            items[f"{domain}_{part}"] = [
                (member, labels[key][0].tolist(), labels[key][1].tolist())
                for key, member in members.items()
            ]
        if {r[0] for r in items[domain + "_fit"]} & {r[0] for r in items[domain + "_dev"]}:
            raise ValueError("Data overlap")
    info = {"files": files, "init_sha": fp, "records": items}
    (DEST / "inputs.json").write_text(json.dumps(info, separators=(",", ":")))
    for k, v in items.items():
        print(k, len(v))
    return info


def pack():
    with zipfile.ZipFile(DEST / "job.zip", "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in [HERE / "graph.py", HERE / "train.py", DEST / "inputs.json", DEST / "head.npz"]:
            z.write(path, path.name)
    print("bundle bytes", (DEST / "job.zip").stat().st_size)


if __name__ == "__main__":
    prepare()
    if (HERE / "train.py").is_file():
        pack()
