"""Frozen 85.576% control and per-image baseline capture."""

import hashlib
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from dataset import decode
from experiments.frontier.collect import Detector
from experiments.frontier.wider_ap import evaluate
from experiments.single import cache
from experiments.single.audit import budget, verify_graph
from experiments.single.center import project, scale
from experiments.single.dataset import LOCAL as PREVIOUS
from experiments.single.dataset import VAL, names
from experiments.single.head import explicit, fold, layout, load_graph
from experiments.single.learn import collect_train
from experiments.single.plain import KEY, Capture, inverse

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "reports/direction"
ROOT = PREVIOUS.parent / "direction"
PLAN = json.loads((HERE / "protocol.json").read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source():
    file = PREVIOUS / f"{KEY}_extended.npy"
    return np.load(file) if file.exists() else collect_train(KEY, extended=True)


def initial():
    op = scale(project(KEY, source(), "without_neighbor_geometry", signed=True), 1, 1)
    old = PREVIOUS / f"{KEY}_center_maps.npz"
    if old.exists():
        with np.load(old) as f:
            np.testing.assert_array_equal(op, f["without_neighbor_geometry"])
    return op


def export(name, op):
    model = fold(KEY, op)
    changed = verify_graph(load_graph(KEY), model)
    file = ROOT / (name + ".onnx")
    file.write_bytes(model.SerializeToString())
    return {"sha256": digest(file), "changed": changed, "budget": budget(model)}


def capture():
    ROOT.mkdir(exist_ok=True, parents=True, mode=0o700)
    OUT.mkdir(exist_ok=True, parents=True)
    start = initial()
    meta = export("start", start)
    net = Detector(KEY, file=ROOT / "start.onnx")
    net.net = Capture(net.net)
    _, scales = layout(load_graph(KEY))
    undo = inverse(start)
    data = {}
    tic = perf_counter()
    folder = ROOT / "val"
    folder.mkdir(exist_ok=True)
    with ZipFile(VAL) as z:
        for i, name in enumerate(names("val")):
            img = decode(z.read("WIDER_val/images/" + name))
            boxes = net(img)
            data[name] = boxes[:, [0, 1, 2, 3, -1]].copy()
            raw = cache.flatten(net.net.outputs)
            ids = np.flatnonzero(raw[:, :2].max(1) > 0.005)
            base = explicit(raw[ids], ids, scales, undo)
            _, params = cache.tensor(img)
            np.savez(folder / f"{i:04}.npz", idx=ids, raw=base[:, :10], params=params)
            if i % 512 == 0:
                print(i, round(perf_counter() - tic, 1), flush=True)
    meta["ap"] = evaluate(data)
    meta["images"] = len(data)
    np.savez(ROOT / "start_val.npz", **data)
    (OUT / "start.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta, flush=True)


if __name__ == "__main__":
    capture()
