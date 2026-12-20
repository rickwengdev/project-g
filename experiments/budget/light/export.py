"""Fold the selected corrections into two existing SCRFD-10G filters and verify."""

import json
from hashlib import sha256
from zipfile import ZipFile

import numpy as np
import onnx
from onnx import numpy_helper
from scipy.special import expit, logit

from dataset import decode
from experiments.frontier.assets import SPEC
from experiments.frontier.runtime import Session
from experiments.robust.data import sources
from experiments.single.audit import budget, verify_graph
from experiments.single.cache import flatten, tensor
from experiments.single.head import CELLS, explicit, fold, layout, load_graph

from .cache import DATA, KEY, OUT
from .eval import SCALES
from .rank import tiny
from .trace import spatial


def chosen(winner):
    geom = tiny("stock" if winner == "stock" else "blend0.75")
    rank = np.zeros(722, dtype="f")
    if winner not in ("stock", "tiny"):
        key, gain = winner.rsplit("_", 1)
        with np.load(DATA / "rank.npz") as f:
            rank = f[key] * float(gain)
    return geom, rank


def compose(geom, rank):
    model = fold(KEY, geom)
    heads, _ = layout(model)
    tensors = {t.name: t for t in model.graph.initializer}
    weight, bias = (tensors[k] for k in heads[0][0])
    w = numpy_helper.to_array(weight).astype("d")
    b = numpy_helper.to_array(bias).astype("d")
    w[0] = w[0] * (1.0 + float(rank[-2])) + rank[:-2].reshape(80, 3, 3)
    b[0] = b[0] * (1.0 + float(rank[-2])) + rank[-1]
    for t, x in ((weight, w), (bias, b)):
        t.CopyFrom(numpy_helper.from_array(x.astype("f"), t.name))
    onnx.checker.check_model(model)
    return model


def check(geom, rank, file, coreml=False):
    traced = Session(KEY, 640, coreml, file=DATA / "trace.onnx")
    deployed = Session(KEY, 640, coreml, file=file)
    errors = []
    for d in ("wider", "ufdd"):
        src, files = sources(d, "dev")
        with ZipFile(src) as z:
            for k in list(files)[:4]:
                x, _ = tensor(decode(z.read(files[k])))
                out = traced.run(x)
                raw = flatten(out[:-1])
                ref = explicit(raw, CELLS, SCALES, geom)
                patch = spatial(out[-1][0], CELLS[:6400]).reshape(6400, 720)
                if rank.any():
                    logits = logit(raw[:6400, 0].clip(1.0e-12, 1.0 - 1.0e-7))
                    ref[:6400, 0] = expit(logits * (1.0 + rank[-2]) + patch @ rank[:720] + rank[-1])
                errors.append(abs(ref - flatten(deployed.run(x))))
    diff = np.vstack(errors)
    if not np.isfinite(diff).all() or (not coreml and diff.max() > 0.0001):
        raise ValueError(f"Unexpected folding error {diff.max()}")
    return {
        name: {"mae": float(block.mean()), "max": float(block.max())}
        for name, block in [
            ("scores", diff[:, :2]),
            ("distance_stride", diff[:, 2:10]),
            ("landmarks", diff[:, 10:]),
        ]
    }


def export():
    report = json.loads((OUT / "rank.json").read_text())
    winner = report["winner"]
    geom, rank = chosen(winner)
    src = load_graph(KEY)
    model = compose(geom, rank)
    changed = verify_graph(src, model)
    assert budget(model)["conv_mac"] <= 24000000000
    path = DATA / "candidate.onnx"
    payload = model.SerializeToString()
    if path.exists() and path.read_bytes() != payload:
        raise ValueError("A different candidate was already frozen")
    path.write_bytes(payload)
    data = {
        "winner": winner,
        "sha256": sha256(payload).hexdigest(),
        "source_sha256": SPEC[KEY]["sha256"],
        "changed_only": changed,
        "budget": budget(model),
        "numerical_dev_first4_each": {},
        "dev_sparse": report["results"][winner],
    }
    print(data, flush=True)
    for backend in ("cpu", "coreml"):
        data["numerical_dev_first4_each"][backend] = check(geom, rank, path, coreml=backend == "coreml")
        print(backend, data["numerical_dev_first4_each"][backend], flush=True)
    (OUT / "lock.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    export()
