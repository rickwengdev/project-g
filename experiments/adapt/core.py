"""Cross-fitted source tables and executable detector adapters."""

import json
import tempfile
from pathlib import Path

import numpy as np
import onnx

from engine import cv2, letterbox
from experiments.frontier.runtime import Session
from experiments.l4 import distribution
from experiments.l4.common import ZERO
from experiments.l4.convert import transform
from experiments.l4.registry import ADAPTERS, family, trained
from experiments.l4.registry import FILES as PREVIOUS
from experiments.robust.data import digest

from . import prior, project
from .rules import mix

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
OUT = BASE / "reports/adapt"
ROOT = BASE / "data/adapt"
LOCK = OUT / "freeze.json"
PLAN = json.loads((HERE / "protocol.json").read_text())
EXTRA = "yolo12l"
URL = "https://huggingface.co/mobilint/YOLO12l-face/resolve/282331ba7d2cce4024076ed1af4e24c88d5a01bf/yolo12l-face.onnx"
SHA = "de1959f477fa21471ec36173f3e0b4e3c9dee179aa20d0e461645bb963f51c1b"
FILES = {**PREVIOUS, EXTRA: ROOT / "yolo12l-face.onnx"}
ORIGINAL = sorted(set(PREVIOUS) - {"y5p"})
FAMILIES = sorted({family(k) for k in ORIGINAL})
DIRECT = ("pure", "adapt")


def layout(k):
    # The additional 12l has the same decoder and output tensor names.
    return "yolo12s" if k == EXTRA else k


def target(k, label):
    return FILES[k] if label == "base" else ROOT / "weights" / f"{k}_{label}.onnx"


def capture(k, coreml=True, path=None):
    if k != EXTRA or path is not None:
        return ADAPTERS[layout(k)].capture(layout(k), coreml, path=path)
    graph = distribution.checked(FILES[k])
    for i, side in enumerate((80, 40, 20)):
        name = f"model.model.21.cv2.{i}.2.bias"
        (node,) = [
            n for n in graph.graph.node if n.op_type == "Conv" and n.input[-1] == name
        ]
        graph.graph.output.append(
            onnx.helper.make_tensor_value_info(
                node.output[0], onnx.TensorProto.FLOAT, [1, 64, side, side]
            )
        )
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        file = Path(tmp) / "probe.onnx"
        onnx.save(graph, file)
        net = Session(k, 640, coreml, file=file)

    def run(im):
        canvas, r, x, y = letterbox(im, 640, 114)
        pred, *heads = net.run(cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True))
        if pred.shape != (1, 5, 8400):
            raise ValueError(pred.shape)
        idx = np.flatnonzero(pred[0, 4] > 0.05)
        out = np.empty((len(idx), 71), "f")
        out[:, :5] = pred[0].T[idx]
        out[:, :2] -= 0.5 * out[:, 2:4] + [x, y]
        out[:, :4] /= r
        out[:, 5] = np.searchsorted([6400, 8000], idx, side="right")
        out[:, 6] = (8 << out[:, 5].astype(int)) / r
        for i, start in enumerate([0, 6400, 8000]):
            keep = out[:, 5] == i
            out[keep, 7:] = heads[i].reshape(64, -1)[:, idx[keep] - start].T
        return out

    return run


def compile_one(k, t, dest):
    m = onnx.load(FILES[k], load_external_data=False)
    transform(m, project.make_ops(m, layout(k), t))
    onnx.checker.check_model(m)
    dest.parent.mkdir(exist_ok=True, parents=True)
    onnx.save(m, dest)


def replay(k, x, t, arm="base"):
    a = layout(k)
    if arm in ("fixed_v1", "fixed_shift", "legacy_projection"):
        return ADAPTERS[a].replay(a, x, t)
    return project.replay(a, x, t)


def interval(k):
    source = ROOT.parent / "l4/rotation" / k / "anonymous.npz"
    if digest(source) != json.loads((OUT / "source_stats.json").read_text())[k]:
        raise ValueError("Source drift")
    with np.load(source) as z:
        marks = []
        for d in ("wider", "ufdd"):
            x = z[d]
            rows = []
            for i in range(3):
                a = x[(x[:, 0] == i) & (x[:, 1] >= 0.35) & (x[:, 2] >= 0.40)]
                rows.append(
                    np.median(np.log(a[:, 7:9].clip(0.2, 5)), axis=0)
                    if len(a) >= 8
                    else np.zeros(2)
                )
            marks.append(rows)
    margin = np.array([0.025, 0.05])
    return np.stack(
        [np.min(marks, axis=0) - margin, np.max(marks, axis=0) + margin], axis=2
    )


def library():
    source = json.loads((OUT / "training.json").read_text())
    if source["fit_sha256"] != digest(HERE / "learn.py") or set(
        source["experts"]
    ) != set(ORIGINAL):
        raise ValueError("Changed training inputs")
    return {
        k: {
            "x": prior.describe(k, onnx.load(FILES[k])).tolist(),
            "interval": interval(k).tolist(),
            "theta": np.median(source["experts"][k], axis=0).tolist(),
        }
        for k in ORIGINAL
    }


def fold(g, lib):
    valid = sorted(k for k in ORIGINAL if family(k) != g)
    return {
        "keys": valid,
        "group": [family(k) for k in valid],
        "features": [lib[k]["x"] for k in valid],
        "theta": [lib[k]["theta"] for k in valid],
        "intervals": [lib[k]["interval"] for k in valid],
    }


def variants(k, m, bank):
    x = prior.describe(k, m)
    pure = prior.fully_unlabeled(k, m)
    t, weights, gate = mix(x, bank)
    old = trained()["zero"]

    def mask(v, c, w, r):
        return v * np.asarray([c, c, w, w, r])

    # Descriptor permutation is fixed across folds, with the same source tables.
    rng = np.random.default_rng(PLAN["seed"])
    shuffled = dict(
        bank, features=np.asarray(bank["features"])[rng.permutation(len(bank["keys"]))]
    )
    ops = {
        "base": ZERO,
        "pure": pure,
        "pure_center": mask(pure, 1, 0, 0),
        "pure_rank": mask(pure, 0, 0, 1),
        "fixed_v1": old,
        "fixed_shift": mask(old, 1, 0, 0),
        "equal": mix(x, bank, equal=True)[0],
        "shuffle": mix(x, shuffled)[0],
        "no_trust": mix(x, bank, no_trust=True)[0],
        "no_guard": mix(x, bank, no_guard=True)[0],
        "legacy_projection": t,
        "center": mask(t, 1, 0, 0),
        "scale": mask(t, 0, 1, 0),
        "rank": mask(t, 0, 0, 1),
        "center_scale": mask(t, 1, 1, 0),
        "center_rank": mask(t, 1, 0, 1),
        "scale_rank": mask(t, 0, 1, 1),
        "adapt": t,
    }
    if list(ops) != PLAN["controls"]:
        raise ValueError(k)
    return ops, {
        "weights": weights.tolist(),
        "gate": gate.tolist(),
        "trust": prior.trust(k, m).tolist(),
        "descriptor": x.tolist(),
    }
