"""Equal-budget follow-up on the strongest local no-landmark detector."""

import hashlib
import json
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from dataset import decode
from experiments.frontier.collect import Detector
from experiments.frontier.wider_ap import LEVELS, cached, evaluate

from . import cache
from .ablation import compare
from .audit import audit
from .center import choose, project, scale
from .dataset import LOCAL, OUT, VAL, names
from .deploy import artifact
from .head import decode as decode_cells
from .head import explicit, fold, identity, layout, load_graph
from .learn import collect_train

KEY = "scrfd34plain"
PREFIX = KEY + "_center"


def train():
    cache.collect(KEY, ("fit", "dev"))
    data = collect_train(KEY, extended=True)
    candidates = {}
    runs = {}
    for label in ("full", "unrestricted", "bias"):
        op = project(KEY, data, label)
        best, grid = choose(KEY, op)
        candidates[label] = op
        runs[label] = {"selection": best, "grid": grid}
        print(label, best, flush=True)
    label = max(("full", "unrestricted"), key=lambda k: runs[k]["selection"]["objective"])
    winner = runs[label]["selection"]
    simple = runs["bias"]["selection"]
    x, y = winner["x"], winner["y"]
    chosen = candidates[label]
    arms = {
        "original": scale(chosen, 0, 0),
        "selected": scale(chosen, x, y),
        "horizontal": scale(chosen, x, 0),
        "vertical": scale(chosen, 0, y),
        "tuned_bias": scale(candidates["bias"], simple["x"], simple["y"]),
    }
    for k, op in candidates.items():
        arms[k] = scale(op, x, y)
    for k in ("own", "without_neighbor_logit", "without_neighbor_geometry"):
        arms[k] = scale(project(KEY, data, k, signed=label == "unrestricted"), x, y)
    for arm in arms.values():
        if np.any(arm[:, 10:30]) or not np.all(arm[:, :, :2] == identity()[:, :2]):
            raise ValueError("Landmark dependency or changed scores")
    model = fold(KEY, arms["selected"])
    artifact(KEY, "center").write_bytes(model.SerializeToString())
    np.savez(LOCAL / f"{PREFIX}_maps.npz", **arms)
    report = {"samples": len(data), "chosen": label, "selection": winner, "runs": runs}
    (OUT / f"{PREFIX}_selection.json").write_text(json.dumps(report, indent=2) + "\n")
    print("frozen", label, winner, flush=True)


def inverse(op):
    out = np.stack([identity()] * 3)
    for i, mat in enumerate(op.astype("d")):
        if np.any(mat[10:30]) or not np.array_equal(mat[:, :2], identity()[:, :2]):
            raise ValueError("Expected a score-preserving two-head map")
        if np.linalg.cond(mat[:10]) > 10:
            raise ValueError("Ill-conditioned channel transform")
        inv = np.linalg.inv(mat[:10])
        out[i, :10] = inv
        out[i, -1] = -mat[-1] @ inv
    return out


class Capture:
    """Save already-computed outputs for diagnostics only. Timing uses the original runner."""

    def __init__(self, session):
        self.session = session

    def run(self, x):
        self.outputs = self.session.run(x)
        return self.outputs


def collect():
    path = artifact(KEY, "center")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    net = Detector(KEY, file=path)
    net.net = Capture(net.net)
    _, scales = layout(load_graph(KEY))
    with np.load(LOCAL / f"{PREFIX}_maps.npz") as f:
        arms = dict(f)
    undo = inverse(arms["selected"])
    unique = []
    routes = {}
    for label, op in arms.items():
        existing = next((n for n in unique if np.array_equal(op, arms[n])), None)
        routes[label] = existing or label
        if existing is None:
            unique.append(label)
    diagnostics = {k: {} for k in unique}
    stored = {}
    start = perf_counter()
    with ZipFile(VAL) as z:
        for i, name in enumerate(names("val")):
            img = decode(z.read("WIDER_val/images/" + name))
            # Actual deployment uses exactly one model call and the frontier decoder.
            rows = net(img)
            stored[name] = rows[:, [0, 1, 2, 3, -1]].copy()
            dense = cache.flatten(net.net.outputs)
            ids = np.flatnonzero(dense[:, :2].max(1) > 0.05)
            base = explicit(dense[ids], ids, scales, undo)
            _, roi = cache.tensor(img)
            for k in unique:
                block = explicit(base, ids, scales, arms[k])
                diagnostics[k][name] = decode_cells(block, ids, roi)
            if i % 512 == 0:
                print(KEY, i, round(perf_counter() - start, 1), flush=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Model changed during inference")
    np.savez(LOCAL / f"{PREFIX}_val.npz", digest=digest, **stored)
    # Endpoints always come from actual, independent ONNX executions.
    original = cached(KEY + "_640")
    errors = {}
    for label, pred in [("original", original), ("selected", stored)]:
        replay = evaluate(diagnostics[routes[label]])
        real = evaluate(pred)
        errors[label] = {k: 100 * (real[k] - replay[k]) for k in LEVELS}
        if any(abs(v) > 0.003 for v in errors[label].values()):
            raise ValueError("Replay diverged from actual deployment")
    folder = LOCAL / f"{PREFIX}_replay"
    folder.mkdir(exist_ok=True)
    for k, values in diagnostics.items():
        np.savez(folder / f"{k}.npz", **(original if k == "original" else values))
    (folder / "routing.json").write_text(json.dumps(routes))
    (OUT / f"{PREFIX}_recovery.json").write_text(json.dumps(errors, indent=2) + "\n")
    compare(KEY, "center")
    audit(KEY, "center")


if __name__ == "__main__":
    train()
    collect()
