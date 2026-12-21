"""Verify both FP32 coordinate orders from one graph with DFL outputs.

Only the additional YOLO12-L used the fused subtraction in its diagnostic
adapter. Recreate the original six columns and the complete diagnostic input
from the same forward, requiring exact equality to each archived record.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import onnx

from engine import cv2, letterbox
from experiments.adapt import core
from experiments.frontier.runtime import Session

from ..common import digest, save
from . import diagnostic as probe
from . import panels, run

K = core.EXTRA
ROOT = run.REPORT / "rounding"
HERE = Path(__file__).resolve()


def network():
    graph = core.distribution.checked(core.FILES[K])
    for i, side in enumerate((80, 40, 20)):
        key = f"model.model.21.cv2.{i}.2.bias"
        (node,) = [
            n for n in graph.graph.node if n.op_type == "Conv" and n.input[-1] == key
        ]
        graph.graph.output.append(
            onnx.helper.make_tensor_value_info(
                node.output[0], onnx.TensorProto.FLOAT, [1, 64, side, side]
            )
        )
    with tempfile.TemporaryDirectory(dir=core.ROOT) as tmp:
        file = Path(tmp) / "probe.onnx"
        onnx.save(graph, file)
        return Session(K, 640, True, file=file)


def reconstruct(net, im):
    canvas, r, x, y = letterbox(im, 640, 114)
    p, *logits = net.run(cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True))
    idx = np.flatnonzero(p[0, 4] > 0.05)
    a = np.empty((len(idx), 71), dtype="f")
    a[:, :5] = p[0].T[idx]
    a[:, 5] = np.searchsorted([6400, 8000], idx, side="right")
    b = a[:, :6].copy()
    # Original deployment: subtract the half-extent before padding.
    b[:, :2] -= 0.5 * b[:, 2:4]
    b[:, :2] -= (x, y)
    b[:, :4] /= r
    # Auxiliary model diagnostic: combine the two terms before casting.
    a[:, :2] -= 0.5 * a[:, 2:4] + [x, y]
    a[:, :4] /= r
    a[:, 6] = (8 << a[:, 5].astype(int)) / r
    for i, off in enumerate((0, 6400, 8000)):
        sel = a[:, 5] == i
        a[sel, 7:] = logits[i].reshape(64, -1)[:, idx[sel] - off].T
    return a, b


def identity(s):
    return {
        "verify": digest(HERE),
        "probe_code": digest(probe.__file__),
        "probe": digest(probe.path(K, s)),
        "source": digest(run.file(K, s)),
        "model": digest(core.FILES[K]),
        "lock": digest(panels.GATE),
    }


def checked(s):
    import json

    p = ROOT / (s + ".json")
    return p.is_file() and json.loads(p.read_text())["digests"] == identity(s)


def gather():
    entry = run.opened()["models"][K]
    net = network()
    for s in panels.SPLITS:
        if checked(s):
            continue
        six, _, _ = run.predictions(K, s, entry)
        diag = probe.read(K, s)
        total = count = 0
        maximum = 0.0
        seen = set()
        for name, im in panels.images(s):
            a, b = reconstruct(net, im)
            if (
                name in seen
                or a.shape != diag[name].shape
                or b.shape != six[name].shape
                or a.tobytes() != diag[name].tobytes()
                or b.tobytes() != six[name].tobytes()
            ):
                raise ArithmeticError(("Unreproduced DFL result", s, name))
            diff = abs(a[:, :6] - b)
            assert not diff[:, 2:].any()
            maximum = max(maximum, float(diff.max(initial=0.0)))
            total += len(a)
            count += int(np.any(diff > 0, axis=1).sum())
            seen.add(name)
        if seen != set(diag) or seen != set(six):
            raise ValueError("DFL membership drift")
        save(
            ROOT / (s + ".json"),
            {
                "digests": identity(s),
                "matched_both_byte_for_byte": True,
                "rows": total,
                "different_center_subtractions": count,
                "max_px": maximum,
                "images": len(seen),
            },
        )
        print("both variants exact", s, total, count, maximum, flush=True)


if __name__ == "__main__":
    gather()
