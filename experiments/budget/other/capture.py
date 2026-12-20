"""Acquire sparse boundary logits for fit and dev on diagnostic graphs only."""

import argparse
import json
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import onnx

from dataset import decode
from engine import cv2, letterbox
from experiments.frontier.runtime import Session
from experiments.robust.data import sources

from .detector import OUT, ROOT, UPSTREAM, budget, checked, heads, source


def members(domain, part, n):
    if domain not in ("wider", "ufdd") or part not in ("fit", "dev"):
        raise ValueError("Only previously assigned fit and dev data")
    z, files = sources(domain, part)
    keys = np.random.default_rng(7189).permutation(list(files))[:n].tolist()
    return z, {k: files[k] for k in keys}


def probe(name, coreml):
    graph = checked(source(name))
    for i, bias in enumerate(heads(name)):
        (node,) = [n for n in graph.graph.node if n.op_type == "Conv" and n.input[-1] == bias]
        side = 80 >> i
        graph.graph.output.append(
            onnx.helper.make_tensor_value_info(
                node.output[0], onnx.TensorProto.FLOAT, [1, 64, side, side]
            )
        )
    dest = ROOT / f"{name}_probe.onnx"
    onnx.save_model(graph, dest)
    return Session(name, 640, coreml, file=dest)


def collect(name, net, domain, part, n, coreml):
    z, files = members(domain, part, n)
    dest = ROOT / f"{name}_{domain}_{part}.npz"
    records = {}
    start = perf_counter()
    with ZipFile(z) as archive:
        for i, (key, member) in enumerate(files.items()):
            img = decode(archive.read(member))
            canvas, r, x, y = letterbox(img, 640, 114)
            pred, *raw = net.run(cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True))
            if pred.shape != (1, 5, 8400) or not np.isfinite(pred).all():
                raise ValueError("Unexpected prediction")
            idx = np.flatnonzero(pred[0, 4] > 0.05)
            if len(idx) > 5000:
                idx = idx[np.argsort(-pred[0, 4, idx], kind="stable")[:5000]]
            logits = np.concatenate([l.reshape(64, -1) for l in raw], axis=1)[:, idx].T
            if not np.isfinite(logits).all():
                raise ValueError("Unexpected boundary logits")
            records[key] = np.column_stack(
                (np.tile([r, x, y], (len(idx), 1)), idx, pred[0].T[idx], logits)
            ).astype("f")
            if i == 7 or i % 256 == 255:
                print(name, domain, part, i + 1, round(perf_counter() - start, 1), flush=True)
    np.savez(dest, **records)
    print(
        "done",
        name,
        domain,
        part,
        len(records),
        "coreml" if coreml else "cpu",
        round(perf_counter() - start, 1),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+", choices=list(UPSTREAM))
    parser.add_argument("--coreml", action="store_true")
    parser.add_argument("--n", type=int, default=512)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in args.names:
        cost = budget(source(name))
        print(name, cost, flush=True)
        (OUT / f"{name}.json").write_text(
            json.dumps(
                {"source": UPSTREAM[name][0], "budget": cost, "coreml": args.coreml, "n_max": args.n},
                indent=2,
            )
            + "\n"
        )
        net = probe(name, args.coreml)
        for part in ("dev", "fit"):
            for domain in ("wider", "ufdd"):
                collect(name, net, domain, part, args.n, args.coreml)
