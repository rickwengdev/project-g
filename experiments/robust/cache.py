"""Trace the input of the shared detector head only while fitting and replaying."""

from time import perf_counter
from zipfile import ZipFile

import numpy as np
import onnx

from dataset import decode
from experiments.direction.base import KEY
from experiments.frontier.runtime import Session
from experiments.single.cache import tensor
from experiments.single.head import LEVEL, layout, load_graph

from .data import ROOT, sources

BS = 32
CUTOFF = 0.015


def trace():
    m = load_graph(KEY)
    groups, _ = layout(m)
    nodes = [n for n in m.graph.node if n.op_type == "Conv" and n.input[1] == groups[0][0][0]]
    if len(nodes) != 3:
        raise ValueError("Wrong head count")
    for n, h in zip(nodes, (80, 40, 20), strict=True):
        m.graph.output.append(
            onnx.helper.make_tensor_value_info(n.input[0], onnx.TensorProto.FLOAT, [1, 256, h, h])
        )
    onnx.checker.check_model(m)
    dest = ROOT / "training.onnx"
    dest.write_bytes(m.SerializeToString())
    return Session(KEY, 640, True, file=dest)


def extract(out):
    raw = np.vstack(
        [np.column_stack([out[i].reshape(-1, 2), out[i + 3].reshape(-1, 8)]) for i in range(3)]
    )
    idx = np.flatnonzero(raw[:, :2].max(1) > CUTOFF)
    hidden = []
    for i, h in enumerate((80, 40, 20)):
        x = out[6 + i][0]
        pos = idx[LEVEL[idx] == i] - (0, 6400, 8000)[i]
        y, z = np.divmod(pos, h)
        xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
        mid = x[:, y, z]
        ring = (xp[:, y, z + 1] + xp[:, y + 2, z + 1] + xp[:, y + 1, z] + xp[:, y + 1, z + 2]) * 0.25
        hidden.append(np.concatenate([mid, ring - mid], axis=0).T.astype(np.float16))
    return idx.astype(np.int16), raw[idx], np.vstack(hidden)


def collect():
    net = trace()
    for domain, part in (("ufdd", "fit"), ("wider", "fit"), ("ufdd", "dev"), ("wider", "dev")):
        dest = ROOT / domain / part
        dest.mkdir(exist_ok=True, parents=True)
        source, files = sources(domain, part)
        t = perf_counter()
        with ZipFile(source) as z:
            for start in range(0, len(files), BS):
                path = dest / f"{start:04}.npz"
                if path.exists():
                    continue
                keys = list(files)[start : start + BS]
                roi = []
                offsets = [0]
                parts = []
                for k in keys:
                    x, r = tensor(decode(z.read(files[k])))
                    row = extract(net.run(x))
                    parts.append(row)
                    roi.append(r)
                    offsets.append(offsets[-1] + len(row[0]))
                idx, raw, features = map(np.concatenate, zip(*parts, strict=True))
                if not np.isfinite(features).all():
                    raise ValueError("Bad features")
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez(f, keys=keys, roi=roi, offsets=offsets, idx=idx, raw=raw, features=features)
                tmp.replace(path)
                if start % 256 == 0:
                    print(domain, part, start, len(idx), round(perf_counter() - t, 2), flush=True)
        print("done", domain, part, len(files), round(perf_counter() - t, 2), flush=True)


if __name__ == "__main__":
    collect()
