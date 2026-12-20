"""Extract a training-only copy of the stride-8 features before all final heads."""

from zipfile import ZipFile

import numpy as np
import onnx

from dataset import decode
from experiments.frontier.runtime import Session
from experiments.robust.data import sources
from experiments.single.cache import tensor
from experiments.single.head import layout, load_graph

from .cache import DATA, KEY, load


def trace():
    graph = load_graph(KEY)
    heads, _ = layout(graph)
    (node,) = [n for n in graph.graph.node if n.op_type == "Conv" and n.input[1] == heads[0][0][0]]
    graph.graph.output.append(
        onnx.helper.make_tensor_value_info(node.input[0], onnx.TensorProto.FLOAT, [1, 80, 80, 80])
    )
    onnx.checker.check_model(graph)
    dest = DATA / "trace.onnx"
    dest.write_bytes(graph.SerializeToString())
    return Session(KEY, 640, True, file=dest)


def spatial(x, cells):
    # NCHW -> sparse local patches in the convolution weight order.
    y, z = np.divmod(cells, 80)
    pad = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    return np.lib.stride_tricks.sliding_window_view(pad, (3, 3), axis=(1, 2))[:, y, z].transpose(
        1, 0, 2, 3
    )


def gather(net, domain, split):
    archive, files = sources(domain, split)
    dest = DATA / f"patch_{domain}_{split}.npy"
    with np.load(DATA / f"{domain}_{split}.npz") as f:
        size = int((f["ids"] < 6400).sum())
    tmp = dest.with_suffix(".npy.part")
    x = np.lib.format.open_memmap(tmp, mode="w+", shape=(size, 80, 3, 3), dtype="f2")
    n = 0
    diffs = []
    with ZipFile(archive) as z:
        for i, (name, roi, raw, ids) in enumerate(load(domain, split)):
            frame, r = tensor(decode(z.read(files[name])))
            assert np.allclose(roi, r)
            out = net.run(frame)
            keep = ids < 6400
            count = keep.sum()
            if count:
                diffs.append(abs(out[0].reshape(-1, 2)[ids[keep]] - raw[keep, :2]).max())
                x[n : n + count] = spatial(out[-1][0], ids[keep])
                n += count
            if i % 256 == 0:
                print(domain, split, i, n, max(diffs), flush=True)
    assert n == size
    del x
    tmp.replace(dest)
    print(domain, split, n, max(diffs), flush=True)


if __name__ == "__main__":
    net = trace()
    for p in ("fit", "dev"):
        for d in ("wider", "ufdd"):
            gather(net, d, p)
