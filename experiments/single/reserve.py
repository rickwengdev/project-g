"""Additional, projection-held-out check. Not an independent test of the pretrained backbone."""

import json
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from dataset import decode
from experiments.frontier.runtime import Session
from experiments.frontier.wider_ap import flags

from .cache import flatten, tensor
from .center import masks, proxy_ap
from .dataset import LOCAL, OUT, TRAIN, labels, names
from .head import decode as decode_cells
from .head import explicit, layout, load_graph


def run(key):
    gt = labels()
    _, scales = layout(load_graph(key))
    net = Session(key, 640, True)
    arms = ("original", "bias", "selected", "unrestricted", "equivariant", "own")
    with np.load(LOCAL / f"{key}_center_maps.npz") as f:
        maps = {arm: f[arm] for arm in arms}
    store = {k: [] for k in arms}
    sizes = np.zeros(3)
    start = perf_counter()
    with ZipFile(TRAIN) as z:
        for j, name in enumerate(names("reserve")):
            truth = gt[name]
            if not len(truth):
                continue
            valid = masks(truth)
            sizes += valid.sum(0)
            x, params = tensor(decode(z.read("WIDER_train/images/" + name)))
            dense = flatten(net.run(x))
            indices = np.flatnonzero(dense[:, :2].max(1) > 0.05)
            raw = dense[indices]
            for arm, op in maps.items():
                block = explicit(raw, indices, scales, op)
                # These comparisons keep the original score by construction.
                block[:, :2] = raw[:, :2]
                pred = decode_cells(block, indices, params)
                if not len(pred):
                    continue
                keep, hits = flags(pred, truth[:, :4], valid)
                store[arm].append(np.column_stack([pred[:, 4], keep, hits]))
            if j % 512 == 0:
                print(key, j, round(perf_counter() - start, 2), flush=True)
    scores = {arm: proxy_ap(items, sizes) for arm, items in store.items()}
    report = {
        "images": len(names("reserve")),
        "face_height_min_px": [50, 25, 10],
        "targets": sizes.tolist(),
        "ap": scores,
        "delta_vs_original_pp": {
            k: ((np.array(v) - scores["original"]) * 100).tolist() for k, v in scores.items()
        },
    }
    (OUT / f"{key}_reserve.json").write_text(json.dumps(report, indent=2) + "\n")
    print(key, report, flush=True)


if __name__ == "__main__":
    import sys

    for key in sys.argv[1:]:
        run(key)
