"""Controlled diagnostic projections. No extra feature outputs in the deployment graph."""

import json
from time import perf_counter

import numpy as np
from scipy.special import expit, logit

from experiments.single.cache import tensor
from experiments.single.head import decode, layout, load_graph

from .cache import trace
from .data import OLD, ROOT
from .head import KEY, geometry, motion
from .infer import images, store


def project(out, filters):
    # Spatial averaging commutes with a channel projection. Apply it to the
    # low-dimensional responses rather than materializing all 3x3 patches.
    if not np.array_equal(filters[:, 0, :512], filters[:, 1, :512]):
        raise ValueError("The two anchors must share hidden residual filters")
    weights = filters[:, 0, :512]
    zblocks = []
    for j in range(3):
        x = out[6 + j][0]
        c, h, w = x.shape
        z = (weights[:, :256] @ x.reshape(c, -1)).reshape(len(weights), h, w)
        u = (weights[:, 256:] @ x.reshape(c, -1)).reshape(len(weights), h, w)
        pad = np.pad(u, ((0, 0), (1, 1), (1, 1)))
        z += 0.25 * (pad[:, 2:, 1:-1] + pad[:, :-2, 1:-1] + pad[:, 1:-1, 2:] + pad[:, 1:-1, :-2]) - u
        zblocks.append(z.reshape(len(weights), -1))
    raw = np.vstack(
        [np.column_stack([out[j].reshape(-1, 2), out[3 + j].reshape(-1, 8)]) for j in range(3)]
    )
    residual = np.concatenate(zblocks, axis=1)
    logits = logit(raw[:, :2].clip(1e-12, 1 - 1e-7))
    scores = expit(
        (1 + filters[:, None, :, 512]) * logits[None] + residual[:, :, None] + filters[:, None, :, 513]
    )
    return raw, scores


def collect(split):
    with np.load(ROOT / "frozen.npz") as f:
        filters = dict(f)
    routes = json.loads((ROOT / "routing.json").read_text())
    weights = np.stack(list(filters.values()))
    flow = {label: (list(filters).index(k), g) for label, (k, g) in routes.items()}
    _, scales = layout(load_graph(KEY))
    op = motion()
    net = trace()
    data = {k: {} for k in flow}
    with np.load(OLD / "followup.npz") as f:
        prior = f["balanced"]
    data["balanced_replay"] = {}
    t = perf_counter()
    for i, (key, img) in enumerate(images(split)):
        x, roi = tensor(img)
        raw, scores = project(net.run(x), weights)
        scores[list(filters).index("none")] = raw[:, :2]
        # Full map evaluation. No training sparsity cutoff during scoring.
        prev = geometry(raw, np.arange(len(raw)), scales, prior)
        data["balanced_replay"][key] = decode(prev, np.arange(len(raw)), roi)
        ids = np.flatnonzero(scores.max(axis=(0, 2)) > 0.05)
        original = raw[ids].copy()
        shifted = geometry(original, ids, scales, op)
        for label, (j, g) in flow.items():
            block = shifted if g else original
            block[:, :2] = scores[j, ids]
            data[label][key] = decode(block, ids, roi)
        if i % 512 == 0:
            print("replay", split, i, round(perf_counter() - t, 2), flush=True)
    for label, rows in data.items():
        store(split, "arm_" + label, rows)
    print("done", split, len(data), round(perf_counter() - t, 1), flush=True)


if __name__ == "__main__":
    collect("wider")
