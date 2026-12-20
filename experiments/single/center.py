"""Prediction of signed center error from reflection-invariant local geometry."""

import json

import numpy as np
from sklearn.linear_model import Ridge

from experiments.frontier.wider_ap import flags

from .cache import chunks
from .dataset import LOCAL, OUT, labels
from .head import fold, identity, layout, load_graph
from .learn import channels, mirror
from .sweep import boxes, dev_ap, sparse


def project(key, data, variant="full", *, signed=False):
    heads, _ = layout(load_graph(key))
    blocks = {}
    for group in dict.fromkeys(heads):
        op = np.zeros((31, 10))
        keep = np.isin(data[:, 35], [i for i, h in enumerate(heads) if h == group])
        for a in (0, 1):
            d = data[
                keep
                & (data[:, 36] == a)
                & (data[:, 37] >= 0.4)
                & (data[:, 38] > 0)
                & (data[:, 41] >= 10)
            ].astype("d")
            if len(d) < 100:
                continue
            use = channels(variant, a)
            if len(group) == 2:
                use = [idx for idx in use if idx < 10]
            base = 2 + 4 * a
            # Project channels onto the reflection-even subspace. A horizontal
            # offset in the sampling lattice has the SAME sign on mirrored faces.
            reflection = mirror(np.eye(42))[:31, :31]
            transform = 0.5 * (np.eye(31) + reflection)
            if signed or variant == "unrestricted":
                transform = np.eye(31)
            if variant == "equivariant":
                d = np.vstack([d, mirror(d)])
                transform = np.eye(31)
            x = d[:, :31] @ transform[:, use]
            center_error = 0.5 * (d[:, 33:35] - d[:, 31:33])
            size = d[:, base : base + 4].mean(1).clip(0.6)
            weights = d[:, 37] ** 2 / size**2
            weights /= weights.mean()
            robust = np.ones(len(d))
            for _ in range(3):
                if variant == "bias":
                    coef = np.zeros((31, 2))
                    coef[-1] = np.average(center_error, axis=0, weights=weights * robust)
                else:
                    reg = Ridge(alpha=0.002 * len(d)).fit(
                        x, center_error, sample_weight=weights * robust
                    )
                    coef = transform[:, use] @ reg.coef_.T
                    coef[-1] += reg.intercept_
                error = np.linalg.norm(center_error - d[:, :31] @ coef, axis=1) / size
                robust = np.minimum(1.0, 0.10 / np.maximum(error, 1.0e-5))
            # Move opposite distances by equal and opposite amounts.
            op[:, base : base + 2] = -coef
            op[:, base + 2 : base + 4] = coef
        blocks[group] = op.astype("f")
    return np.stack([blocks[h] for h in heads])


def masks(truth):
    return (truth[:, 4:5] == 0) & (truth[:, 3:4] >= np.array([50, 25, 10]))


def proxy_ap(items, counts):
    merged = np.vstack(items)
    result = []
    for j, total in enumerate(counts):
        ok = merged[merged[:, 1 + j] > 0]
        result.append(float(dev_ap(ok[:, 0], ok[:, 4 + j], total)))
    return result


def choose(key, op):
    _, scales = layout(load_graph(key))
    gt = labels()
    grid = {(x, y): [] for x in (0, 0.5, 1, 1.5) for y in (0, 0.5, 1, 1.5)}
    counts = np.zeros(3)
    for keys, rois, offsets, raw, _ in chunks(key, "dev"):
        for i, name in enumerate(keys):
            truth = gt[name]
            if not len(truth):
                continue
            valid = masks(truth)
            counts += valid.sum(0)
            ids, base, logits, delta = sparse(raw[offsets[i] : offsets[i + 1]], scales, op)
            for pair, store in grid.items():
                adjusted = delta.copy()
                adjusted[:, 2:] *= np.tile(pair, 4)
                pred = boxes((ids, base, logits, adjusted), rois[i], 0, 1)
                if not len(pred):
                    continue
                keep, hits = flags(pred, truth[:, :4], valid)
                store.append(np.column_stack([pred[:, 4], keep, hits]))
    results = []
    for (x, y), items in grid.items():
        ap = proxy_ap(items, counts)
        if not results:
            baseline = np.array(ap)
        diff = np.array(ap) - baseline
        objective = diff[2] + np.minimum(diff[:2], 0).sum()
        results.append({"x": x, "y": y, "ap": ap, "objective": float(objective)})
    return max(results, key=lambda r: r["objective"]), results


def scale(op, x, y):
    adj = op.copy()
    adj[:, :, 2:] *= np.tile([x, y], 4)
    return adj + identity()


def run(key):
    data = np.load(LOCAL / f"{key}_extended.npy")
    op = project(key, data)
    best, runs = choose(key, op)
    print(key, runs[0], best, flush=True)
    x, y = best["x"], best["y"]
    variants = {
        "original": scale(op, 0, 0),
        "selected": scale(op, x, y),
        "horizontal": scale(op, x, 0),
        "vertical": scale(op, 0, y),
        "unit": scale(op, 1, 1),
        "unit_horizontal": scale(op, 1, 0),
        "unit_vertical": scale(op, 0, 1),
    }
    for name in (
        "own",
        "without_landmarks",
        "without_neighbor_geometry",
        "without_neighbor_logit",
        "bias",
        "equivariant",
        "unrestricted",
    ):
        alt = project(key, data, name)
        variants[name] = scale(alt, x, y)
    np.savez(LOCAL / f"{key}_center_maps.npz", **variants)
    model = fold(key, variants["selected"])
    (LOCAL / f"{key}_center.onnx").write_bytes(model.SerializeToString())
    (OUT / f"{key}_center_selection.json").write_text(
        json.dumps({"selection": best, "grid": runs}, indent=2) + "\n"
    )


if __name__ == "__main__":
    import sys

    for key in sys.argv[1:]:
        run(key)
