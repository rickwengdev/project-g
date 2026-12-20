"""First-order directional calibration, folded into existing DFL regression heads."""

import json

import numpy as np
import onnx
from scipy.special import softmax

from experiments.direction.metrics import PROXIES, external_sample
from experiments.robust.data import truth
from experiments.single.learn import matches
from silicon import indexed_nms

from .capture import members
from .detector import OUT, ROOT, UPSTREAM, budget, checked, heads, source

BINS = np.arange(16, dtype="d")
TILT = BINS - BINS.mean()
DOMAINS = ("wider", "ufdd")


def read(name, domain, part):
    meta = json.loads((OUT / f"{name}.json").read_text())
    _, files = members(domain, part, meta["n_max"])
    with np.load(ROOT / f"{name}_{domain}_{part}.npz", allow_pickle=False) as f:
        if f.files != list(files):
            raise ValueError("Unexpected split")
        records = {key: f[key] for key in files}
    gt = truth(domain, part)
    return records, {key: gt[key] for key in files}


def level(data):
    return np.searchsorted([6400, 8000], data[:, 3], side="right")


def decode(data, correction=None):
    out = np.zeros((len(data), 15), "f")
    if not len(data):
        return out
    out[:, :2] = data[:, 4:6] - 0.5 * data[:, 6:8]
    out[:, 2:4] = data[:, 6:8]
    out[:, 4] = np.arange(len(data))
    out[:, -1] = data[:, 8]
    if correction is not None:
        for lev, affine in enumerate(correction):
            sel = level(data) == lev
            if not sel.any():
                continue
            z = data[sel, 9:].astype("d")
            z1 = z @ affine[:, :-1].T + affine[:, -1] + z
            p = softmax(z.reshape(-1, 4, 16), axis=2)
            p1 = softmax(z1.reshape(-1, 4, 16), axis=2)
            delta = ((p1 - p) @ BINS) * (8 << lev)
            out[sel, :2] -= delta[:, :2]
            out[sel, 2:4] += delta[:, 2:] + delta[:, :2]
    out = indexed_nms(out, 640)[:750]
    out[:, :2] -= data[0, 1:3]
    out[:, :4] /= data[0, 0]
    return out


def training(name):
    groups = []
    for domain in DOMAINS:
        rows, gt = read(name, domain, "fit")
        pieces = []
        for key, data in rows.items():
            if not len(data):
                continue
            r = decode(data)
            boxes, valid = gt[key]
            iou, label = matches(r, np.column_stack((boxes, valid)))
            take = (iou > 0.35) & (label[:, 4] > 0)
            if not take.any():
                continue
            r = r[take]
            data = data[r[:, 4].astype(int)]
            label = label[take]
            stride = (8 << level(data)) / data[:, 0]
            diff = r[:, :2] - label[:, :2]
            e = np.column_stack((diff, label[:, 2:4] - r[:, 2:4] - diff)) / stride[:, None]
            scale = np.tile(label[:, 2:4], (1, 2)) / stride[:, None]
            weight = (0.25 + 0.75 * r[:, -1]) * np.minimum(1, iou[take] / 0.6) * min(1, 32 / len(data))
            pieces.append(np.column_stack((level(data), data[:, 9:], e, scale, weight)))
        samples = np.vstack(pieces)
        samples[:, -1] /= samples[:, -1].sum()
        groups.append(samples)
    return np.vstack(groups)


def regress(samples, kind):
    maps = np.zeros((3, 64, 65), "d")
    for lev in range(3):
        a = samples[samples[:, 0] == lev]
        raw = a[:, 1:65].reshape(-1, 4, 16)
        p = softmax(raw, axis=-1)
        jac = p * (BINS - (p @ BINS)[:, :, None])
        # Centering removes the null logit axis. Features remain affine in the original logits.
        basis = np.kron(np.eye(4), np.eye(16) - np.full((16, 16), 1 / 16)) / 8
        for edge in range(4):
            g = jac[:, edge]
            y = a[:, 65 + edge]
            s = a[:, 69 + edge].clip(0.65)
            wt = a[:, -1] / s**2
            wt /= wt.sum()
            tilt = g @ TILT
            if kind == "bins":
                X = g
            elif kind == "slope":
                X = tilt[:, None]
            elif kind == "conditional":
                X = tilt[:, None] * np.column_stack((a[:, 1:65] @ basis, np.ones(len(a))))
            else:
                raise ValueError(kind)
            coeff = np.zeros(X.shape[1])
            penalty = np.eye(len(coeff)) * 0.002
            if kind == "conditional":
                penalty[:-1, :-1] *= 10
            for _ in range(4):
                robust = np.minimum(1, 0.1 * s / np.abs(y - X @ coeff).clip(1e-8))
                wtX = (wt * robust) * X.T
                coeff = np.linalg.solve(wtX @ X + penalty, wtX @ y)
            out = maps[lev, edge * 16 : edge * 16 + 16]
            if kind == "bins":
                out[:, -1] = coeff
            else:
                out[:, -1] = TILT * coeff[-1]
                if kind == "conditional":
                    out[:, :64] = np.outer(TILT, basis @ coeff[:-1])
    return maps


def metrics(preds, gt):
    score = external_sample(preds, gt, {k: 0 for k in gt}, np.ones((40, 1)))[0]
    return dict(zip(PROXIES, score.tolist(), strict=True))


def evaluate(datasets, op):
    stats = {}
    for domain, (rows, gt) in datasets.items():
        preds = {k: decode(a, op)[:, [0, 1, 2, 3, 14]] for k, a in rows.items()}
        stats[domain] = metrics(preds, gt)
    stats["mean_overall"] = float(np.mean([stats[d]["overall"] for d in DOMAINS]))
    return stats


def fold(name, op):
    graph = checked(source(name))
    if op is not None:
        params = {x.name: x for x in graph.graph.initializer}
        for b, d in zip(heads(name), op, strict=True):
            w = b.removesuffix(".bias") + ".weight"
            W = onnx.numpy_helper.to_array(params[w])
            bias = onnx.numpy_helper.to_array(params[b])
            if W.shape[0] != 64 or W.shape[2:] != (1, 1) or bias.shape != (64,):
                raise ValueError("Wrong head")
            matrix = np.eye(64) + d[:, :-1]
            W1 = (matrix @ W.reshape(64, -1)).reshape(W.shape)
            b1 = matrix @ bias + d[:, -1]
            for key, values in ((w, W1), (b, b1)):
                params[key].CopyFrom(onnx.numpy_helper.from_array(values.astype("f"), key))
    onnx.checker.check_model(graph)
    return graph


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    best = -np.inf
    selected = None
    for name in UPSTREAM:
        data = {domain: read(name, domain, "dev") for domain in DOMAINS}
        samples = training(name)
        variants = {"stock": None}
        for kind in ["slope", "bins", "conditional"]:
            op = regress(samples, kind)
            variants[kind] = op
            variants[kind + "_half"] = op * 0.5
        for kind, op in variants.items():
            key = f"{name}_{kind}"
            row = evaluate(data, op)
            results[key] = row
            print(key, *(round(row[d]["overall"] * 100, 4) for d in DOMAINS), flush=True)
            # Select on equal-domain mean, with a maximum 0.1 pp loss per domain.
            allowed = all(
                row[d]["overall"] >= results[f"{name}_stock"][d]["overall"] - 0.001 for d in DOMAINS
            )
            if allowed and row["mean_overall"] > best:
                selected = (name, kind, op)
                best = row["mean_overall"]
    name, kind, op = selected
    model = fold(name, op)
    candidate = ROOT / "candidate.onnx"
    onnx.save(model, candidate)
    params = budget(candidate)
    meta = {
        "selection": f"{name}_{kind}",
        "budget": params,
        "model_source": UPSTREAM[name][0],
        "dev": results,
    }
    (OUT / "frozen.json").write_text(json.dumps(meta, indent=2) + "\n")
    if op is not None:
        np.save(ROOT / "map.npy", op)
    print(meta["selection"], params, flush=True)


if __name__ == "__main__":
    run()
