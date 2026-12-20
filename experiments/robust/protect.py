"""Exploratory follow-up. Penalize large positive drift, preserve a geometric scale prior."""

import json

import numpy as np
import onnx
from onnx import numpy_helper
from scipy.special import expit, logit

from experiments.single.audit import budget, verify_graph
from experiments.single.head import LEVEL, decode, features, fold, layout, load_graph
from experiments.single.sweep import dev_ap

from .data import OLD, OUT, ROOT, digest
from .head import KEY, ZERO, compose, motion
from .learn import DOMAINS, center, frames, samples
from .selection import labels

PENALTIES = (0.0, 0.5, 3.0, 16.0)
GAINS = (0.05, 0.075, 0.10, 0.125, 0.15)
SIZE = (0.0, 0.5, 1.0, 1.5, 2.0)


def prior():
    with np.load(OLD / "followup.npz") as f:
        return f["balanced"] - f["motion_only"]


def shield(data, raw, penalty):
    # Solve a proximal quadratic around the first ranker, only using fit positives.
    # Source and auxiliary domains carry equal covariance mass.
    x, proj = center(np.vstack(data), 512)
    cov = np.zeros((512, 512))
    offset = 0
    for d in data:
        good = (d[:, 515] > 0) & (d[:, 517] >= 25) & (d[:, 514] > 0.55)
        h = x[offset : offset + len(d)][good]
        w = expit(d[good, 512].astype("d")) ** 2
        cov += (h.T * w) @ h / (2 * w.sum())
        offset += len(d)
    v = np.linalg.solve(np.eye(512) + penalty * cov, raw[0, :512])
    out = ZERO.copy()
    out[:, :512] = v
    out[:, 512:] = -(proj @ v)
    return out


def assess(domain, filters):
    params = [(j, g, b) for j in range(len(filters)) for g in GAINS for b in SIZE] + [
        (0, 0.0, 0.0),
        (0, 0.0, 1.0),
    ]
    labels_h = [50, 25, 10] if domain == "wider" else [0, 10]
    counts = np.zeros(len(labels_h))
    results = {k: [] for k in params}
    bad = {k: 0 for k in params}
    _, scales = layout(load_graph(KEY))
    size = prior()[0, :, :2]
    taps = np.stack(filters, axis=1)
    for raw, moved, idx, roi, x, (gt, valid) in frames(domain, "dev"):
        mask = valid[:, None] & (gt[:, 3:4] >= labels_h)
        counts += mask.sum(0)
        s = logit(raw[:, :2].clip(1e-12, 1 - 1e-7))
        cov = (x.astype("f") @ taps[:, :, :512].reshape(-1, 512).T).reshape(len(s), 2, -1)
        cov += s[:, :, None] * taps[:, :, 512] + taps[:, :, 513]
        shift = features(np.pad(raw, ((0, 0), (0, 20))), LEVEL[idx], scales) @ size
        for key in params:
            j, g, b = key
            moved[:, :2] = expit(s + g * cov[:, :, j] + b * shift) if g or b else raw[:, :2]
            pred = decode(moved, idx, roi)
            if not len(pred):
                continue
            keep, hit = labels(pred, gt, mask)
            if not len(gt):
                bad[key] += int(pred[0, 4] >= 0.5)
            results[key].append(np.column_stack([pred[:, 4], keep, hit]))
    out = {}
    for k, arr in results.items():
        data = np.vstack(arr)
        ap = []
        for j, total in enumerate(counts):
            valid = data[data[:, 1 + j] > 0]
            ap.append(float(dev_ap(valid[:, 0], valid[:, 1 + j + len(counts)], total)))
        out[k] = ap + [bad[k]]
    return out


def merged(weights, size):
    # Add the previous size prior in filter space, no extra activation consumer.
    net = compose(weights)
    ref = fold(KEY, motion())
    groups, _ = layout(ref)
    names = groups[0][0]
    change = fold(KEY, motion() + prior())
    tables = [{t.name: t for t in m.graph.initializer} for m in [ref, change, net]]
    for name in names:
        a, b, c = [numpy_helper.to_array(table[name]).astype("d") for table in tables]
        tables[2][name].CopyFrom(numpy_helper.from_array((c + size * (b - a)).astype("f"), name))
    onnx.checker.check_model(net)
    if any("stride_cls" not in k for k in verify_graph(ref, net)):
        raise ValueError("Regression changed")
    return net


def train():
    data = [samples(k) for k in DOMAINS]
    with np.load(ROOT / "frozen.npz") as f:
        raw = f["h1q1d1"] / 0.15
    filters = [shield(data, raw, p) for p in PENALTIES]
    w, u = [assess(k, filters) for k in DOMAINS]
    wref = np.maximum(w[0, 0.0, 0.0][:3], w[0, 0.0, 1.0][:3])
    uref = u[0, 0.0, 0.0]
    runs = []
    for k in w:
        delta = 100 * (np.array(w[k][:3]) - wref)
        benefit = 100 * (u[k][0] - uref[0])
        # Prefer a genuine improvement in both development panels, with a
        # lower bound on the worst height group and a cost for empty-frame FPs.
        utility = 3 * delta.min() + delta.mean() + 0.25 * benefit - 0.012 * (u[k][-1] - uref[-1])
        allowed = bool(k[1] and benefit > 0 and u[k][-1] <= uref[-1])
        runs.append(
            {
                "p": PENALTIES[k[0]],
                "gain": k[1],
                "size": k[2],
                "wider": w[k],
                "ufdd": u[k],
                "ok": allowed,
                "utility": float(utility),
            }
        )
    choice = max((r for r in runs if r["ok"]), key=lambda r: r["utility"])
    print(choice, "baselines", wref, uref, flush=True)
    j = PENALTIES.index(choice["p"])
    g, b = choice["gain"], choice["size"]
    cases = {
        "protected": (filters[j] * g, b),
        "no_prior": (filters[j] * g, 0.0),
        "no_shield": (filters[0] * g, b),
        "prior_only": (ZERO, b),
        "no_both": (filters[0] * g, 0.0),
    }
    report = {}
    for k, (f, s) in cases.items():
        net = merged(f, s)
        path = ROOT / f"{k}.onnx"
        path.write_bytes(net.SerializeToString())
        report[k] = {"sha256": digest(path), "budget": budget(net)}
    np.savez(ROOT / "protected_filters.npz", **{k: f for k, (f, s) in cases.items()})
    (OUT / "protected.json").write_text(
        json.dumps(
            {
                "selection": choice,
                "grid": runs,
                "models": report,
                "scale": {k: s for k, (f, s) in cases.items()},
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    train()
