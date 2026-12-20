"""Optional geometry-conditioned score residual. Admit only with three dev wins."""

import json

import numpy as np
from scipy.special import expit, logit

from experiments.frontier.wider_ap import flags
from experiments.single.cache import chunks
from experiments.single.center import masks, proxy_ap
from experiments.single.dataset import labels
from experiments.single.head import (
    LEVEL,
    decode,
    features,
    layout,
    load_graph,
)
from experiments.single.margin import conditional

from .base import KEY, OUT, ROOT, export, source
from .fit import objective


def coefficients(data):
    rank = np.zeros((31, 2))
    size = rank.copy()
    for a in (0, 1):
        b = 2 + 4 * a
        r = data[(data[:, 36] == a) & (data[:, 38] > 0) & (data[:, 39] > 0)]
        d = r[(r[:, 37] < 0.5) | (r[:, 41] >= 10)].astype("d")
        rank[:, a] = conditional(d, [a, 1 - a, *range(b, b + 4)], a)
        size[b : b + 4, a] = 0.25
        y = d[:, b : b + 4].mean(1)
        group = np.floor(expit(d[:, a]) * 10).astype(int).clip(0, 9)
        w = 1 / np.sqrt(np.bincount(group)[group])
        size[[a, -1], a] = -np.polyfit(d[:, a], y, 1, w=w)
    return rank, size


def search(op):
    rank, size = coefficients(source())
    settings = [(g, h) for g in (0.0, 0.25, 0.5, 0.75, 1.0) for h in (-0.05, 0.0, 0.05, 0.1, 0.2)]
    deltas = np.stack([g * rank + h * size for g, h in settings], axis=1).astype("f").reshape(31, -1)
    gt = labels()
    _, scales = layout(load_graph(KEY))
    items = [[] for _ in settings]
    counts = np.zeros(3)
    for keys, rois, offsets, cells, _ in chunks(KEY, "dev"):
        for i, name in enumerate(keys):
            truth = gt[name]
            if not len(truth):
                continue
            valid = masks(truth)
            counts += valid.sum(0)
            raw = cells[offsets[i] : offsets[i + 1]]
            z = features(raw, LEVEL, scales)
            score = (z @ deltas).reshape(len(raw), len(settings), 2) + z[:, None, :2]
            ids = np.flatnonzero(score.max(axis=(1, 2)) >= logit(0.05) - 1e-5)
            values = z[ids] @ op[0]
            values[:, 2:] *= scales[LEVEL[ids], None]
            score = expit(score[ids])
            for j, setting in enumerate(settings):
                values[:, :2] = raw[ids, :2] if setting == (0.0, 0.0) else score[:, j]
                pred = decode(values, ids, rois[i])
                if not len(pred):
                    continue
                keep, hits = flags(pred, truth[:, :4], valid)
                items[j].append(np.column_stack([pred[:, 4], keep, hits]))
    scores = {pair: proxy_ap(v, counts) for pair, v in zip(settings, items, strict=True)}
    prev = json.loads((OUT / "motion.json").read_text())["height_ap"]
    ref = np.maximum(prev["start"], prev["stock"])
    allowed = [k for k, v in scores.items() if np.all(np.array(v) > ref)]
    best = max(allowed, key=lambda k: objective(scores[k], ref)) if allowed else (0.0, 0.0)
    print("dev passing", len(allowed), best, scores[best], flush=True)
    return (
        best,
        rank,
        size,
        [{"gain": k, "dev_ap": v, "objective": objective(v, ref)} for k, v in scores.items()],
    )


def run():
    with np.load(ROOT / "geometry.npz") as f:
        old = dict(f)
    best, rank, size, runs = search(old["selected"])
    g, h = best

    def add(mat, g, h):
        result = mat.copy()
        result[:, :, :2] += g * rank + h * size
        return result

    cases = {k: add(v, g, h) for k, v in old.items()}
    cases.update(
        stock=old["stock"],
        start=old["start"],
        geometry=old["selected"],
        rank_only=cases["stock"],
        no_scale_rank=add(old["selected"], g, 0),
        no_quality_rank=add(old["selected"], 0, h),
        quality_probe=add(old["selected"], 0.5, 0),
        scale_probe=add(old["selected"], 0, 0.1),
    )
    np.savez(ROOT / "maps.npz", **cases)
    decision = {
        "admission": "strictly higher all three train-dev proxies than stock and start, otherwise keep pure geometry",
        "gain": best,
        "grid": runs,
        "export": export("selected", cases["selected"]),
        "arms": list(cases),
    }
    (OUT / "selection.json").write_text(json.dumps(decision, indent=2) + "\n")


if __name__ == "__main__":
    run()
