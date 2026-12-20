"""Freeze post-NMS identities to measure reranking, including a threshold-free integral."""

import json

import numpy as np

from experiments.direction.metrics import external_sample
from experiments.frontier.wider_ap import flags

from .replay import EMPTY, OUT, PANELS, ROOT, Panel


def integrals(pred, truth):
    blocks = []
    total = 0
    for k, (b, v) in truth.items():
        total += int(v.sum())
        d = pred[k]
        if not len(d):
            continue
        if not len(b):
            blocks.append(np.column_stack((d[:, 4], np.zeros(len(d)))))
        else:
            valid, tp = flags(d, b, v[:, None])
            blocks.append(np.column_stack((d[:, 4], tp[:, 0]))[valid[:, 0]])
    rows = np.vstack(blocks)
    rows = rows[np.argsort(-rows[:, 0], kind="stable")]
    last = np.flatnonzero(np.r_[np.diff(rows[:, 0]) != 0, True])
    hits = rows[:, 1].cumsum()[last]
    precision = np.maximum.accumulate((hits / (last + 1))[::-1])[::-1]
    exact = np.diff(np.r_[0, hits]) @ precision / total
    grid = external_sample(pred, truth, {k: 0 for k in truth}, np.ones((40, 1)))[0, 0]
    return np.array([grid, exact])


def evaluate(d, gate):
    p = Panel(d, "dev")
    original = p.score(EMPTY)
    scores = p.score(gate)
    base = {}
    rerank = {}
    after = {}
    for k, b, idx in p.decoded(original, False):
        base[k] = b
        after[k] = set(idx)
        moved = b.copy()
        moved[:, 4] = scores[idx]
        rerank[k] = moved[np.argsort(-moved[:, 4], kind="stable")]
    fixed = {}
    changed = 0
    for k, b, ids in p.decoded(scores, True):
        fixed[k] = b
        changed += int(after[k] != set(ids))
    # A diagnostic clamp requires an extra min and is not the exported affine model.
    conservative = {k: b for k, b, _ in p.decoded(np.minimum(scores, original), True)}
    exact = {k: b for k, b, _ in p.decoded(scores, False)}
    v = integrals(base, p.gt)
    res = {
        "baseline": v.tolist(),
        "changed_survivor_images_fixed_inputs": changed,
        "nms_survivors": sum(map(len, base.values())),
        "raised_scores_on_baseline_ids": int(((scores > original) & p.baseline).sum()),
        "lowered_scores_on_baseline_ids": int(((scores < original) & p.baseline).sum()),
    }
    for key, arm in (
        ("post_nms_ids", rerank),
        ("pre_nms_ids", fixed),
        ("normal", exact),
        ("nonincreasing_diagnostic", conservative),
    ):
        res[key + "_pp"] = (100 * (integrals(arm, p.gt) - v)).tolist()
    return res


if __name__ == "__main__":
    m = np.load(ROOT / "chosen.npy")
    results = {
        "order": ["1000_threshold_AP50", "unbinned_AP50"],
        "panels": {d: evaluate(d, m) for d in PANELS},
    }
    (OUT / "order.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results)
