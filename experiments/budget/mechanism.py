"""Secondary, descriptive checks. The winner and test gates never consume these."""

import json
from collections import defaultdict

import numpy as np

from experiments.direction.verify_results import direct
from experiments.frontier.wider_ap import (
    LEVELS,
    annotations,
    evaluate,
    flags,
    precision_integral,
)

from .run import MODELS, OUT, SPLITS
from .study import ground_truth, read, verify


def observed(pred, gt, public):
    """Use every distinct score (including ties) instead of the 1000-bin grid."""
    nums = []
    for k, (boxes, mask) in gt.items():
        p = pred[k]
        if not public:
            mask = mask[:, None]
        if not len(p) or (public and not len(boxes)):
            continue
        if len(boxes):
            keep, tp = flags(p, boxes, mask)
        else:
            keep = np.ones((len(p), 1), bool)
            tp = np.zeros_like(keep)
        nums.append(np.column_stack((p[:, -1], keep, tp)))
    rows = np.vstack(nums)
    rows = rows[np.argsort(-rows[:, 0], kind="stable")]
    last = np.r_[rows[:-1, 0] != rows[1:, 0], True]
    counts = rows[:, 1:].cumsum(0)[last]
    kept, hit = np.split(counts, 2, axis=1)
    total = np.atleast_1d(sum(valid.sum(0) for _, valid in gt.values()))
    recall = hit / total
    precision = hit / kept.clip(1)
    stats = {}
    for i, k in enumerate(LEVELS if public else ["overall"]):
        exact = precision_integral(precision[:, i], recall[:, i])
        stats[k] = {
            "max_recall": float(recall[-1, i]),
            "ap_all_scores": exact,
            "loss_to_recall": float(recall[-1, i] - exact),
            "detected": int(hit[-1, i]),
            "truth": int(total[i]),
            "missed": int(total[i] - hit[-1, i]),
        }
    return stats


def common(a, b):
    """Keep identical final rectangles in each image including multiplicity."""
    left, right = {}, {}
    for k, x in a.items():
        y = b[k]
        ids = defaultdict(list)
        for j, r in enumerate(y):
            ids[tuple(r[:4])].append(j)
        li = []
        ri = []
        for i, r in enumerate(x):
            matches = ids.get(tuple(r[:4]))
            if matches:
                li.append(i)
                ri.append(matches.pop())
        left[k] = x[li]
        right[k] = y[sorted(ri)]
    return left, right


def analyze(s):
    public = s == "wider"
    gt = annotations() if public else ground_truth(s)

    def aps(v):
        return evaluate(v) if public else {"overall": direct(v, gt)["ap50"]}

    summary = {"raw": {}, "common": {}}
    save = {}
    for k in MODELS:
        p = read(s, k)
        summary["raw"][k] = {
            "n": sum(map(len, p.values())),
            "stats": observed(p, gt, public),
        }
        if k in ("pruned", "temperature", "geometry", "yolo"):
            save[k] = p
    for parent, arm in [("pruned", "temperature"), ("geometry", "yolo")]:
        a, b = common(save[parent], save[arm])
        n = sum(map(len, a.values()))
        old, new = aps(a), aps(b)
        before, after = observed(a, gt, public), observed(b, gt, public)
        summary["common"][arm] = {
            "parent": parent,
            "same_boxes": n,
            "fraction_of_parent": n / summary["raw"][parent]["n"],
            "ap_delta_pp": {k: (new[k] - old[k]) * 100 for k in old},
            "exact_delta_pp": {
                k: (after[k]["ap_all_scores"] - before[k]["ap_all_scores"]) * 100
                for k in old
            },
        }
    print(s, summary["common"], flush=True)
    return summary


if __name__ == "__main__":
    verify()
    report = {s: analyze(s) for s in SPLITS}
    (OUT / "mechanism.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
