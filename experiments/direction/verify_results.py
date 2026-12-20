"""Recheck blind overall AP using a global sorted list instead of per-cluster histograms."""

import json

import numpy as np

from .base import OUT
from .blind import ARMS, labels, ufdd, unused
from .followup import CONTROLS
from .metrics import independent
from .rescore import audited, fresh_set
from .units import pixels


def direct(pred, gt):
    denominator = 0
    data = []
    negative = 0
    with_fp = 0
    for name, (truth, valid) in gt.items():
        denominator += valid.sum()
        selected = pred[name].astype("d")
        if not len(selected):
            continue
        tp = np.zeros(len(selected), bool)
        include = np.ones(len(selected), bool)
        if not len(truth):
            n = int((selected[:, 4] >= 0.5).sum())
            negative += n
            with_fp += int(n > 0)
        else:
            x, y, w, h = selected[:, :4].T
            a, b, c, d = truth.astype("d").T
            width = np.maximum(0.0, np.minimum((x + w)[:, None], a + c) - np.maximum(x[:, None], a) + 1)
            height = np.maximum(0.0, np.minimum((y + h)[:, None], b + d) - np.maximum(y[:, None], b) + 1)
            inter = width * height
            iou = inter / (((w + 1) * (h + 1))[:, None] + (c + 1) * (d + 1) - inter).clip(1.0e-12)
            best = np.argmax(iou, axis=1)
            detected = set()
            for j in np.flatnonzero(iou.max(1) >= 0.5):
                obj = best[j]
                if not valid[obj]:
                    include[j] = False
                elif obj not in detected:
                    tp[j] = True
                    detected.add(obj)
        data.append(np.column_stack([selected[:, 4], tp, include]))
    rows = np.vstack(data)
    scores, hits, kept = rows[np.argsort(-rows[:, 0], kind="stable")].T
    norm = (scores - scores[-1]) / (scores[0] - scores[-1])
    rank = np.searchsorted(-norm, np.arange(1, 1001) / 1000 - 1, side="right")
    found = np.r_[0, hits.cumsum()][rank]
    proposed = np.r_[0, kept.cumsum()][rank]
    prec = np.maximum.accumulate((found / proposed.clip(1))[::-1])[::-1]
    ap = np.diff(np.r_[0, found]) @ prec / denominator
    view = scores >= 0.5
    return {
        "ap50": float(ap),
        "target_count": int(denominator),
        "correct_at_half": int(hits[view].sum()),
        "false_at_half": int(kept[view].sum() - hits[view].sum()),
        "fp_in_empty_at_half": negative,
        "empty_images_with_fp_at_half": with_fp,
    }


def run():
    keys, seen = unused()
    truth = labels()
    sets = {
        "ufdd": ufdd(seen)[1],
        "fresh": fresh_set(seen.copy())[0],
        "unused": {n: (truth[n][:, :4].astype("d"), truth[n][:, 4] == 0) for n in keys},
    }
    report = {}
    for split, gt in sets.items():
        stats = json.loads((OUT / (split + ".json")).read_text())
        arms = CONTROLS if split == "fresh" else ARMS[split]
        mapping = {"balanced": "selected", "selected": "first"} if split == "fresh" else {}
        stream = ((mapping.get(k, k), audited(split, k)) for k in arms)
        repeated = independent(stream, gt, split != "unused")
        if any(stats[k] != v for k, v in repeated.items()):
            raise ValueError("Cannot reproduce " + split)
        if split != "unused":
            gt = pixels(gt)
        record = {}
        for k in arms:
            y = direct(audited(split, k), gt)
            name = {"balanced": "selected", "selected": "first"}.get(k, k) if split == "fresh" else k
            actual = stats["results"][name]["overall"]["ap"]
            if abs(y["ap50"] - actual) > 1.0e-9:
                raise ValueError((split, k, y["ap50"], actual))
            record[k] = y
        report[split] = record
    (OUT / "holdout_check.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
