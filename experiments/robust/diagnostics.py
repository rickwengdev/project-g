"""Post hoc holdout diagnostics. They never change the frozen model or deployment threshold."""

import json

import numpy as np
from sklearn.metrics import roc_auc_score

from experiments.direction.metrics import bootstrap
from experiments.frontier.wider_ap import flags

from .data import OUT
from .evaluate import read
from .follow import labels as reserve_labels
from .panels import gt_for


def ranking(pred, gt, order):
    if set(pred) != set(gt):
        raise ValueError("Missing predictions")
    best = []
    per_box = []
    total = 0
    for k in order:
        boxes, valid = gt[k]
        total += int(valid.sum())
        p = pred[k]
        best.append(float(p[0, 4]) if len(p) else 0.0)
        if not len(p):
            continue
        if len(boxes):
            seen, hit = flags(p, boxes, valid[:, None])
            per_box.append(np.column_stack([p[seen[:, 0], 4], hit[seen[:, 0], 0]]))
        else:
            per_box.append(np.column_stack([p[:, 4], np.zeros(len(p))]))
    scores = np.stack(best)
    positive = np.array([gt[k][1].any() for k in order])
    auc = roc_auc_score(positive, scores)
    boxes = np.vstack(per_box)
    rank = np.argsort(-boxes[:, 0], kind="stable")
    hits = boxes[rank, 1].cumsum()
    target = int(np.ceil(0.60 * total))
    idx = np.searchsorted(hits, target)
    trace = None
    if idx < len(hits):
        # Include all ties, and never export this descriptive cutoff to the model.
        last = np.searchsorted(-boxes[rank, 0], -boxes[rank[idx], 0], side="right")
        trace = {
            "target": target,
            "tp": int(hits[last - 1]),
            "fp": int(last - hits[last - 1]),
            "precision": float(hits[last - 1] / last),
            "recall": float(hits[last - 1] / total),
        }
    return scores, positive, {"image_auc": float(auc), "at_recall_60": trace}


def investigate(split):
    panel = split == "extra"
    gt = reserve_labels() if panel else gt_for(split)
    labels = {
        "robust": "robust",
        "motion": "arm_motion" if not panel else "diag_motion",
        "stock": "arm_stock" if not panel else "diag_stock",
        "balanced": "balanced" if not panel else "diag_balanced",
        "yolo5m": "yolo5m",
        "yolo11m": "yolo11m",
    }
    if panel:
        labels.update(protected="protected", no_shield="diag_no_shield", no_prior="diag_no_prior")
    else:
        labels.update(no_hard="arm_g1h0q1d1", no_iou="arm_g1h1q0d1", no_domain="arm_g1h1q1d0")
    reference = "protected" if panel else "robust"
    result = {}
    table = {}
    order = sorted(gt)
    for name, key in labels.items():
        scores, positive, result[name] = ranking(read(split, key), gt, order)
        table[name] = scores
    w = bootstrap(len(gt))
    # Weighted Mann-Whitney U, half credit for ties (including no detections).
    stats = {}
    for k, scores in table.items():
        _, group = np.unique(scores, return_inverse=True)
        n = int(group.max()) + 1
        from scipy.sparse import csr_matrix

        pos = csr_matrix((positive.astype(float), (np.arange(len(group)), group)), shape=(len(group), n))
        neg = csr_matrix(
            ((~positive).astype(float), (np.arange(len(group)), group)), shape=(len(group), n)
        )
        curves = []
        for chunk in np.array_split(w, 25):
            a = (pos.T @ chunk.T).T
            b = (neg.T @ chunk.T).T
            curves.append((a * (b.cumsum(1) - 0.5 * b)).sum(1) / (a.sum(1) * b.sum(1)))
        stats[k] = np.concatenate(curves)
        np.testing.assert_allclose(result[k]["image_auc"], stats[k][0], atol=1e-10)
    for k, scores in table.items():
        delta = 100 * (stats[reference] - stats[k])
        chosen = table[reference][~positive] >= 0.5
        base = scores[~positive] >= 0.5
        result[k].update(
            auc_delta_pp=float(delta[0]),
            auc_ci95=np.percentile(delta[1:], [2.5, 97.5]).tolist(),
            empty_fp=int(base.sum()),
            empty_new=int((chosen & ~base).sum()),
            empty_removed=int((base & ~chosen).sum()),
        )
    return {"candidate": reference, "count": len(gt), "empty": int((~positive).sum()), "models": result}


if __name__ == "__main__":
    report = {panel: investigate(panel) for panel in ("oi", "ufdd", "extra")}
    (OUT / "diagnostic.json").write_text(json.dumps(report, indent=2) + "\n")
