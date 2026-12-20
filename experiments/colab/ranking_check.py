"""Compare precision after matching the number of correct detections. No deployment threshold tuning."""

import json

import numpy as np

from experiments.frontier.wider_ap import annotations, flags

from .audit import OUT
from .benchmark import load
from .controls import baseline


def ranking(predictions, gt, level):
    parts = []
    for k, p in predictions.items():
        boxes, valid = gt[k]
        if not len(p) or not len(boxes):
            continue
        include, hit = flags(p, boxes, valid[:, level : level + 1])
        parts.append(np.column_stack((p[include[:, 0], 4], hit[include[:, 0], 0])))
    data = np.vstack(parts)
    order = np.argsort(-data[:, 0], kind="stable")
    scores, hits = data[order].T
    return scores, hits.cumsum()


def operating_point(trace, n=None):
    scores, tp = trace
    if n is None:
        boundary = 0.5
    else:
        pos = np.searchsorted(tp, n)
        if pos == len(scores):
            return None
        boundary = scores[pos]
    k = int(np.searchsorted(-scores, -boundary, side="right"))
    hits = int(tp[k - 1]) if k else 0
    return {"tp": hits, "fp": k - hits, "precision": hits / max(k, 1)}


def run():
    gt = annotations()
    snapshots = {}
    for key in ("motion", "joint", "fixed", "nodistill", "guard"):
        p = load("wider", key) if key == "guard" else baseline("wider", key)
        snapshots[key] = [ranking(p, gt, j) for j in range(3)]
    report = {}
    for i, name in enumerate(("easy", "medium", "hard")):
        goal = operating_point(snapshots["motion"][i])["tp"]
        report[name] = {"goal": goal}
        for k, t in snapshots.items():
            report[name][k] = {"at_half": operating_point(t[i]), "matched": operating_point(t[i], goal)}
    (OUT / "ranking.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
