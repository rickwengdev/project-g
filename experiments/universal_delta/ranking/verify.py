"""Independent finite checks against the original WIDER FP64 assignment."""

from fractions import Fraction as Q
from time import perf_counter

import numpy as np

from experiments.frontier.wider_ap import annotations
from experiments.selective.public import pg_metrics as pg
from experiments.selective.public import results

from ..face import public_report as pub
from . import events


def reference(boxes, targets, axis, d, iou):
    truth = []
    for t, valid in targets:
        moved = t.astype("d")
        moved[:, axis] += float(d)
        truth.append((moved, valid))
    indices = pg.bins(np.concatenate([p[:, 4] for p in boxes]))
    tags = np.concatenate(
        [pg.marks(p, t)[:, int(iou == 75)] for p, t in zip(boxes, truth, strict=True)]
    )
    bits = pg.matrix(tags)
    hist = np.column_stack(
        [np.bincount(indices, weights=x, minlength=1000) for x in bits.T]
    )
    return 100 * pg.integrate(hist, sum(m.sum(0) for _, m in targets))


def example():
    raw = results.read_evidence("y7", boxes=True)
    gt = annotations()
    boxes = list(pub.recover(raw, list(gt)).values())
    targets = list(gt.values())
    for axis in range(2):
        t = perf_counter()
        f, meta = events.sweep(boxes, targets, axis=axis, radius=2, iou=75)
        print("sweep", axis, meta, perf_counter() - t, flush=True)
        for v in [0, -1, -0.5, 0.5, 1]:
            point = reference(boxes, targets, axis, Q(v), 75)
            np.testing.assert_allclose(point, f.at(Q(v)), atol=1.0e-9, rtol=0)
            print("crosscheck", axis, v, point.round(5), flush=True)


if __name__ == "__main__":
    example()
