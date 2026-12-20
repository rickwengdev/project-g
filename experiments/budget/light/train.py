"""Development labels in the local frame of each proposal."""

import numpy as np

from experiments.robust.data import truth
from experiments.single.head import (
    LEVEL,
    STEP,
    XY,
    decode,
    features,
    layout,
    load_graph,
)
from experiments.single.learn import matches

from .cache import DATA, KEY, load


def samples(domain):
    gt = truth(domain, "fit")
    _, scales = layout(load_graph(KEY))
    rows = []
    for name, params, raw, ids in load(domain, "fit"):
        score = raw[:, :2].ravel()
        if not len(score):
            continue
        _, keep = decode(raw, ids, params, True)
        selected = np.union1d(keep, np.flatnonzero(score > 0.15))
        if not len(selected):
            continue
        idx = selected // 2
        anchors = selected % 2
        cell = ids[idx]
        step = STEP[cell, None]
        level = LEVEL[cell]
        center = XY[cell].astype(float)
        dist = raw[:, 2:10].reshape(-1, 4)[selected] * step
        ratio, x, y = params
        pred = np.column_stack(((center - dist[:, :2] - (x, y)), dist[:, :2] + dist[:, 2:])) / ratio
        boxes, valid = gt[name]
        iou, target = matches(pred, np.column_stack((boxes, valid)))
        lt = target[:, :2] * ratio + (x, y)
        rb = lt + target[:, 2:4] * ratio
        err = (np.column_stack((center - lt, rb - center)) - dist) / (step * scales[level, None])
        f = features(raw[idx], level, scales)
        rows.append(
            np.column_stack(
                (
                    f,
                    err,
                    level,
                    anchors,
                    iou,
                    target[:, 4],
                    np.isin(selected, keep),
                    ratio / (step * scales[level, None]),
                    target[:, 3],
                    score[selected],
                )
            )
        )
    return np.vstack(rows)


if __name__ == "__main__":
    for d in ("wider", "ufdd"):
        train = samples(d)
        np.save(DATA / (d + "_train.npy"), train)
        for stride in range(3):
            for anchor in range(2):
                arr = train[(train[:, 35] == stride) & (train[:, 36] == anchor)]
                b = 2 + 4 * anchor
                for minconf in (0.05, 0.5):
                    mask = (arr[:, 42] >= minconf) & (arr[:, 39] == 1)
                    ok = arr[mask & (arr[:, 37] > 0.38) & (arr[:, 38] == 1)]
                    if not len(ok):
                        continue
                    xy = (ok[:, 33:35] - ok[:, 31:33]) / 2
                    wh = ok[:, 33:35] + ok[:, 31:33]
                    norm = ok[:, b : b + 2] + ok[:, b + 2 : b + 4]
                    print(
                        d,
                        stride,
                        anchor,
                        minconf,
                        len(arr),
                        mask.sum(),
                        len(ok),
                        np.round(np.median(np.c_[xy / norm, wh / norm], axis=0), 3),
                        flush=True,
                    )
