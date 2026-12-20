"""Distill robust localization and sibling-anchor score evidence into existing readouts."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .common import PANELS, ROOT
from .replay import ZERO, level, read


def match(boxes, gt, valid):
    if not len(gt):
        return np.zeros(len(boxes)), np.zeros((len(boxes), 4))
    tl = boxes[:, :2] - boxes[:, 2:4] / 2
    br = tl + boxes[:, 2:4] + 1
    lo = gt[:, :2]
    hi = lo + gt[:, 2:4] + 1
    inter = np.maximum(0, np.minimum(br[:, None], hi) - np.maximum(tl[:, None], lo)).prod(2)
    iou = inter / np.maximum((br - tl).prod(1)[:, None] + (hi - lo).prod(1) - inter, 1e-9)
    j = iou.argmax(1)
    score = iou[np.arange(len(iou)), j]
    score[(~valid[j]) & (score >= 0.35)] = -1
    return score, gt[j]


def points(domain):
    cache, truth = read("pruned", domain, "fit")
    batches = [[] for _ in range(3)]
    for k, ((r, x, y), rows) in cache.items():
        for l, item in enumerate(rows):
            det, a, i = level(item, l, cut=-3.75)
            if not len(i):
                continue
            boxes = det.astype("d")
            boxes[:, :2] -= (x, y)
            boxes[:, :4] /= r
            iou, b = match(boxes, *truth[k])
            z = item[1][i].astype("d")
            v = expit(z.reshape(-1, 3, 6)[np.arange(len(i)), a])
            # Targets in normalized centre and log-size coordinates, with the
            # local derivative of the exact YOLO decoder, including saturation.
            shift = (b[:, :2] + 0.5 * b[:, 2:] - boxes[:, :2]) / boxes[:, 2:4]
            size = np.log(b[:, 2:4].clip(0.1) / boxes[:, 2:4])
            jacxy = 2 * (8 << l) * v[:, :2] * (1 - v[:, :2]) / det[:, 2:4]
            jacwh = 2 * (1 - v[:, 2:4])
            batch = np.column_stack((a, iou, det[:, 4], z, shift, size, jacxy, jacwh))
            batches[l].append(batch[iou >= 0])
    return [np.vstack(x) for x in batches]


def geometry(mat, weight):
    good = (mat[:, 1] >= 0.40) & (mat[:, 2] > 0.05)
    b = mat[good]
    weight = weight[good] * np.sqrt(b[:, 2])
    X = b[:, 3:21].copy()
    X[:, 5::6] = 0
    feat = np.column_stack((X, np.ones(len(X))))
    scale = (np.average(feat**2, axis=0, weights=weight) + 0.25) ** 0.5
    out = []
    # A direction-dependent linear correction is fitted jointly from all
    # sibling anchors and pulled toward zero under low evidence.
    for j in range(4):
        target = b[:, 21 + j]
        reg = feat * b[:, 25 + j, None] / scale
        reg0 = 0.01 * weight.sum() + 2
        beta = np.zeros(19)
        for _ in range(6):
            error = reg @ beta - target
            robust = weight / np.maximum(1, np.abs(error) / (0.065 if j < 2 else 0.105))
            beta = np.linalg.solve(
                reg.T @ (reg * robust[:, None]) + reg0 * np.eye(19), reg.T @ (robust * target)
            )
        out.append(beta / scale)
    return np.column_stack(out)


def ranking(mat, weight, anchor):
    """Learn nonnegative sibling logit evidence. Never revive cells omitted at capture."""
    z = mat[:, 3:21][:, 4::6]
    y = (mat[:, 1] >= 0.5).astype("d")
    p = np.r_[np.eye(3)[anchor], 0.0]
    x = np.column_stack((z, np.ones(len(z))))
    # A weak prior on calibrated logits protects the small P5 sample.
    penalty = (0.018 + 100 / weight.sum()) * np.array([1, 1, 1, 0.1])
    weight = weight / weight.sum()

    def loss(v):
        pred = x @ v
        obj = (np.logaddexp(0.0, pred) - y * pred) @ weight + 0.5 * (penalty @ (v - p) ** 2)
        grad = x.T @ ((expit(pred) - y) * weight) + penalty * (v - p)
        return obj, grad

    bounds = [(0.7, 2) if i == anchor else (0, 0.5) for i in range(3)] + [(-2, 1)]
    sol = minimize(loss, p, jac=True, method="L-BFGS-B", bounds=bounds)
    if not sol.success:
        raise RuntimeError(sol.message)
    result = np.zeros(19)
    result[[4, 10, 16, 18]] = sol.x - p
    return result


def learn():
    groups = [points(d) for d in PANELS]
    geom = ZERO.copy()
    rank = ZERO.copy()
    for l in range(3):
        for anchor in range(3):
            pieces = [m[l][m[l][:, 0] == anchor] for m in groups]
            # WIDER has more anchors and closer targets. Allocate 30% of
            # aggregate training weight to the smaller UFDD domain.
            count = sum(map(len, pieces))
            w = np.concatenate(
                [np.full(len(x), count * q / len(x)) for q, x in zip((0.7, 0.3), pieces, strict=True)]
            )
            data = np.vstack(pieces)
            g = geometry(data, w)
            r = ranking(data, w, anchor)
            geom[l, :, 6 * anchor : 6 * anchor + 4] = g
            rank[l, :, 6 * anchor + 4] = r
            print(
                l,
                anchor,
                [len(a) for a in pieces],
                np.round(g[-1], 4),
                np.round(r[[4, 10, 16, 18]], 4),
                flush=True,
            )
    np.savez(ROOT / "filters.npz", geometry=geom, ranking=rank)


if __name__ == "__main__":
    learn()
