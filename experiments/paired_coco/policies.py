"""Post-NMS updates, and the same-object paired-annotation intervention."""

import numpy as np


def iou(p, g):
    a, b = p[:, :2], g[:, :2]
    inter = np.maximum(
        0,
        np.minimum((a + p[:, 2:4])[:, None], b + g[:, 2:4]) - np.maximum(a[:, None], b),
    ).prod(2)
    return inter / np.maximum(
        p[:, 2:4].prod(1)[:, None] + g[:, 2:4].prod(1) - inter, 1.0e-15
    )


def replace(old, other, cut=0.5):
    out = old.copy()
    a = np.flatnonzero(old[:, 5] == 0)
    b = np.flatnonzero(other[:, 5] == 0)
    v = old[a]
    z = other[b]
    overlap = iou(v, z)
    ok = (overlap >= cut) & (v[:, 4, None] == z[:, 4])
    i, j = np.nonzero(ok & (ok.sum(0)[None, :] == 1) & (ok.sum(1)[:, None] == 1))
    out[a[i], :4] = z[j, :4]
    if not np.array_equal(out[:, 4:], old[:, 4:]):
        raise ArithmeticError("Membership drift")
    return out, overlap[i, j], np.max(abs(v[i, :4] - z[j, :4]), axis=1)


def learn(pred, gt):
    changes = []
    for x, t in zip(pred, gt, strict=True):
        p = x[x[:, 4] >= 0.30]
        b = t[t[:, 5] == 0]
        if not len(b) or not len(p):
            continue
        score = iou(p, b) * (p[:, 5, None] == b[:, 4])
        j = score.argmax(1)
        i = np.arange(len(p))
        take = (score[i, j] >= 0.5) & (score.argmax(0)[j] == i)
        if not take.any():
            continue
        z = b[j[take], :4]
        u = p[take, :4]
        values = np.column_stack(
            (
                (z[:, :2] - u[:, :2] + 0.5 * (z[:, 2:] - u[:, 2:])) / u[:, 2:],
                np.log(z[:, 2:] / u[:, 2:]),
            )
        )
        changes.append(values)
    n = sum(map(len, changes))
    if len(changes) < 50 or n < 100:
        raise ValueError("Insufficient support")
    raw = np.median(np.vstack(changes), axis=0)
    bound = np.array([0.02, 0.02, 0.04, 0.04])
    return {
        "frames": len(changes),
        "matches": n,
        "unbounded": raw.tolist(),
        "delta": np.clip(raw, -bound, bound).tolist(),
    }


def action(rows, delta):
    d = np.asarray(delta, "d")
    if not np.isfinite(d).all() or d.shape != (4,):
        raise ValueError("Invalid displacement")
    scale = np.exp(d[2:])
    result = []
    for x in rows:
        v = x.copy()
        if np.any(d):
            v[:, 2:4] *= scale
            v[:, :2] += d[:2] * x[:, 2:4] + 0.5 * (x[:, 2:4] - v[:, 2:4])
        result.append(v)
    return result


def supported(rows):
    return {int(v) for x in rows for v in x[x[:, 5] == 0, 4]}


def panels(ids, collections):
    reference = [collections["coco"][k] for k in ids]
    gt = {"coco": reference}
    info = {}
    for tag in ("sama", "rem"):
        target = [collections[tag][k] for k in ids]
        gt[tag] = target
        tmp = [replace(p, q) for p, q in zip(reference, target, strict=True)]
        gt[tag + "_geom"] = [t[0] for t in tmp]
        matched = np.concatenate([t[1] for t in tmp])
        distance = np.concatenate([t[2] for t in tmp])
        valid = int(sum((x[:, 5] == 0).sum() for x in reference))
        info[tag] = {
            "matches": len(matched),
            "changed": int((distance > 1.0e-8).sum()),
            "reference_valid": valid,
            "alternative_valid": int(sum((x[:, 5] == 0).sum() for x in target)),
            "coverage_pct": 100 * len(matched) / valid,
            "iou_q10_q50_q90": np.quantile(matched, [0.1, 0.5, 0.9]).tolist(),
        }
    return gt, info
