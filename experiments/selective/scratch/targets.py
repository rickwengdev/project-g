"""Classical anchor supervision for the independent, labelled source-training control."""

import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from ..retrain.yv2_schema import ANCHORS, STRIDES
else:
    from yv2_schema import ANCHORS, STRIDES

A = np.asarray(ANCHORS, "f").reshape(9, 2)
S = np.repeat(STRIDES, 3)


def match(batch):
    """Unique (frame,anchor,cell) positives, deterministic nearest-centre tie break.

    batch comprises pixel-coordinate xyxy in the training canvas. Split by
    anchor scale and add precisely those two adjacent cells whose centers
    can reach this target with the published sigmoid parameterisation.
    """
    n = np.asarray([len(q) for q in batch], dtype=int)
    image = np.repeat(np.arange(len(batch)), n)
    q = np.concatenate(batch).astype("f")
    ctr = (q[:, :2] + q[:, 2:]) * 0.5
    wh = q[:, 2:] - q[:, :2]
    if (
        not np.isfinite(q).all()
        or np.any(wh <= 0)
        or np.any(ctr < 0)
        or np.any(ctr >= 640)
    ):
        raise ValueError("Invalid transformed training box")
    ratio = wh[:, None, :] / A
    penalty = np.maximum(ratio, 1.0 / ratio).max(2)
    # Wide-face detector anchors are poorly shaped for small portrait faces.
    # Keep the nearest two anchors even below the usual ratio threshold.
    order = penalty.argsort(1, kind="stable")
    shape_rank = order.argsort(1, kind="stable")
    active = ((penalty < 3.8) & (shape_rank < 6)) | (shape_rank < 2)
    ii, anchor = np.nonzero(active)
    xy = (ctr[ii] / S[anchor, None]).astype("f")
    centre = xy.astype(np.int32)
    side = np.where(xy - centre > 0.5, 1, -1)
    # Locations on the same row/column. Diagonal heads never participate.
    cells = centre[:, None, :] + side[:, None, :] * np.asarray(
        [[[0, 0], [1, 0], [0, 1]]]
    )
    count = 640 // S[anchor]
    m, c = np.nonzero((cells >= 0).all(2) & (cells < count[:, None, None]).all(2))
    cells = cells[m, c]
    offset = xy[m] - cells
    i, a = ii[m], anchor[m]
    penalty = np.abs(offset - 0.5).sum(1) + 0.6 * np.log(penalty[i, a])
    match = np.c_[
        image[i], a % 3, cells[:, 1], cells[:, 0], offset, wh[i], A[a]
    ].astype("f")
    result = []
    for j in range(3):
        mask = np.flatnonzero(a // 3 == j)
        idx = mask[np.argsort(penalty[mask], kind="stable")]
        z = match[idx]
        b, r, y, x = z[:, :4].T.astype(np.int64)
        sz = 640 // STRIDES[j]
        unique = np.unique(((b * 3 + r) * sz + y) * sz + x, return_index=True)[1]
        result.append(torch.from_numpy(np.ascontiguousarray(z[unique])))
    return result


def overlap(pred, truth):
    p, s = pred[:, :2], pred[:, 2:]
    t, z = truth[:, :2], truth[:, 2:]
    l, r = p - s / 2, p + s / 2
    a, b = t - z / 2, t + z / 2
    inter = (torch.minimum(r, b) - torch.maximum(l, a)).clamp_min(0).prod(1)
    iou = inter / (s.prod(1) + z.prod(1) - inter).clamp_min(1e-5)
    diag = (torch.maximum(r, b) - torch.minimum(l, a)).square().sum(1).clamp_min(1e-5)
    center = (p - t).square().sum(1)
    # DIoU and a smooth centre/extent distance supply gradients for small,
    # initially disjoint faces, all in pixels at the fixed evaluation scale.
    dist = (center + 0.25 * (s - z).square().sum(1) + 1e-6).sqrt()
    affinity = torch.exp(-dist / (5 + 0.28 * z.sum(1)))
    loss = 0.82 * (1 - iou + center / diag) + 0.18 * (1 - affinity)
    return iou, loss


def objective(raw, targets, progress):
    """Train localization, quality-aware objectness and the single foreground class."""
    out = []
    for j, (p, t, stride, bal) in enumerate(
        zip(raw, targets, STRIDES, (5.0, 1.5, 0.5), strict=True)
    ):
        rows = p.reshape(len(p), 3, 6, 640 // stride, 640 // stride).permute(
            0, 1, 3, 4, 2
        )
        logit = rows[..., 4].float()
        truth = torch.zeros_like(logit)
        z = torch.zeros((), device=p.device)
        loc = cls = avg = z
        if t.numel():
            b, u, y, x = t[:, :4].to(torch.long).unbind(1)
            selected = rows[b, u, y, x].float()
            val = selected[:, :4].sigmoid() * 2
            predicted = torch.cat(
                ((val[:, :2] - 0.5) * stride, val[:, 2:].square() * t[:, 8:]), 1
            )
            target = torch.cat((t[:, 4:6] * stride, t[:, 6:8]), 1)
            iou, res = overlap(predicted, target)
            quality = iou.detach().clamp(0.0, 1.0)
            avg = quality.mean()
            loc = res.mean()
            # Single face class. Localization-dependent objectness only.
            mix = 0.45 + 0.52 * min(progress * 12, 1.0)
            truth[b, u, y, x] = (1 - mix) + mix * quality
            cls = F.softplus(-selected[:, 5]).mean()
        obj = F.binary_cross_entropy_with_logits(logit, truth)
        out.append(torch.stack((0.065 * loc, 1.6 * bal * obj, 0.015 * cls, avg / 3.0)))
    terms = torch.stack(out).sum(0)
    return terms[:3].sum(), terms.detach()
