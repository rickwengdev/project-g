"""Offline-label-free geometric association across camera views of one image.

Rows are x,y,w,h,score,view_id,model_id,flip_x,scale,x0,y0,x1,y1,stride.
Coordinates are already in the original image. Box end coordinates are exclusive.
This module reads no files, no source frames and no state from previous calls.
"""

from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree


def _prepare(rows, width, height):
    a = np.asarray(rows, dtype=np.float64)
    bounds = np.asarray((width, height), dtype=np.float64)
    if not (np.isfinite(bounds).all() and np.all(bounds > 0)):
        raise ValueError("Expected finite, positive image dimensions")
    if a.size == 0 and a.shape in ((0,), (0, 14)):
        return np.empty((0, 14)), bounds
    if a.ndim != 2 or a.shape[1] != 14:
        raise ValueError("Expected [N,14] rows in image coordinates")
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite view record")
    if (
        np.any(a[:, 5:8] != np.floor(a[:, 5:8]))
        or not np.isin(a[:, 7], (0, 1)).all()
        or np.any(a[:, 8] <= 0)
        or np.any(a[:, 13] < 0)
        or np.any(a[:, 4] > 1 + 1e-6)
    ):
        raise ValueError("Invalid confidence, ID, flip, scale or stride")
    # Establish a canonical row order. Confidence resolves exact within-view copies.
    order = np.lexsort(
        (a[:, 13], -a[:, 4], a[:, 3], a[:, 2], a[:, 1], a[:, 0], a[:, 5])
    )
    a = a[order].copy()
    a[:, 4] = np.minimum(1.0, a[:, 4])
    a[:, 9:11] = np.maximum(a[:, 9:11], 0)
    a[:, 11:13] = np.minimum(a[:, 11:13], bounds)
    if np.any(a[:, 9:11] >= a[:, 11:13]):
        raise ValueError("Empty crop")
    same = a[1:, 5] == a[:-1, 5]
    if np.any(same & np.any(a[1:, 6:13] != a[:-1, 6:13], axis=1)):
        raise ValueError("Conflicting metadata for a single view")
    keep = np.r_[True, ~(same & np.all(a[1:, :4] == a[:-1, :4], axis=1))]
    a[:, 2:4] += a[:, :2]
    a[:, :2] = np.maximum(a[:, :2], a[:, 9:11])
    a[:, 2:4] = np.minimum(a[:, 2:4], a[:, 11:13])
    keep &= (a[:, 4] > 0) & np.all(a[:, 2:4] > a[:, :2], axis=1)
    return a[keep], bounds


def _nearby(mid, rad):
    if len(mid) < 2:
        return
    tree = cKDTree(mid)
    for start in range(0, len(mid), 192):
        pts = mid[start : start + 192]
        items = tree.query_ball_point(
            pts, rad[start : start + len(pts)], p=np.inf, return_sorted=False
        )
        if not len(items):
            continue
        x = np.repeat(np.arange(start, start + len(pts)), [len(q) for q in items])
        y = np.concatenate(items).astype(np.intp, copy=False)
        valid = (rad[x] > rad[y]) | ((rad[x] == rad[y]) & (x < y))
        if valid.any():
            yield x[valid], y[valid]


def _edges(a, uncertainty, visible):
    """Measure both detections only on the part seen by both cameras."""
    size = a[:, 2:4] - a[:, :2]
    mid = a[:, :2] + 0.5 * size
    area = size.prod(1)
    rad = 0.85 * size.max(1) + 2 * uncertainty
    edges = []
    for i, j in _nearby(mid, rad):
        different = a[i, 5] != a[j, 5]
        i, j = i[different], j[different]
        if not len(i):
            continue
        if visible:
            l = np.maximum(a[i, 9:11], a[j, 9:11])
            u = np.minimum(a[i, 11:13], a[j, 11:13])
            l1, r1 = np.maximum(a[i, :2], l), np.minimum(a[i, 2:4], u)
            l2, r2 = np.maximum(a[j, :2], l), np.minimum(a[j, 2:4], u)
        else:
            l1, r1 = a[i, :2], a[i, 2:4]
            l2, r2 = a[j, :2], a[j, 2:4]
        common = np.minimum(r1, r2) - np.maximum(l1, l2)
        hit = np.all(common > 0, axis=1)
        if not hit.any():
            continue
        i, j, common = i[hit], j[hit], common[hit]
        a1, a2 = (r1 - l1)[hit], (r2 - l2)[hit]
        center = 0.5 * ((l1 + r1) - (l2 + r2))[hit]
        s1, s2 = a1.prod(1), a2.prod(1)
        part = np.minimum(s1 / area[i], s2 / area[j])
        overlap = common.prod(1)
        iou = overlap / (s1 + s2 - overlap)
        sigma = (uncertainty[i] + uncertainty[j])[:, None]
        distance = np.abs(center) / (np.minimum(a1, a2) + sigma)
        shape = np.abs(np.log((a1 + 0.5 * sigma) / (a2 + 0.5 * sigma)))
        eligible = (
            (part >= 0.25)
            & (iou >= 0.28)
            & (distance.max(1) <= 0.5)
            & (shape.max(1) <= np.log(2.0))
        )
        if eligible.any():
            affinity = (
                0.55 * iou
                + 0.30 * np.exp(-4 * (distance**2).sum(1))
                + 0.15 * np.exp(-(shape**2).sum(1))
            )
            affinity *= 0.85 + 0.15 * np.sqrt(part)
            edges.append((i[eligible], j[eligible], affinity[eligible]))
    if not edges:
        empty = np.array([], dtype=np.intp)
        return empty, empty, np.array([], dtype=np.float64)
    return tuple(np.concatenate(v) for v in zip(*edges, strict=True))


def _mutual(view, i, j, q):
    """At most one reciprocal match per ordered view pair, with a tie veto."""
    if not len(i):
        return i, j, q, []
    left = np.r_[i, j]
    right = np.r_[j, i]
    score = np.r_[q, q]
    target = view[right]
    order = np.lexsort((right, -score, target, left))
    start = np.r_[
        True,
        (left[order][1:] != left[order][:-1])
        | (target[order][1:] != target[order][:-1]),
    ]
    first = np.flatnonzero(start)
    choices = order[first]
    gap = np.r_[np.diff(first), len(order) - first[-1]]
    duplicated = gap > 1
    difference = np.full(len(first), np.inf)
    difference[duplicated] = (
        score[choices[duplicated]] - score[order[first[duplicated] + 1]]
    )
    ambiguous = difference < 0.035
    bridge = []
    for pos in first[ambiguous]:
        best, second = order[pos], order[pos + 1]
        bridge.append((int(left[best]), int(right[best]), int(right[second])))
    selected = choices[~ambiguous] % len(i)
    ok = np.bincount(selected, minlength=len(i)) == 2
    return i[ok], j[ok], q[ok], bridge


def _seam_witness(left, right, edges, crop, masks):
    """A single fully observed member must explain every clipped fragment."""
    union = left | right
    if not any(not masks[c].any() and (union - {c}).issubset(edges[c]) for c in union):
        return False
    for u in left:
        for v in right:
            if v in edges[u]:
                continue
            # A missing reciprocal edge is only neutral across a true gap
            # between the cameras, with both measured sides facing the gap.
            if not any(
                (crop[u, d + 2] <= crop[v, d] and masks[u, d + 2] and masks[v, d])
                or (crop[v, d + 2] <= crop[u, d] and masks[v, d + 2] and masks[u, d])
                for d in (0, 1)
            ):
                return False
    return True


def _groups(n, view, i, j, q, cycle, crop, masks, seam):
    """Complete-link clusters. Each constituent view can vote at most once."""
    parent = list(range(n))
    sets = [{m} for m in range(n)]
    common = [set() for _ in range(n)]
    seen = [{int(z)} for z in view]
    for a, b in zip(i.tolist(), j.tolist(), strict=True):
        common[a].add(b)
        common[b].add(a)
    bridgeable = bool(cycle and seam and masks.any())
    original = [s.copy() for s in common] if bridgeable else []
    closed = 0
    for pos in np.lexsort((j, i, -q)):
        a, b = parent[i[pos]], parent[j[pos]]
        if a == b or not seen[a].isdisjoint(seen[b]):
            continue
        if cycle and not sets[b].issubset(common[a]):
            if not bridgeable or not _seam_witness(
                sets[a], sets[b], original, crop, masks
            ):
                continue
            closed += 1
        if len(sets[a]) < len(sets[b]):
            a, b = b, a
        for u in sets[b]:
            parent[u] = a
        sets[a].update(sets[b])
        sets[b].clear()
        seen[a].update(seen[b])
        seen[b].clear()
        common[a].intersection_update(common[b])
    groups = [np.array(sorted(g), dtype=np.intp) for g in sets if g]
    member = np.empty(n, dtype=np.intp)
    for g, indices in enumerate(groups):
        member[indices] = g
    return groups, member, closed


def _masked(a):
    """An internally cropped side supplies a one-sided constraint."""
    shape = a[:, 2:4] - a[:, :2]
    margin = np.minimum(0.18 * shape, np.maximum(0.75 / a[:, 8:9], 0.035 * shape))
    return np.column_stack(
        (a[:, :2] - a[:, 9:11] <= margin, a[:, 11:13] - a[:, 2:4] <= margin)
    )


def _correct(a, groups, censored, weight, transfer):
    """Estimate only the odd-in-horizontal-flip part of signed position bias.

    For a visible pair x+ = X + b / scale+, x- = X - b / scale-.
    Distinct matches provide votes in detector-pixel units. Detections
    without their opposite orientation receive a shift only under a
    supported, same-model and same-stride estimate from other groups.
    """
    center = 0.5 * (a[:, 0] + a[:, 2])
    size = a[:, 2] - a[:, 0]
    visible = ~(censored[:, 0] | censored[:, 2])
    inv = 1 / a[:, 8]
    sign = 1.0 - 2 * a[:, 7]
    changes = np.zeros(len(a))
    paired = np.zeros(len(a), dtype=bool)
    votes = defaultdict(list)
    for ids in groups:
        if len(ids) < 2:
            continue
        bins = defaultdict(list)
        for idx in ids:
            if visible[idx]:
                bins[(a[idx, 6], a[idx, 13])].append(int(idx))
        for key, indices in bins.items():
            pos = [k for k in indices if sign[k] > 0]
            neg = [k for k in indices if sign[k] < 0]
            if not pos or not neg:
                continue

            def mean(x, slots):
                return x[slots] @ weight[slots] / weight[slots].sum()

            beta = (mean(center, pos) - mean(center, neg)) / (
                mean(inv, pos) + mean(inv, neg)
            )
            if any(abs(beta) * inv[k] > 0.16 * size[k] for k in indices):
                continue
            changes[indices] = -sign[indices] * beta * inv[indices]
            paired[indices] = True
            votes[key].append(beta)
    transfer_ids = np.zeros(len(a), dtype=bool)
    if transfer:
        for (source, stride), obs in votes.items():
            if len(obs) < 4:
                continue
            v = np.asarray(obs)
            beta = float(np.median(v))
            mad = float(np.median(np.abs(v - beta)))
            if abs(beta) <= 2 * mad + 1e-6 or np.mean(v * beta > 0) < 0.8:
                continue
            ok = (
                (a[:, 6] == source)
                & (a[:, 13] == stride)
                & visible
                & (~paired)
                & (abs(beta) * inv <= 0.12 * size)
            )
            changes[ok] = -sign[ok] * beta * inv[ok]
            transfer_ids |= ok
    result = a[:, :4].copy()
    result[:, 0] += changes
    result[:, 2] += changes
    return result, int(paired.sum()), int(transfer_ids.sum())


def _edges_center(boxes, censored, weight):
    """Huber center of four edges with left/right censoring inequalities."""
    size = boxes[:, 2:] - boxes[:, :2]
    scale = 0.09 * np.tile(np.median(size, axis=0), 2)
    observed = (~censored) * weight[:, None]
    den = observed.sum(0)
    extreme = np.r_[boxes[:, :2].min(0), boxes[:, 2:].max(0)]
    mu = np.divide((observed * boxes).sum(0), den, out=extreme.copy(), where=den > 0)
    direction = np.array([1.0, 1.0, -1.0, -1.0])
    for _ in range(3):
        residual = mu - boxes
        informative = (~censored) | (residual * direction > 0)
        robust = scale / np.maximum(scale, np.abs(residual))
        effective = weight[:, None] * robust * informative
        total = effective.sum(0)
        mu = np.divide(
            (effective * boxes).sum(0), total, out=extreme.copy(), where=total > 0
        )
    return mu


def _consolidate(a, groups, member, bridge, corrected, censored, base, rerank):
    merged = np.empty((len(groups), 5))
    for g, idx in enumerate(groups):
        if len(idx) == 1:
            k = idx[0]
            merged[g, :4] = corrected[k]
            merged[g, 4] = a[k, 4]
            continue
        p = a[idx, 4]
        model = a[idx, 6]
        _, m = np.unique(model, return_inverse=True)
        peak = np.zeros(m.max() + 1)
        np.maximum.at(peak, m, p)
        # A model cannot increase its total geometric mass by adding copies.
        weights = base[idx] * peak[m] / np.bincount(m, weights=base[idx])[m]
        box = _edges_center(corrected[idx], censored[idx], weights)
        if np.any(box[2:] <= box[:2]):
            box = corrected[idx[np.argmax(p)]]
        score = float(p.max())
        if rerank:
            size = np.tile(box[2:] - box[:2], 2)
            residual = np.abs(box - corrected[idx]) / size
            valid = (~censored[idx]).sum(1)
            discrepancy = (residual * (~censored[idx])).sum(1) / np.maximum(valid, 1)
            coherence = np.exp(-(float(np.median(discrepancy) / 0.16) ** 2))
            orientations = a[idx, 7]
            paired = 0.0
            for j in range(len(peak)):
                z = m == j
                up, down = p[z & (orientations == 0)], p[z & (orientations == 1)]
                if len(up) and len(down):
                    paired = max(paired, min(up.max(), down.max()))
            scales = a[idx, 8]
            spread = min(1.0, np.log2(scales.max() / scales.min()))
            evidence = peak.sum() - score + 0.4 * paired + 0.2 * score * spread
            factor = 1 + coherence * evidence
            score = score * factor / (1 - score + score * factor)
        merged[g, :4] = box
        merged[g, 4] = score
    remove = set()
    for i, j, k in bridge:
        u, v, w = member[i], member[j], member[k]
        if u == v or u == w or v == w:
            continue
        if (
            len(groups[u]) == 1
            and min(len(groups[v]), len(groups[w])) >= 2
            and merged[u, 4] <= max(merged[v, 4], merged[w, 4])
        ):
            remove.add(int(u))
    return merged, remove


def _distinct(boxes, groups, views, remove):
    """Suppress only highly coincident residuals without a within-view witness."""
    wh = boxes[:, 2:4] - boxes[:, :2]
    lab = [set(views[x].tolist()) for x in groups]
    for i, j in _nearby(boxes[:, :2] + 0.5 * wh, wh.max(1) * 0.3):
        common = np.minimum(boxes[i, 2:4], boxes[j, 2:4]) - np.maximum(
            boxes[i, :2], boxes[j, :2]
        )
        inter = common.clip(0).prod(1)
        iou = inter / (wh[i].prod(1) + wh[j].prod(1) - inter)
        for u, v in zip(i[iou >= 0.70], j[iou >= 0.70], strict=True):
            if u in remove or v in remove or not lab[u].isdisjoint(lab[v]):
                continue
            if boxes[u, 4] < boxes[v, 4] or (boxes[u, 4] == boxes[v, 4] and u > v):
                u, v = v, u
            remove.add(int(v))
    return remove


def solve(
    rows,
    width,
    height,
    *,
    cycle=True,
    censor=True,
    direction=True,
    transfer=True,
    rerank=True,
    seam=True,
):
    """Diagnostic entry point for isolated ablations. No state is retained."""
    a, bounds = _prepare(rows, width, height)
    result = {
        "valid": len(a),
        "pairs": 0,
        "reciprocal": 0,
        "ambiguous": 0,
        "groups": 0,
        "paired": 0,
        "transferred": 0,
        "bridges_removed": 0,
        "duplicates_removed": 0,
        "seams_closed": 0,
    }
    if not len(a):
        return np.empty((0, 5), dtype=np.float32), result
    view = a[:, 5].astype(np.int64)
    shape = a[:, 2:4] - a[:, :2]
    unc = np.minimum(0.2 * shape.min(1), np.maximum(0.5, 0.1 * a[:, 13]) / a[:, 8])
    i, j, q = _edges(a, unc, censor)
    result["pairs"] = len(i)
    i, j, q, bridge = _mutual(view, i, j, q)
    result.update(reciprocal=len(i), ambiguous=len(bridge))
    masks = _masked(a) if censor else np.zeros((len(a), 4), dtype=bool)
    groups, member, seams_closed = _groups(
        len(a), view, i, j, q, cycle, a[:, 9:13], masks, seam
    )
    result.update(groups=len(groups), seams_closed=seams_closed)
    reliability = np.minimum(
        1.0, np.sqrt(shape.min(1) * a[:, 8] / np.maximum(a[:, 13], 8))
    )
    base = a[:, 4] * reliability
    if direction:
        corrected, paired, transferred = _correct(a, groups, masks, base, transfer)
        result.update(paired=paired, transferred=transferred)
    else:
        corrected = a[:, :4]
    boxes, drop = _consolidate(
        a, groups, member, bridge, corrected, masks, base, rerank
    )
    boxes[:, :2] = np.maximum(boxes[:, :2], 0.0)
    boxes[:, 2:4] = np.minimum(boxes[:, 2:4], bounds)
    result["bridges_removed"] = len(drop)
    drop = _distinct(boxes, groups, view, drop)
    result["duplicates_removed"] = len(drop) - result["bridges_removed"]
    valid = np.all(boxes[:, 2:4] > boxes[:, :2], axis=1)
    if drop:
        valid[list(drop)] = False
    boxes = boxes[valid].astype(np.float32)
    boxes[:, 2:4] -= boxes[:, :2]
    boxes = boxes[(boxes[:, 2] > 0) & (boxes[:, 3] > 0)]
    order = np.lexsort(
        (boxes[:, 3], boxes[:, 2], boxes[:, 1], boxes[:, 0], -boxes[:, 4])
    )
    return np.ascontiguousarray(boxes[order]), result


def fuse(rows, width, height):
    """Return an N-by-5 float32 array of x,y,w,h,score in descending confidence."""
    return solve(rows, width, height)[0]
