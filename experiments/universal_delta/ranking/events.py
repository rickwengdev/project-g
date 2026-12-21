"""One-axis localization sweep under inclusive-pixel WIDER assignment.

All thresholds, argmax switches and point ties use rational arithmetic on
the recorded coordinates. Only the precision integral uses floating point.
Best matches are independent by prediction. A separate ordered bucket for
each ground truth implements the highest ranked non-duplicate TP.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import combinations, pairwise
from math import ceil

import numpy as np

from experiments.selective.public import pg_metrics as pg

from .curve import Curve


@dataclass(frozen=True)
class Trap:
    label: int
    start: Q
    end: Q
    rise: Q
    fall: Q
    cap: Q
    slope: Q

    def line(self, x):
        if x < self.rise + self.cap:
            return self.slope, -self.slope * self.rise
        if x > self.fall - self.cap:
            return -self.slope, self.slope * self.fall
        return 0, self.cap * self.slope

    def score(self, x):
        return self.slope * min(x - self.rise, self.fall - x, self.cap)


def trapezoid(p, t, axis, label, iou, lim):
    # Treat the input binary coordinates as exact dyadic rationals.
    # One common integer denominator permits inexpensive comparisons.
    parts = [float(x).as_integer_ratio() for x in (*p[:4], *t[:4])]
    s = max(b for _, b in parts)
    v = [a * (s // b) for a, b in parts]
    side = 1 - axis
    left, gleft = v[axis], v[axis + 4]
    width, gw = v[axis + 2] + s, v[axis + 6] + s
    top, gtop = v[side], v[side + 4]
    height, gh = v[side + 2] + s, v[side + 6] + s
    h = min(top + height, gtop + gh) - max(top, gtop)
    m = min(width, gw)
    if h <= 0 or m <= 0:
        return None
    total = width * height + gw * gh
    num, den = iou.numerator, iou.denominator + iou.numerator
    # Compare I/(A+B), a monotone map of IoU. Its ramps are linear.
    if den * h * m < num * total:
        return None
    a, b = left - gleft - gw, left + width - gleft
    start = Q(a * den * h + num * total, s * den * h)
    end = Q(b * den * h - num * total, s * den * h)
    if start > lim or end < -lim:
        return None
    return Trap(label, start, end, Q(a, s), Q(b, s), Q(m, s), Q(h * s, total))


def route(traps, lim):
    """Yield only changes, in order. phase 0 is exact, 1 is right-limit."""
    if len(traps) == 1:
        t = traps[0]
        yield (max(t.start, -lim), 0), t.label
        if t.end < lim:
            yield (t.end, 1), -1
        return
    if not traps:
        return
    points = {-lim, lim}
    for t in traps:
        points.update(
            x
            for x in (t.start, t.end, t.rise + t.cap, t.fall - t.cap)
            if -lim <= x <= lim
        )
    knots = sorted(points)
    for l, r in pairwise(knots):
        mid = (l + r) / 2
        lines = [t.line(mid) for t in traps if t.start <= mid <= t.end]
        for (a, b), (p, q) in combinations(lines, 2):
            if a != p:
                root = (q - b) / (a - p)
                if l < root < r:
                    points.add(root)
    knots = sorted(points)
    previous = -1
    for i, x in enumerate(knots):
        slots = [x]
        if i + 1 < len(knots):
            slots.append((x + knots[i + 1]) / 2)
        for phase, y in enumerate(slots):
            match = max(
                ((t.score(y), -t.label) for t in traps if t.start <= y <= t.end),
                default=(0, 1),
            )
            if -match[1] != previous:
                previous = -match[1]
                yield (x, phase), previous


def possible(p, t, axis, radius):
    # Conservative integer envelopes rounded outwards by at least one pixel.
    # This prefilter checks disjointness only. Exact IoU is decided above.
    padding = np.array([2, 2])
    padding[axis] += ceil(radius)
    x = np.floor(p[:, :2].astype("d"))[:, None]
    y = np.floor(t[:, :2].astype("d"))[None]
    a = x + np.ceil(p[:, 2:4].astype("d"))[:, None] + 1
    b = y + np.ceil(t[:, 2:4].astype("d"))[None] + 1
    return ((x <= b + padding) & (y <= a + padding)).all(2)


def sweep(rows, targets, *, axis=0, radius=2, iou=75):
    limit = Q(radius)
    if axis not in (0, 1) or not limit > 0 or iou not in (50, 75):
        raise ValueError("Unsupported sweep")
    cut = Q(iou, 100)
    indexed = pg.bins(np.concatenate([p[:, 4] for p in rows]))
    start = 0
    denominator = np.zeros(3, dtype=np.int64)
    initial = np.zeros((1000, 6), dtype=np.int64)
    events = defaultdict(list)
    candidate_count = ambiguous = transitions = 0
    table = pg.matrix(np.arange(64, dtype="u1")).astype(int)
    for p, (t, mask) in zip(rows, targets, strict=True):
        bins = indexed[start : start + len(p)]
        start += len(p)
        denominator += mask.sum(0)
        if not len(t) or not len(p):
            continue
        if (
            not np.isfinite(p).all()
            or not np.isfinite(t).all()
            or (np.diff(p[:, 4]) > 0).any()
            or mask.shape != (len(t), 3)
        ):
            raise ValueError(
                "Expected finite, score-ordered predictions and aligned labels"
            )
        np.add.at(initial[:, :3], bins, 1)
        assignment = [set() for _ in t]
        seen = np.full(len(p), -1, dtype=int)
        valid = mask.astype("u1") @ pg.BITS
        changes = defaultdict(list)
        for i, allowed in enumerate(possible(p, t, axis, limit)):
            traps = [
                u
                for j in np.flatnonzero(allowed)
                if (u := trapezoid(p[i], t[j], axis, int(j), cut, limit)) is not None
            ]
            candidate_count += len(traps)
            ambiguous += len(traps) > 1
            for key, g in route(traps, limit):
                changes[key].append((i, g))
        for point, commands in sorted(changes.items()):
            log = events[point]
            for i, new in commands:
                transitions += 1
                old = seen[i]
                for j, direction in ((old, -1), (new, 1)):
                    if j == -1:
                        log.append((bins[i], 7, direction))
                        continue
                    bits = int(valid[j])
                    a = assignment[j]
                    first = min(a, default=-1)
                    if direction < 0:
                        a.remove(i)
                    else:
                        a.add(i)
                    after = min(a, default=-1)
                    if bits:
                        log.append((bins[i], bits, direction))
                        if first != after:
                            if first >= 0:
                                log.append((bins[first], bits << 3, -1))
                            if after >= 0:
                                log.append((bins[after], bits << 3, 1))
                seen[i] = new
    if np.any(denominator <= 0):
        raise ValueError("Empty annotation level")
    change_points = tuple(sorted({-limit, limit} | {pos for pos, _ in events}))
    keys = sorted(events.keys() | {(-limit, 0), (limit, 0)})
    values = []
    for offset in range(0, len(keys), 256):
        part = keys[offset : offset + 256]
        delta = np.zeros((len(part), 1000, 6), dtype=np.int32)
        commands = [(i, *t) for i, key in enumerate(part) for t in events.get(key, ())]
        if commands:
            row, col, bits, direction = np.asarray(commands).T
            np.add.at(delta, (row, col), table[bits] * direction[:, None])
        hist = delta.cumsum(0) + initial[None]
        if (hist < 0).any() or (hist[:, :, 3:] > hist[:, :, :3]).any():
            raise ArithmeticError("Invalid assignment transition")
        values.append(100 * pg.integrate(hist, denominator))
        initial = hist[-1].copy()
    lookup = {k: i for i, k in enumerate(keys)}
    pick = []
    for t in change_points:
        for phase in (0, 1):
            pick.append(lookup.get((t, phase), pick[-1] if pick else 0))
    curve = Curve(change_points, np.vstack(values)[pick[:-1]]).compressed()
    return curve, {
        "predictions": len(indexed),
        "faces": denominator.tolist(),
        "arcs": int(candidate_count),
        "multiple": int(ambiguous),
        "transitions": int(transitions),
        "event_locations": len(change_points),
        "vertices": len(curve.x),
    }
