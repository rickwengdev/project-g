"""Piecewise-constant functions with distinct vertices and open intervals."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction as Q

import numpy as np


@dataclass(frozen=True)
class Curve:
    # y[2i] is the value at x[i], y[2i+1] is the value directly to its right.
    x: tuple
    y: np.ndarray

    def __post_init__(self):
        if (
            not self.x
            or len(self.y) != 2 * len(self.x) - 1
            or not np.isfinite(self.y).all()
        ):
            raise ValueError("Malformed interval data")
        if any(a >= b for a, b in zip(self.x[:-1], self.x[1:], strict=True)):
            raise ValueError("Unsorted vertices")

    def at(self, t):
        i = bisect_left(self.x, t)
        if i == len(self.x) or (i == 0 and t != self.x[0]):
            raise ValueError("Outside the measured interval")
        return self.y[i * 2 if self.x[i] == t else i * 2 - 1]

    def where(self, idx):
        i = int(idx) // 2
        return self.x[i] if int(idx) % 2 == 0 else (self.x[i] + self.x[i + 1]) / 2

    def restrict(self, l, r):
        pts = union([self], l, r)
        return Curve(pts, self.on(pts))

    def shifted(self, offset):
        """Evaluate at t-offset."""
        return Curve(tuple(t + offset for t in self.x), self.y)

    def reflected(self, anchor):
        """Evaluate at anchor-t."""
        return Curve(tuple(anchor - t for t in reversed(self.x)), self.y[::-1])

    def on(self, points):
        """Evaluate on a sorted *refinement*, preserving both sides of ties."""
        if points[0] < self.x[0] or points[-1] > self.x[-1]:
            raise ValueError("Refinement exceeds the domain")
        j = bisect_left(self.x, points[0])
        ix = []
        for i, t in enumerate(points):
            if self.x[j] < t:
                if self.x[j] != points[i - 1]:
                    raise ValueError("Missing vertex")
                j += 1
                if self.x[j] < t:
                    raise ValueError("Missing vertex")
            ix.extend(
                (
                    2 * j if self.x[j] == t else 2 * j - 1,
                    2 * j + 1 if self.x[j] == t else 2 * j - 1,
                )
            )
        return self.y[np.array(ix[:-1], dtype=int)]

    def compressed(self):
        a = self.y.reshape(len(self.y), -1)
        same = np.all(a[1:] == a[:-1], axis=1)
        removes = np.flatnonzero(same[1:-1:2] & same[2::2]) + 1
        if not len(removes):
            return self
        sel = np.ones(len(self.x), bool)
        sel[removes] = False
        return Curve(
            tuple(t for t, v in zip(self.x, sel, strict=True) if v),
            self.y[np.repeat(sel, 2)[:-1]],
        )

    def scalar(self, col):
        return Curve(self.x, self.y[:, col]).compressed()


def union(curves, l, r):
    if l > r:
        raise ValueError("Inverted range")
    vertices = {l, r}
    for c in curves:
        if l < c.x[0] or r > c.x[-1]:
            raise ValueError("Missing part of the requested range")
        vertices.update(c.x[bisect_left(c.x, l) : bisect_left(c.x, r)])
    return tuple(sorted(vertices))


def difference(candidate, source, radius):
    pts = union((candidate, source), -radius, radius)
    return Curve(pts, candidate.on(pts) - source.on(pts)).compressed()


def stable(c, *, eps=1.0e-10):
    """Infimum absolute distance to losing the initial strict ordering."""
    at_zero = float(c.at(Q(0)))
    direction = 1 if at_zero > eps else -1 if at_zero < -eps else 0
    bad = np.flatnonzero(direction * c.y <= eps)
    outcome = {
        "nominal": at_zero,
        "minimum": float(c.y.min()),
        "maximum": float(c.y.max()),
        "min_witness": str(c.where(c.y.argmin())),
        "max_witness": str(c.where(c.y.argmax())),
        "states": len(c.y),
        "strict": bool(direction),
        "radius": None,
    }
    if len(bad):

        def reach(i):
            k = int(i) // 2
            a, b = c.x[k], c.x[k + int(i) % 2]
            return max(0, a, -b)

        j = min(bad, key=lambda t: (reach(t), t % 2))
        d = reach(j)
        outcome.update(
            radius=float(d),
            boundary=str(d),
            attained=bool(j % 2 == 0 or (d == 0 and not direction)),
            witness=str(c.where(j)),
            value=float(c.y[j]),
        )
    return outcome
