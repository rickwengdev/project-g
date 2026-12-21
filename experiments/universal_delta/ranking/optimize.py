"""Worst paired gain of a one-axis translation under an unknown common shift.

For original curve F(t), applying d to all detections is F(t-d). For every
proposed d the separator returns the true minimum on the *whole* interval,
including threshold and assignment ties. The finite master gives an upper
bound on the best possible correction over all real d in a chosen range.
"""

from __future__ import annotations

from fractions import Fraction as Q

import numpy as np

from .curve import Curve, difference, union


def maximum(c):
    """Prefer a wide open optimum when it is as good as any exact vertex."""
    best = c.y.max()
    slots = np.flatnonzero(c.y == best)

    def priority(i):
        j = int(i) // 2
        span = c.x[j + int(i) % 2] - c.x[j]
        return span, -abs(c.where(i))

    i = max(slots, key=priority)
    return c.where(i), float(best)


def master_cut(f, b, bound):
    v = f.reflected(b).restrict(-bound, bound)
    return Curve(v.x, v.y - f.at(b)).compressed()


def lower_envelope(v, w):
    points = union((v, w), v.x[0], v.x[-1])
    return Curve(points, np.minimum(v.on(points), w.on(points))).compressed()


def worst(f, d, radius):
    z = difference(f.shifted(d), f, radius)
    i = int(z.y.argmin())
    return float(z.y[i]), z.where(i)


def maximize(f, *, uncertainty=Q(1, 2), bound=Q(3, 2), limit=32, precision=1.0e-9):
    """Return a feasible solution and optimality bounds, even after early exit.

    Always include the original operator, d = 0. A positive calibration lower
    bound cannot certify transfer to a different set of images.
    """
    r, u = Q(uncertainty), Q(bound)
    if (
        min(r, u) < 0
        or f.x[0] > -(r + u)
        or f.x[-1] < r + u
        or f.y.ndim != 1
        or limit < 1
    ):
        raise ValueError("Scalar curve must cover all translations")
    task = master_cut(f, Q(0), u)
    nominal, _ = maximum(task)
    active = {Q(0)}
    for b in (-r, r):
        if b not in active:
            task = lower_envelope(task, master_cut(f, b, u))
            active.add(b)
    delta = Q(0)
    adversary = Q(0)
    lower = 0.0
    log = []
    for _ in range(limit):
        proposal, upper = maximum(task)
        if upper < lower - precision:
            raise ArithmeticError("Invalid upper bound")
        if upper - lower <= precision:
            break
        value, b = worst(f, proposal, r)
        if value > upper + precision:
            raise ArithmeticError("Separation violation")
        if value > lower + precision:
            lower, delta, adversary = value, proposal, b
        log.append([str(proposal), str(b), value, upper])
        if upper - lower <= precision:
            break
        if b in active:
            raise ArithmeticError("Master should have enforced that witness")
        task = lower_envelope(task, master_cut(f, b, u))
        active.add(b)
    upper = float(task.y.max())
    gap = max(0.0, upper - lower)
    if abs(lower - worst(f, delta, r)[0]) > precision:
        raise ArithmeticError("Lost deployment bound")

    # A closest dyadic step can be applied to an FP64 output without
    # pretending a near-threshold exact rational tie is numerically stable.
    def grid(d):
        return Q(round(d * 1024), 1024)

    rounded = grid(delta)
    realized = worst(f, rounded, r)[0]
    if realized <= precision:
        rounded, realized = Q(0), 0.0
    return {
        "nominal": str(nominal),
        "continuous": str(delta),
        "adversary": str(adversary),
        "lower": lower,
        "upper": upper,
        "gap": gap,
        "tight": bool(gap <= precision),
        "iterations": log,
        "deploy": float(rounded),
        "deploy_min": realized,
        "deploy_gap": max(0.0, upper - realized),
        "nominal_deploy": float(grid(nominal)),
    }
