"""A conservative box of simultaneous median values and quadratic decision rules.

Per independent scenario use one vector. The distribution-free confidence
statement assumes independent, identically distributed observations with a
population median for each coordinate. It does not cover model selection,
informative matching, distribution shift or a discontinuous task metric.
"""

from __future__ import annotations

from functools import lru_cache
from math import comb

import numpy as np


@lru_cache(maxsize=512)
def rank(n, width, alpha=0.05):
    """Largest order statistic maintaining a Bonferroni sign-test interval."""
    if n < 1 or width < 1 or not 0 < alpha < 1:
        raise ValueError("Need positive dimensions and a valid error rate")
    tail = 0
    count = 0
    for j in range((n + 1) // 2):
        tail += comb(n, j)
        if (tail * 2 * width) / (1 << n) > alpha:
            break
        count = j + 1
    return count


def support(d, l, u):
    """Minimum gain in squared distance to an unknown point inside a box."""
    d, l, u = (np.asarray(v, "d") for v in (d, l, u))
    if (
        d.shape != l.shape
        or l.shape != u.shape
        or np.any(l > u)
        or not all(np.isfinite(a).all() for a in (d, l, u))
    ):
        raise ValueError("Invalid interval or displacement")
    return float(np.sum(2 * np.minimum(d * l, d * u) - d * d))


def solve(observations, alpha=0.05):
    """Return the projection of zero plus the witness bound for the raw median."""
    a = np.asarray(observations, "d")
    if a.ndim != 2 or a.shape[1] < 1 or not np.isfinite(a).all():
        raise ValueError("Need finite observations with one row per unit")
    n, p = a.shape
    zero = np.zeros(p)
    k = rank(n, p, alpha) if n else 0
    m = np.median(a, axis=0) if n else zero
    if not k:
        return {
            "rank": 0,
            "median": m,
            "lower": None,
            "upper": None,
            "bound": None,
            "projection": zero,
            "gain": 0.0,
            "certified": zero,
            "fallback": zero,
        }
    x = np.sort(a, axis=0)
    l, u = x[k - 1], x[-k]
    proposal = np.clip(zero, l, u)
    best = support(proposal, l, u)
    raw = support(m, l, u)
    if best < -1.0e-12 or raw > best + 1.0e-12:
        raise ArithmeticError("Wrong worst-case projection")
    return {
        "rank": k,
        "median": m,
        "lower": l,
        "upper": u,
        "bound": raw,
        "projection": proposal,
        "gain": best,
        "certified": m if raw > 1.0e-10 else zero,
        "fallback": m if raw > 1.0e-10 else proposal,
    }
