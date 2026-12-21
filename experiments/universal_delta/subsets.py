"""A separation oracle for constrained recovery after deleting calibration rows.

A row is one independent example, possibly a sequence of feature vectors.
For each domain protect the pooled relative reconstruction error on *every*
subset of at least m rows. No assumptions on the distribution of future data.
Only an empirical bound within this collection of subsets is claimed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

if __package__:
    from . import trust
else:
    import trust


@dataclass(frozen=True)
class Domain:
    gram: np.ndarray
    cross: np.ndarray
    error: np.ndarray
    size: int
    budget: float

    @classmethod
    def data(cls, design, residual, *, keep=0.85, budget=0.05):
        x = np.asarray(design, "d")
        r = np.asarray(residual, "d")
        if x.ndim == r.ndim == 2:
            x, r = x[:, None, :], r[:, None, :]
        if (
            x.ndim != 3
            or r.ndim != 3
            or x.shape[:2] != r.shape[:2]
            or not x.size
            or not r.size
            or not np.isfinite(x).all()
            or not np.isfinite(r).all()
            or not 0 < keep <= 1
            or not 0 < budget < np.inf
        ):
            raise ValueError("Use finite, matched (example,token,feature) matrices")
        gram = x.transpose(0, 2, 1) @ x
        cross = x.transpose(0, 2, 1) @ r
        energy = np.sum(r * r, axis=(1, 2))
        m = int(np.ceil(keep * len(x)))
        if np.sort(energy)[:m].sum() <= 1.0e-24:
            raise ValueError("Relative risk is undefined on a zero-error subset")
        return cls(gram, cross, energy, m, budget)

    def increments(self, d):
        a = np.asarray(d, "d").reshape(self.cross.shape[1:])
        return np.sum(a * ((self.gram @ a) - 2 * self.cross), axis=(1, 2))

    def critical(self, d):
        """Highest surplus over the allowance, not the highest error ratio."""
        cost = self.increments(d) - self.budget * self.error
        return np.sort(np.argsort(-cost, kind="stable")[: self.size])

    def surplus(self, d):
        v = self.increments(d) - self.budget * self.error
        return float(
            np.partition(v, len(v) - self.size)[-self.size :].sum() / self.error.sum()
        )

    def constraint(self, index):
        q = 2.0 / self.error[index].sum()
        h = q * np.kron(self.gram[index].sum(0), np.eye(self.cross.shape[-1]))
        g = q * self.cross[index].sum(0).ravel()
        return h, g, self.budget

    def radius(self, d):
        """Intersection of the ray with every subset; feasible at zero."""
        v = np.asarray(d, "d").reshape(self.cross.shape[1:])
        quad = np.sum(v * (self.gram @ v), axis=(1, 2))
        linear = np.sum(v * self.cross, axis=(1, 2)) * 2
        cap = self.budget * self.error

        def valid(t):
            p = quad * (t * t) - linear * t - cap
            return np.partition(p, len(p) - self.size)[-self.size :].sum() <= 0

        if valid(1.0):
            return 1.0
        a, b = 0.0, 1.0
        for _ in range(45):
            t = (a + b) * 0.5
            if valid(t):
                a = t
            else:
                b = t
        return a


def solve(h, g, domains, *, rounds=8, tolerance=1.0e-7):
    """Return a feasible direction, retaining an upper bound if stopped early.

    Each round solves a relaxation, inserts a violated constraint for each
    domain and also records an exactly feasible point along the current ray.
    """
    domains = list(domains)
    if not domains or rounds < 1 or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Missing domains, invalid limits")
    h, g = np.asarray(h, "d"), np.asarray(g, "d")
    active = {
        (i, tuple(range(len(c.error)))): c.constraint(slice(None))
        for i, c in enumerate(domains)
    }
    upper = np.inf
    lower = 0.0
    best = np.zeros_like(g[0])
    history = []
    for _ in range(rounds):
        b, a, k = map(np.asarray, zip(*active.values(), strict=True))
        candidate = trust.solve(h, g, b, a, k)
        d = candidate.delta
        upper = min(upper, candidate.upper)
        rate = min(c.radius(d) for c in domains)
        safe = d * rate
        gain = float(trust.utility(safe, h, g).min())
        if gain > lower:
            lower, best = gain, safe
        history.append(
            {"upper": upper, "lower": lower, "rate": rate, "cuts": len(active)}
        )
        if upper - lower <= tolerance:
            break
        previous = len(active)
        for i, c in enumerate(domains):
            if c.surplus(d) > 1.0e-12:
                ix = c.critical(d)
                active[i, tuple(ix.tolist())] = c.constraint(ix)
        if len(active) == previous:
            break
    slack = max(c.surplus(best) for c in domains)
    if (
        not np.isfinite([lower, upper, slack]).all()
        or lower > upper + tolerance
        or slack > 1.0e-10
    ):
        raise ArithmeticError("Subset certificate failed")
    return best, {
        "lower": lower,
        "upper": upper,
        "gap": max(0.0, upper - lower),
        "worst_surplus": slack,
        "rounds": history,
        "certified": bool(upper - lower <= tolerance),
    }
