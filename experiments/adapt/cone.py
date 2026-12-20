"""Nonnegative conditional readout references for verified ReLU precursor tensors.

The original conditional estimator is unchanged. Here only the feasible
feature cone changes. Nonlinear upstream dependencies are not identifiable
from the final affine weights.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import logit

from . import conditional as ref
from . import prior


@dataclass
class Projection:
    status: str
    h: np.ndarray | None = None
    alpha: np.ndarray | None = None
    witness: np.ndarray | None = None
    residuals: dict | None = None


def _response(y, eta):
    """Solve min_{x>=0} .5 x' C^{-1}x - y'x for each channel, C equicorrelated."""
    if eta == 0 or y.shape[1] == 1:
        return y.clip(0)
    p = y.shape[1]
    beta = eta / (1 - eta + p * eta)
    prefix = np.sort(y, axis=1)[:, ::-1].cumsum(axis=1)
    thresholds = prefix * (beta / (1 - beta * np.arange(1, p + 1)))
    threshold = thresholds.max(axis=1, keepdims=True).clip(0)
    return (1 - eta) * (y + threshold).clip(0)


def _precision(h, eta):
    p = h.shape[1]
    beta = eta / (1 - eta + p * eta)
    return (h - beta * h.sum(axis=1, keepdims=True)) / (1 - eta)


def _infeasible(scores, a):
    """Farkas certificate u>=0, sum u=1, S' u<=0, a' u>0. At most two rows."""
    if len(a) == 1:
        if a[0] > 0 and np.all(scores[0] <= 0):
            return np.ones(1)
        return None
    # Parametrize u=(1-r,r). Intersect its segment with each halfspace.
    b = scores[0].ravel()
    d = (scores[1] - scores[0]).ravel()
    if np.any((d == 0) & (b > 0)):
        return None
    lo = max(0.0, np.max(-b[d < 0] / d[d < 0], initial=-np.inf))
    hi = min(1.0, np.min(-b[d > 0] / d[d > 0], initial=np.inf))
    if lo <= hi:
        r = hi if a[1] >= a[0] else lo
        u = np.array([1 - r, r])
        if float(u @ a) > 0:
            return u
    return None


def _verified(scores, a, h, alpha, eta):
    mode = np.einsum("i,icp->cp", alpha, scores)
    mu = _precision(h, eta) - mode
    slack = np.einsum("icp,cp->i", scores, h) - a
    err = {
        "primal": max(0.0, float(-slack.min()), float(-h.min())),
        "dual": max(0.0, float(-alpha.min()), float(-mu.min())),
        "score_complementarity": float(np.max(np.abs(slack * alpha))),
        "feature_complementarity": float(np.max(np.abs(mu * h))),
    }
    if not all(np.isfinite(v) and v <= 1.0e-7 for v in err.values()):
        return Projection("uncertified", residuals=err)
    return Projection("optimal", h, alpha, residuals=err)


def solve(scores, a, eta):
    """Minimum Mahalanobis energy under h>=0 and S h>=a.

    Scores are in the variance-normalized channel coordinates; h returned
    here uses those coordinates too. No image tensors are accepted.
    """
    a = np.asarray(a, "d")
    scores = np.asarray(scores, "d")
    if (
        scores.ndim != 3
        or scores.shape[0] not in (1, 2)
        or a.shape != (scores.shape[0],)
        or min(scores.shape) <= 0
        or not (0 <= eta < 1)
        or not np.isfinite(scores).all()
        or not np.isfinite(a).all()
    ):
        raise ValueError("Expected one or two finite linear inequalities and 0<=eta<1")
    if np.all(a <= 0):
        return Projection("inactive", np.zeros_like(scores[0]), np.zeros_like(a))
    cert = _infeasible(scores, a)
    if cert is not None:
        return Projection("infeasible", witness=cert)

    # On any ray u of nonnegative dual multipliers, optimal magnitude is
    # (u'a)/(u'Sh(u)). A feasible one-constraint optimum is already global.
    def candidate(u):
        h = _response(np.einsum("i,icp->cp", u, scores), eta)
        values = np.einsum("icp,cp->i", scores, h)
        denom = float(u @ values)
        if denom <= 0 or u @ a <= 0:
            return None
        scale = (u @ a) / denom
        return _verified(scores, a, h * scale, u * scale, eta)

    for i in np.flatnonzero(a > 0):
        only = candidate(np.eye(len(a))[i])
        if only is not None and only.status == "optimal":
            return only
    if len(a) != 2:
        return Projection("uncertified")

    # Normalize a'u=1. The minimization of .5*u'Sh(u) on this affine
    # section is convex with derivative u'(t)' S h(u(t)). Both constraints
    # are active in the remaining case. Use a sign bracket for the zero.
    i = int(a.argmax())
    j = 1 - i

    def ray(t):
        u = np.zeros(2)
        u[j] = t
        u[i] = max(0.0, (1.0 - a[j] * t) / a[i])
        return u

    def derivative(t):
        h = _response(np.einsum("i,icp->cp", ray(t), scores), eta)
        v = np.einsum("icp,cp->i", scores, h)
        return v[j] - a[j] / a[i] * v[i]

    lo = 0.0
    hi = 1.0 / a[j] if a[j] > 0 else 1.0
    if a[j] <= 0:
        for _ in range(60):
            if derivative(hi) >= 0:
                break
            hi *= 2
    if derivative(hi) < 0:
        return Projection("uncertified")
    for _ in range(64):
        mid = (lo + hi) / 2
        if derivative(mid) < 0:
            lo = mid
        else:
            hi = mid
    result = candidate(ray((lo + hi) / 2))
    return result if result is not None else Projection("uncertified")


def _proposal(kind, b, w, z, s, record):
    zero = np.zeros(2)
    if not np.any(s) or not np.any(w):
        return zero
    j = ref._tangent(kind, b, w, None)
    candidates = []
    for gamma in ref.GAMMAS:
        den = np.sqrt((j * j).sum((0, 2, 3)) + gamma * (s * s).sum((0, 2, 3)))
        r = den[None, :, None, None]
        score = np.divide(s, r, out=np.zeros_like(s), where=r > 0).reshape(
            len(s), len(den), -1
        )
        for eta in (0.0, 0.5) if w.shape[2] * w.shape[3] > 1 else (0.0,):
            # Keep the original linear observability shrinkage to isolate
            # the change in reference points.
            g = ref._cov(w, j, s, gamma, eta)
            inv = np.linalg.pinv(g[6:, 6:], rcond=1.0e-10, hermitian=True)
            c = g[4:6, 6:]
            projected = np.diag(c @ inv @ c.T)
            power = g.diagonal()[4:6]
            strength = np.sqrt(
                np.clip(
                    np.divide(projected, power, out=zero.copy(), where=power > 0), 0, 1
                )
            )
            valid = 0
            for p in ref.LEVELS:
                solution = solve(score, logit(p) - z, eta)
                if solution.status == "inactive":
                    continue
                if solution.status != "optimal":
                    return zero
                h = np.divide(
                    solution.h.reshape(s.shape[1:]),
                    r[0],
                    out=np.zeros_like(s[0]),
                    where=r[0] > 0,
                )
                if record is not None:
                    record(kind, z, s, p, h, solution)
                disp = ref._decode(kind, b + (w * h).sum((1, 2, 3)))
                if disp is None:
                    return zero
                candidates.append(disp * strength)
                valid += 1
            if valid < 2:
                return zero
    x = np.stack(candidates)
    same = (x.min(0) > 1.0e-9) | (x.max(0) < -1.0e-9)
    update = -np.sign(x[0]) * np.minimum(ref.CAP, 0.25 * np.abs(x).min(0))
    return np.where(same, update, 0.0)


def _estimate(key, m, record=None):
    # Unknown activations are not assumed to be nonnegative. Preserve the
    # original unconstrained estimates for YOLOv5/v7 and DFL abstentions.
    if key.startswith(("y5", "y7", "yolo5", "yolo8", "yolo11", "yolo12")):
        return ref.estimate(key, m)
    g = m.graph
    params = {p.name: p for p in g.initializer}
    read, conv, _ = prior._linear(params)
    t = np.zeros((3, 5), "d")
    prod = {o: n for n in g.node for o in n.output}

    def relu(nodes):
        sources = {n.input[0] for n in nodes}
        if len(sources) != 1:
            return False
        src = next(iter(sources))
        return src in prod and prod[src].op_type == "Relu"

    def producer(o):
        n = prod[o.name]
        while n.op_type in ("Transpose", "Reshape", "Sigmoid", "Mul"):
            n = prod[n.input[0]]
        return n

    if key.startswith("scrfd"):
        heads = prior._distances(g, params, read, conv)
    for i in range(3):
        if key.startswith("scrfd"):
            if not relu([producer(g.output[k]) for k in [i, i + 3]]):
                continue
            z, s = heads[i]
            b, w = heads[i + 3]
            t[i, :2] = ref._consensus(
                [
                    _proposal(
                        "distance",
                        b[a : a + 4],
                        w[a : a + 4],
                        z[j : j + 1],
                        s[j : j + 1],
                        record,
                    )
                    for j, a in enumerate((0, 4))
                ]
            )
        elif key == "retina50":
            box, cls = g.node[196 + 10 * i], g.node[227 + 10 * i]
            if not relu([box, cls]):
                continue
            b, w = conv(box)
            z, s = conv(cls)
            t[i, :2] = ref._consensus(
                [
                    _proposal(
                        "ssd",
                        b[a : a + 4],
                        w[a : a + 4],
                        (z[j + 1] - z[j]).reshape(1),
                        (s[j + 1] - s[j])[None],
                        record,
                    )
                    for j, a in ((0, 0), (2, 4))
                ]
            )
        elif key == "yunet":
            indices = [52 + 2 * i, 58 + 2 * i, 64 + 2 * i]
            if not relu([g.node[k] for k in indices]) or any(
                g.node[k + 1].input[0] != g.node[k].output[0] for k in indices
            ):
                continue
            b, w = prior._yu(g, conv, indices[1])
            first = prior._yu(g, conv, indices[0])
            second = prior._yu(g, conv, indices[2])
            z, s = (np.concatenate(xs) for xs in zip(first, second, strict=True))
            t[i, :2] = _proposal("depthwise", b, w, z, s, record)
        else:
            raise KeyError(key)
    if not np.isfinite(t).all():
        raise ValueError("Nonfinite result")
    return t


def estimate(key, m):
    """(3,5) center-only proposal. The model is read-only."""
    return _estimate(key, m)
