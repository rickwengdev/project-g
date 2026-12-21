"""Weight-space projection that also preserves directions seen by a downstream head."""

from __future__ import annotations

import numpy as np
from scipy.special import roots_hermitenorm

if __package__:
    from . import prior
else:
    import prior


def derivative(mean, cov, w, b, readout):
    """Expected local logit derivative through a Hardswish hidden layer."""
    z, v = roots_hermitenorm(160)
    u = (mean @ w + b)[:, None] + np.sqrt(np.sum(w * (cov @ w), axis=0).clip(0.0))[
        :, None
    ] * z
    raw = np.where(u <= -3, 0.0, np.where(u >= 3, 1.0, 0.5 + u / 3))
    scale = raw @ (v / np.sqrt(2 * np.pi))
    return w @ (scale[:, None] * (readout - readout.mean(1, keepdims=True)))


def class_moment(mu, cov, jacobian, *, fraction=0.9):
    """Second moment using equal-variance displacements towards each logit.

    Under a locally linear logit, the maximum increase on the unit covariance
    ellipsoid is reached at C j / sqrt(j' C j). Treat the outer product average
    of those displacements as an alternative covariance, normalized to the
    same trace as C. Zero-information classes supply no direction.
    """
    center, C, J = (np.asarray(x, "d") for x in (mu, cov, jacobian))
    if (
        center.ndim != 1
        or C.shape != (len(center), len(center))
        or J.ndim != 2
        or J.shape[0] != len(C)
        or J.shape[1] < 2
        or not np.isfinite(J).all()
        or not np.isfinite(center).all()
        or not np.isfinite(C).all()
        or not np.allclose(C, C.T)
        or not 0 <= fraction <= 1
    ):
        raise ValueError("Mismatched moment or classifier Jacobian")
    T = C @ J
    norms = np.sum(J * T, axis=0)
    if np.min(norms) < -1.0e-8 * max(1.0, float(np.max(norms))):
        raise ValueError("Negative directional variance")
    good = norms > 1.0e-20
    if not np.any(good) or fraction == 0:
        return C + np.outer(center, center)
    responses = T[:, good] / np.sqrt(norms[good])
    alternate = responses @ responses.T / responses.shape[1]
    return prior.trace_matched(C, alternate, fraction) + np.outer(center, center)


def coordinates(model, kind, W, mean, cov):
    def array(v):
        return v.detach().cpu().double().numpy()

    if kind == "mobilenet_v3":
        return derivative(
            mean,
            cov,
            W,
            array(model.classifier[0].bias),
            array(model.classifier[3].weight).T,
        )
    if kind == "efficientnet":
        J = W
    elif kind == "resnet":
        bn = model.layer4[-1].bn3
        scale = array(bn.weight) / np.sqrt(array(bn.running_var) + bn.eps)
        J = W @ (scale[:, None] * array(model.fc.weight).T)
    elif kind == "convnext":
        scale = array(model.features[-1][-1].layer_scale).ravel()
        head = (
            array(model.classifier[0].weight)[:, None]
            * array(model.classifier[-1].weight).T
        )
        J = W @ (scale[:, None] * (head - head.mean(0, keepdims=True)))
    else:
        raise ValueError("Unknown readout")
    return J - J.mean(1, keepdims=True)


def augment(model, kind, parts, W, solutions, *, fraction=0.9):
    F, mu, scale, activation, pool = parts
    keep = solutions["analytic"][0]
    mean = prior.coefficients(mu, scale, activation, order=0).flatten()
    C = prior.moment(F, mu, scale, activation, pooling=pool, centered=True)
    J = coordinates(model, kind, W, mean, C)
    moment = class_moment(mean, C, J, fraction=fraction)
    S = prior.projection(moment, W, keep)
    A, B, Q = [solutions[a][1].astype("d") for a in ("udfc", "analytic", "quadratic")]
    items = {
        "directed": S,
        "half": 0.5 * (A + S),
        "naive_half": 0.5 * (A + B),
        "quadratic_half": 0.5 * (A + Q),
    }
    return {a: (keep, w.astype("f")) for a, w in items.items()}
