"""Source supervision and analytic label-free inference have disjoint code paths."""

import numpy as np

from .prior import _trust, describe

LIMIT = np.array([0.035, 0.035, 0.08, 0.08, 0.1])


def distances(x, reference):
    """Robust feature scaling entirely within the reference fold."""
    mu = np.median(reference, axis=0)
    floor = np.array([0.015, 0.015, 0.18, 0.18, 0.5] + [0.04] * 15)
    scale = np.maximum(floor, 1.4826 * np.median(np.abs(reference - mu), axis=0))
    a = np.clip((x - mu) / scale, -3, 3)
    b = np.clip((reference - mu) / scale, -3, 3)
    return ((a - b) ** 2).mean(axis=2)


def mix(x, fold, *, equal=False, no_guard=False, no_trust=False):
    """Family-balanced kernel interpolation and stability under annotation-scale shifts."""
    ref = np.asarray(fold["features"], "d")
    theta = np.asarray(fold["theta"], "d")
    g = np.asarray(fold["group"])
    if theta.shape != (len(g), 3, 5) or not np.isfinite(theta).all():
        raise ValueError("Bad coefficient table")
    d = distances(x, ref)
    inv = np.array([1 / np.sum(g == v) for v in g])
    # Make every family count once before conditioning. A broad-floor mixture
    # controls extrapolation when no close source head exists.
    uniform = inv[:, None] / inv.sum()
    w = inv[:, None] * np.exp(-d / 0.85)
    w = 0.80 * w / w.sum(0) + 0.20 * uniform
    if equal:
        w = np.broadcast_to(uniform, w.shape)
    value = (theta * w[:, :, None]).sum(0)
    # Each source's size interval contains the two domains' median signed
    # residuals plus uncertainty from box extent conventions. Move only in
    # a direction supported by both endpoints and the learned transform.
    gate = np.ones((3, 2))
    if not no_guard:
        limits = np.asarray(fold["intervals"])
        low = (w[:, :, None] * limits[:, :, :, 0]).sum(0)
        high = (w[:, :, None] * limits[:, :, :, 1]).sum(0)
        agreement = np.where(value[:, 2:4] > 0, low, -high)
        gate = np.clip(agreement / 0.04, 0, 1)
        value[:, 2:4] *= gate
    if not no_trust and not equal:
        value *= 0.4 + 0.6 * _trust(x)
    return value.clip(-LIMIT, LIMIT), w, gate


def adapt(key, model, fold):
    return mix(describe(key, model), fold)[0]
