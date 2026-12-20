"""A sparse, view-permutation-equivariant geometry and ranking operator.

The exported inference form is a list of FP32 matrices. No torch, training
source, external service or opaque executable model is required at deployment.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from . import features, pool


def activate(x):
    return x * expit(x)


def read(file):
    with np.load(file, allow_pickle=False) as z:
        if z["obs"].tolist() != list(features.OBS) or z["glob"].tolist() != list(
            features.SCENE
        ):
            raise ValueError("Incompatible geometric features")
        data = {name: z[name] for name in z.files if name not in ("obs", "glob")}
        if not all(
            np.isfinite(a).all() and a.dtype == np.float32 for a in data.values()
        ):
            raise ValueError("Invalid model parameters")
        return data


def infer(t, params, ablation="full"):
    def linear(x, k):
        return x @ params[k + ".weight"].T + params[k + ".bias"]

    obs = t.obs
    glob = t.glob
    if ablation == "unsigned":
        obs = obs.copy()
        glob = glob.copy()
        obs[:, [0, 1, 8, 9]] = 0
        glob[:, [8, 9]] = 0
    if ablation == "no_source":
        obs = obs.copy()
        obs[:, 26:] = 0
    ix = t.ix
    n = len(glob)
    v = activate(linear(np.column_stack((obs, glob[ix])), "enc1"))
    h = activate(linear(v, "enc2"))
    fields = linear(h, "field")
    energy = 2.5 * np.tanh(fields[:, :4])
    inc = 0.1 * np.tanh(fields[:, 4:8])
    if ablation == "equal_precision":
        energy = energy * 0
    if ablation == "no_shift":
        inc = inc * 0
    w = np.exp(energy) * t.weight[:, None]
    mass = features.sum_by(w, ix, n).clip(1e-12)
    delta = features.sum_by(w * (t.offset + inc), ix, n) / mass
    score_gate = np.exp(2 * np.tanh(fields[:, 8])) * t.weight
    summary = features.sum_by(h * score_gate[:, None], ix, n) / features.sum_by(
        score_gate, ix, n
    )[:, None].clip(1.0e-12)
    dense = activate(linear(np.column_stack((summary, glob, delta * 6)), "pool1"))
    extra = linear(activate(linear(dense, "pool2")), "out")
    residual = 0.06 * np.tanh(extra[:, :4])
    if ablation == "no_shift":
        residual = residual * 0
    logits = features.logit(glob[:, 1])[:, None] + extra[:, 4:6]
    return delta + residual, logits


def decode(t, result, arm="full"):
    delta, logits = result
    quality = expit(logits * 0.55)
    score = 0.88 * quality[:, 0] + 0.12 * quality[:, 1]
    if arm == "fixed_geometry":
        delta = delta * 0
    elif arm == "fixed_score":
        score = t.glob[:, 1]
    elif arm == "ap50":
        score = quality[:, 0]
    elif arm == "ap75":
        score = quality[:, 1]
    elif arm == "preserve_calibration":
        score = expit(logits[:, 0])
    elif arm not in ("full", "unsigned", "no_source", "equal_precision", "no_shift"):
        raise ValueError(arm)
    y = np.column_stack((features.apply(t.base, delta), score)).astype("f")
    return pool.order(y)


def fuse(rows, width, height, params, arm="full"):
    t = features.make(rows, width, height)
    if t is None:
        return np.empty((0, 5), "f")
    return decode(t, infer(t, params, arm), arm)
