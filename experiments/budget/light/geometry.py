"""Fit signed, size-normalized corrections to virtual opposite-edge displacements."""

import json

import numpy as np

from experiments.single.head import identity
from experiments.single.learn import channels

from .cache import DATA, OUT
from .eval import DOMAINS, compare


def fit(d, chan="full", target="center", boundary=False):
    out = np.zeros((3, 31, 10), dtype="f")
    for level in range(3):
        for a in range(2):
            r = d[
                (d[:, 35] == level)
                & (d[:, 36] == a)
                & (d[:, 37] > 0.35)
                & (d[:, 38] > 0)
                & (d[:, 41] >= 8)
            ]
            if len(r) < 250:
                continue
            x = r[:, :31]
            b = 2 + 4 * a
            size = (x[:, b : b + 2] + x[:, b + 2 : b + 4]).mean(1).clip(1.2)
            y = (
                (r[:, 33:35] - r[:, 31:33]) / 2
                if target == "center"
                else (r[:, 33:35] + r[:, 31:33]) / 2
            )
            sub = channels(chan, a) + [30] if chan != "bias" else [30]
            z = x[:, sub]
            weights = (1 + r[:, 39] * 2) * r[:, 37] ** 2 / size**2
            if boundary:
                weights *= 0.25 + np.exp(-np.square((r[:, 37] - 0.5) / 0.13))
            weights /= weights.mean()
            robust = np.ones(len(z))
            reg = np.diag([max(0.002 * len(z), 20.0)] * (len(sub) - 1) + [1.0])
            for _ in range(4):
                zw = z.T * (weights * robust)
                coef = np.linalg.solve(zw @ z + reg, zw @ y)
                robust = np.minimum(
                    1.0, 0.05 * size / np.maximum(np.linalg.norm(y - z @ coef, axis=1), 1.0e-8)
                )
            out[level, sub, b : b + 2] = coef * (-1 if target == "center" else 1)
            out[level, sub, b + 2 : b + 4] = coef
    return out


def plans():
    w, u = [np.load(DATA / (d + "_train.npy")) for d in DOMAINS]
    z = np.stack([identity()] * 3)
    c = fit(w)
    t = fit(w, boundary=True)
    common = fit(np.vstack([w, u]), boundary=True)
    ext = fit(w, target="size", boundary=True)
    yield "stock", z
    yield "bias", z + fit(w, chan="bias")
    yield "signed", z + c
    yield "boundary", z + t
    yield "shared", z + common
    yield "size", z + ext
    yield "signed_size", z + t + ext
    yield "shared_size", z + common + ext
    for blend in (0.25, 0.50, 0.75):
        y = (1 - blend) * t + blend * common
        yield f"blend{blend}", z + y
        yield f"blend{blend}_halfextent", z + y + 0.5 * ext
    yield "agreement", z + np.where(t * common > 0, np.sign(t) * np.minimum(abs(t), abs(common)), 0)
    yield "unitX", z + t * np.array([0, 0, 1, 0, 1, 0, 1, 0, 1, 0], dtype="f")
    yield "unitY", z + t * np.array([0, 0, 0, 1, 0, 1, 0, 1, 0, 1], dtype="f")


if __name__ == "__main__":
    arms = dict(plans())
    for source in ("boundary", "shared", "blend0.75", "signed"):
        for scope in ("first", "both", "second"):
            local = arms["stock"].copy()
            if scope in ("first", "both"):
                local[0, :, 2:6] = arms[source][0, :, 2:6]
            if scope in ("second", "both"):
                local[0, :, 6:10] = arms[source][0, :, 6:10]
            arms[f"{source}_stride8_{scope}"] = local
    np.savez(DATA / "geometry.npz", **arms)
    result = compare(arms)
    (OUT / "geometry.json").write_text(json.dumps(result, indent=2) + "\n")
