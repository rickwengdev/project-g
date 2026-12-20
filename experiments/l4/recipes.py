"""Turn frozen algebra into numerical layer maps, without storing any original kernels."""

import json

import numpy as np
from scipy.special import logit

from . import anchors, distance, distribution
from .common import save
from .convert import CATALOG, load, signature
from .registry import ADAPTERS, FILES, LOCK


def recipe(m, key, t):
    ops = {}

    def append(name, mat, bias, start=0):
        ops.setdefault(name, []).append(
            {
                "start": int(start),
                "matrix": np.asarray(mat, "d").tolist(),
                "add": np.asarray(bias, "d").tolist(),
            }
        )

    def affine(pair, mat, bias, start=0):
        append(pair[0], mat, np.zeros(len(mat)), start)
        append(pair[1], mat, bias, start)

    module = ADAPTERS[key]
    params = {p.name: p for p in m.graph.initializer}
    if module is distance:
        heads = distance._heads(m, params, key)
        for group, values in zip(heads, distance._rule(key, t), strict=True):
            for pair, (mat, shift) in zip(
                group, distance._transforms(values), strict=True
            ):
                if pair[0] not in ops:
                    affine(pair, mat, shift)
    elif module is anchors:
        diag, bias, cross = anchors.tangent(t, key)
        for level in range(3):
            name = f"model.{anchors.HEAD[key]}"
            for layer, start, a, scale in anchors._branches(key, params, name, level):
                mat = np.diag(diag[level, a])
                mat[0, 2], mat[1, 3] = cross[level, a] * scale[2:4] / scale[:2]
                affine(
                    [layer + ".weight", layer + ".bias"],
                    mat,
                    bias[level, a] / scale,
                    start,
                )
    elif module is distribution:
        prefix = distribution.ASSETS[key][2]
        for i, offset in enumerate(distribution._bias(t)):
            append(f"{prefix}.cv2.{i}.2.bias", [], offset.ravel())
            rho = t[i, 4]
            affine(
                [f"{prefix}.cv3.{i}.2.{s}" for s in ["weight", "bias"]],
                [[1 + rho]],
                [-rho * logit(0.05)],
            )
    elif key == "retina50":
        for i, (dx, dy, dw, dh, rho) in enumerate(t):
            mat = np.eye(8)
            for j in (0, 4):
                mat[j, j + 2] = 2 * dx
                mat[j + 1, j + 3] = 2 * dy
            affine(
                m.graph.node[196 + 10 * i].input[1:],
                mat,
                np.tile([10 * dx, 10 * dy, 5 * dw, 5 * dh], 2),
            )
            mat = np.eye(4)
            for j in (1, 3):
                mat[j, j - 1] = -rho
                mat[j, j] += rho
            affine(
                m.graph.node[227 + 10 * i].input[1:],
                mat,
                np.tile([0.0, -rho * logit(0.05)], 2),
            )
    elif key == "yunet":
        for i, (dx, dy, dw, dh, rho) in enumerate(t):
            append(m.graph.node[59 + 2 * i].input[2], [], [2 * dx, 2 * dy, dw, dh])
            affine(
                m.graph.node[65 + 2 * i].input[1:], [[1 + rho]], [-rho * logit(0.05**2)]
            )
    else:
        raise ValueError(key)
    return ops


def generate():
    state = json.loads(LOCK.read_text())
    follow = json.loads((LOCK.parent / "confirm_lock.json").read_text())
    theta = np.asarray(state["rules"]["zero"], "d")
    catalog = {"version": 1, "theta": theta.tolist(), "graphs": {}}
    for key, p in FILES.items():
        m = load(p)
        code = signature(m)
        if code in catalog["graphs"]:
            raise ValueError("Duplicate contract")
        entry = state["models"][key]
        catalog["graphs"][code] = {
            "key": key,
            "base": entry["before"]["sha256"],
            "zero": entry["after"]["sha256"],
            "few16": entry["few_sha"],
            "ops": recipe(m, key, theta),
        }
        if key in follow["models"]:
            catalog["graphs"][code].update(
                shift=follow["models"][key]["sha256"],
                shift_ops=recipe(m, key, np.asarray(follow["theta"], "d")),
            )
    save(CATALOG, catalog)


if __name__ == "__main__":
    generate()
