"""Reconstruct the ICCV 2023 linear approximation on the previously inspected split."""

import numpy as np

from ...common import digest, save
from ..analytic import controls
from . import collect
from . import operator as op
from . import run as study


def main():
    with np.load(collect.ROOT / "calibration.npz") as z:
        p = {k: z[k].astype("d") for k in z.files if k not in ("stl", "mix")}
    mapping, details = controls.fit(
        p["in_weight"],
        p["bn_bias"],
        p["scale"],
        "hardswish",
        49.0,
        p["hidden_w"],
        mean_in=p["bn_mean"],
        var_in=p["bn_var"],
        epsilon=float(p["epsilon"]),
    )
    with np.load(collect.ROOT / "validation.npz") as t:
        x = t["z"]
        y = t["y"]
    p = {k: v.astype("f") for k, v in p.items()}
    ref = op.head(p, x, p["hidden_w"])
    hits = {}
    result = {}
    for k, (idx, w) in mapping.items():
        q = study.logit_measure(p, x, y, idx, w, ref)
        hits[k] = q[:, 0]
        result[k] = {
            "top1": float(q[:, 0].mean() * 100),
            "agreement": float(q[:, 1].mean() * 100),
            "mse": float(q[:, 2].mean()),
        }
        print(k, result[k], flush=True)
    output = {
        "scope": "Reuse of seen V2 MatchedFrequency. No target images used in reconstruction. UDFC denotes our adaptation of the linear reconstruction equation to the fixed mask, not the authors' complete method or pruning schedule.",
        "controls": digest(controls.__file__),
        "scores": result,
        "details": details,
    }
    save(collect.REPORT / "controls.json", output, once=True)


if __name__ == "__main__":
    main()
