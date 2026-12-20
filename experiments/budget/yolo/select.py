"""Select once on dev AP, then materialize the final affine maps as existing Conv kernels."""

import json

import numpy as np
import onnx
from onnx.numpy_helper import to_array

from experiments.direction.base import digest
from experiments.direction.metrics import PROXIES
from experiments.single.audit import budget

from .capture import CUT
from .common import OUT, ROOT
from .reduce import LIMIT, set_tensor, tensors
from .replay import ZERO, report


def arms():
    with np.load(ROOT / "filters.npz") as f:
        loc = f["geometry"]
        rank = f["ranking"]
    center = loc.copy()
    size = loc.copy()
    for a in range(3):
        center[:, :, 6 * a + 2 : 6 * a + 4] = 0
        size[:, :, 6 * a : 6 * a + 2] = 0
    effects = {"pruned": ZERO}
    for key, g in [("center", center), ("size", size), ("geometry", loc)]:
        for scale in (0.5, 1):
            effects[f"{key}_{scale}"] = g * scale
    for scale in (0.25, 0.5, 1):
        effects[f"rank_{scale}"] = rank * scale
        effects[f"geometry_rank_{scale}"] = loc + rank * scale
        effects[f"half_geometry_rank_{scale}"] = 0.5 * loc + rank * scale
    # Follow-up after the first dev sweep exposed many empty-scene false
    # alarms. Fix the intercept at zero and also ablate sibling evidence to
    # separate genuine reordering from a change in effective proposal cutoff.
    fixed = rank.copy()
    fixed[:, 18, :] = 0
    temperature = np.zeros_like(rank)
    for a in (4, 10, 16):
        temperature[:, a, a] = rank[:, a, a]
    for key, correction in (("fixed", fixed), ("temperature", temperature)):
        for scale in (0.5, 1):
            effects[f"{key}_{scale}"] = correction * scale
            effects[f"geometry_{key}_{scale}"] = loc + correction * scale
            effects[f"half_geometry_{key}_{scale}"] = 0.5 * loc + correction * scale
    return effects


def check_cut(delta):
    # All omitted cells have three logits <= CUT. Verify the transformed
    # upper bound stays below the real decode threshold for every head.
    scores = (delta + np.eye(19, 18))[..., [4, 10, 16]]
    assert not scores[:, :18].reshape(3, 3, 6, 3)[:, :, [0, 1, 2, 3, 5]].any()
    assert scores[:, :18].min() >= 0
    assert np.max(CUT * scores[:, :18].sum(1) + scores[:, 18]) < -2.945


def utility(record, baseline):
    w = 100 * np.array([record["wider"][k] - baseline["wider"][k] for k in PROXIES])
    u = 100 * (record["ufdd"]["overall"] - baseline["ufdd"]["overall"])
    fp = record["ufdd"]["empty_fp50"] - baseline["ufdd"]["empty_fp50"]
    # Limit per-proxy losses, including aggregate AP, and require no growth
    # in false alarms on unannotated UFDD images at the fixed threshold.
    if w.min() < -0.02 or u < -0.02 or fp > 0:
        return None
    return float(0.5 * w.mean() + 0.35 * u + 0.15 * min(w.min(), u))


def fold(delta, model=None):
    if model is None:
        model = onnx.load(ROOT / "pruned.onnx")
    p = tensors(model)
    for l in range(3):
        name = f"model.23.m.{l}."
        d = delta[l].astype("d")
        for suffix in ("weight", "bias"):
            param = name + suffix
            old = to_array(p[param]).astype("d")
            new = old + np.tensordot(d[:18].T, old, axes=1)
            if suffix == "bias":
                new += d[18]
            set_tensor(p, param, new)
    onnx.checker.check_model(model, full_check=True)
    assert budget(model)["conv_mac"] <= LIMIT
    return model


def main():
    grid = arms()
    original = report("yolo5m")
    table = {}
    for label, d in grid.items():
        check_cut(d)
        print(label, end=" ", flush=True)
        result = report("pruned", d)
        table[label] = {"scores": result}
        table[label]["utility"] = utility(result, table["pruned"]["scores"])
    chosen = max((k for k in grid if table[k]["utility"] is not None), key=lambda k: table[k]["utility"])
    print("chosen", chosen, flush=True)
    model = fold(grid[chosen])
    path = ROOT / "candidate.onnx"
    onnx.save(model, path)
    np.save(ROOT / "selected.npy", grid[chosen])
    meta = {
        "original": original,
        "variants": table,
        "selected": chosen,
        "budget": budget(model),
        "sha256": digest(path),
        "note": "Dev only. WIDER height masks are proxies. Candidate selection uses cached pre-NMS logits before the final fold.",
    }
    (OUT / "selection.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
