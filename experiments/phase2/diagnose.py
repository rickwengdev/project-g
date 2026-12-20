"""Offline counterfactual on the original five tasks. The target never selects its own weight."""

import json

import numpy as np
import torch

from experiments.cvrm.data import CACHE as OLD
from experiments.cvrm.operator import fit_gate, predictions
from experiments.cvrm.train import SEEDS as FIRST
from experiments.cvrm.train import TASKS, Backbone

from .data import OUT


def losses(v, l, r, w):
    def dot(x, y):
        return (x * y).sum((3, 5))

    base = (l + r) * 0.5
    direction = (w[..., 0] - 0.5).unsqueeze(3).unsqueeze(-1) * l + (w[..., 1] - 0.5).unsqueeze(
        3
    ).unsqueeze(-1) * r
    residual = v - base
    s = dot(residual, direction)
    c = dot(direction, direction)
    energy = dot(v, v)
    reg = 0.075 * (energy + dot(l, l) + dot(r, r) + 1e-6)
    delta = w - 0.5
    q = c + reg * delta.square().sum(-1)
    # w was fitted on the opposite half. J_A(x0) - J_A(w) is not guaranteed positive.
    gain = 2 * s - c
    penalty = reg * (w.square().sum(-1) - 0.5) + 0.04 * energy * delta.sum(-1)
    dr = (w[..., 0] - 0.5).unsqueeze(3).unsqueeze(-1) * l.flip(2) + (w[..., 1] - 0.5).unsqueeze(
        3
    ).unsqueeze(-1) * r.flip(2)
    witness = 2 * dot(residual.flip(2), dr) - dot(dr, dr)
    q_w = dot(dr, dr) + reg.flip(2) * delta.square().sum(-1)
    pen_w = reg.flip(2) * (w.square().sum(-1) - 0.5) + 0.04 * energy.flip(2) * delta.sum(-1)
    slack = witness - pen_w - q_w
    return {
        "n": gain.numel(),
        "violations": int((slack < -1e-7).sum()),
        "worse_than_equal": int((gain < -1e-9).sum()),
        "worse_regularized_target": int((gain - penalty < -1e-9).sum()),
        "total_gain": float(gain.sum()),
        "total_baseline_sse": float(dot(residual, residual).sum()),
        "total_projected_cost": float(q.sum()),
    }


def diagnose(task):
    with np.load(OLD / f"input_{task}.npz") as f:
        x = torch.tensor(f["test"])
        nclass = 1 if task == "age" else int(f["y"].max() + 1)
    net = Backbone(x.shape[1:-1], x.shape[-1], nclass, "cross")
    net.load_state_dict(
        torch.load(OLD / f"{task}_{FIRST[0]}_cross.pt", map_location="cpu", weights_only=True)
    )
    net.eval()
    layer = net.mixer
    result = {}
    for frame in x.split(48):
        z = net.norm(net.stem(frame.movedim(-1, 1)).movedim(1, -1))
        packed = (
            layer.kv(z)
            .flatten(1, -2)
            .index_select(1, layer.order)
            .reshape(len(frame), len(layer.adj), 2, -1, 3, 9)
            .double()
        )
        l, r, v = predictions(
            packed[..., :1].tanh(),
            packed[..., 1:],
            layer.adj,
            torch.ones(packed.shape[:4], dtype=torch.bool),
            0.1,
        )
        w = fit_gate(l, r, v).flip(2)
        for k, t in losses(v, l, r, w).items():
            result[k] = result.get(k, 0) + t
    if result["violations"]:
        raise AssertionError("Witness KKT bound failed")
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        rows = {task: diagnose(task) for task in (*TASKS, "ford")}
        (OUT / "witness.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(rows)
