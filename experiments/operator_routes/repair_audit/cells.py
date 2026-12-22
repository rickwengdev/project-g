"""Networks, calibration inputs and file locations of the repair audit."""

import json
import os
from pathlib import Path

import numpy as np
import torch

from experiments.universal_delta import bench, projection, unseen
from experiments.universal_delta.common import digest, read

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
CACHE = ROOT / "data/operator_routes/repair_audit"
OUT = ROOT / "reports/operator_routes/repair_audit"
RECORDED = ROOT / "data/universal_delta/subset_recovery"
SEEDS = (137, 281, 523)
DEV_TASKS = ("ACSF1", "Adiac", "Car", "Computers", "Earthquakes", "Fungi", "InsectWingbeatSound",
             "MedicalImages", "PowerCons", "Rock", "SwedishLeaf", "UMD")
CONFIRM_TASKS = unseen.NAMES


def confirm_cells():
    return [(k, s, b) for k in CONFIRM_TASKS for s in SEEDS for b in bench.NETWORKS]


def dev_cells():
    return [(k, 137, b) for k in DEV_TASKS for b in bench.NETWORKS]


def name(task, seed, kind):
    return f"{task}_{kind}_{seed}"


def arrays(task):
    """x, y, xt, yt; the file hash must match the frozen manifest of the earlier study."""
    if task in DEV_TASKS:
        return projection.source_data(task)
    path = unseen.ROOT / f"{task}.npz"
    if digest(path) != read(unseen.MANIFEST)[task]["data"]:
        raise ValueError(f"Changed archive: {task}")
    with np.load(path, allow_pickle=False) as z:
        return tuple(torch.from_numpy(z[c]) for c in ("x", "y", "xt", "yt"))


def network(task, seed, kind, x, y):
    """Train with the recorded recipe once, then reload the cached weights."""
    path = CACHE / "nets" / f"{name(task, seed, kind)}.pt"
    if path.exists():
        net = bench.Backbone(x.shape[1:-1], x.shape[-1], int(y.max() + 1), kind, dim=24)
        net.load_state_dict(torch.load(path, weights_only=True))
        return net.eval().requires_grad_(False)
    net = bench.train(task, seed, kind, x, y).requires_grad_(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(f".{os.getpid()}.part")
    torch.save(net.state_dict(), part)
    part.replace(path)
    return net


def calibration(x, seed):
    """At most 128 training inputs in the three recorded views."""
    chosen = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed + 313))[:128]
    return bench.scenarios(x[chosen], seed + 381)


def views(xt, seed):
    """The three recorded test views and the recorded stress view."""
    noise = torch.randn(xt.shape, generator=torch.Generator().manual_seed(seed + 7129))
    cases = (*bench.scenarios(xt, seed + 909), 1.25 * xt - 0.15 + 0.3 * noise)
    return dict(zip((*bench.MODES, "stress"), cases, strict=True))


def write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(json.dumps(record, allow_nan=False) + "\n")
    part.replace(path)
