"""Deterministic Jacobian experiments, one graph at a time.

The only spatial signals are declared in protocol.json. No score threshold,
ground truth, natural screenshot, inference dump, or external reference file.
"""

import argparse
import gc
import hashlib
import json
import resource
import sys
import time

import numpy as np
import onnx
import torch

from .catalog import HERE, WORK, registry, source
from .graph import Prefix, setup
from .heads import STRIDES, anchors, field, kind, offsets, tap

PLAN = json.loads((HERE / "protocol.json").read_text())
COORD = np.arange(640, dtype="d") + 0.5


def energy(g):
    if (
        g.ndim != 4
        or g.shape[0] != 1
        or g.shape[1] != 3
        or tuple(g.shape[-2:]) != (640, 640)
    ):
        raise ValueError("Expected the input differential")
    blob = g.detach().numpy()
    d = blob[0].astype("d")
    a = np.abs(d)
    q = d * d
    row = {
        "gradient_sha256": hashlib.sha256(
            np.ascontiguousarray(blob).tobytes()
        ).hexdigest(),
    }
    if not np.isfinite(d).all():
        return dict(row, status="nonfinite_gradient")
    mass = q.sum(axis=(1, 2))
    total = mass.sum()
    if total <= 0:
        return dict(row, status="zero_gradient")
    moments = np.column_stack([(q.sum(axis=axis) * COORD).sum(1) for axis in (1, 2)])
    mu = moments.sum(0) / total
    active = mass > 0
    channel = moments[active] / mass[active, None]
    row.update(
        {
            "status": "ok",
            "energy": float(total),
            "center": mu.tolist(),
            "channel_min": channel.min(0).tolist(),
            "channel_max": channel.max(0).tolist(),
            "absolute_center": [
                float((a.sum(axis=axis) * COORD).sum() / a.sum()) for axis in (1, 2)
            ],
            "spread": [
                float(np.sqrt((q.sum(axis=axis) * (COORD - mu[j]) ** 2).sum() / total))
                for j, axis in enumerate((1, 2))
            ],
            "edge_mass_8px": float(1.0 - q[:, 8:-8, 8:-8].sum() / total),
        }
    )
    return row


def sample(k, net, field_id, background, cells):
    arr = field(k, *background)
    x = torch.from_numpy(arr).requires_grad_()
    out = net(x)
    rows = []
    total = len(cells) * 3 * anchors(k)
    for i, level in enumerate(out):
        count = 40 >> i
        for sx, sy in cells:
            cell = (count + sx, count + sy)
            for a in range(anchors(k)):
                b, p, c, w = tap(k, i, a, cell, level)
                origin, unit = offsets(k, i, a)
                row = {
                    "level": i,
                    "stride": STRIDES[i],
                    "anchor": a,
                    "cell": list(cell),
                    "field": field_id,
                    "chart": kind(k),
                    "reference": ((np.array(cell) + origin) * STRIDES[i]).tolist(),
                    "unit": unit.tolist(),
                    "raw_box": b.detach().tolist(),
                    "log_p": float(p.detach()),
                    "center": c.detach().tolist(),
                    "size": w.detach().tolist(),
                    "influence": [],
                }
                for j, value in enumerate((p, c[0], c[1])):
                    retain = len(rows) + 1 < total or j < 2
                    (derivative,) = torch.autograd.grad(value, x, retain_graph=retain)
                    row["influence"].append(energy(derivative))
                    del derivative
                rows.append(row)
    if len(rows) != total:
        raise ValueError("Missing sites")
    return rows


def capture(k, m, heldout=False, verbose=False):
    cfg = PLAN["heldout_diagnostics"] if heldout else PLAN
    net = Prefix(k, m)
    records = []
    before = time.monotonic()
    for j, background in enumerate(cfg["fields"]):
        items = sample(k, net, j, background, cfg["cells"])
        records.extend(items)
        if verbose:
            print(
                "  field",
                j,
                "VJPs",
                len(items) * 3,
                "elapsed",
                round(time.monotonic() - before, 2),
                flush=True,
            )
    ties = []
    if k.startswith("scrfd"):
        by_out = {v: n for n in m.graph.node for v in n.output}
        slot = {}
        for i, (box, _) in enumerate(net.names):
            op = by_out[box]
            if op.op_type == "Mul":
                op = by_out[op.input[0]]
            slot.setdefault(tuple(op.input[1:]), []).append(i)
        ties = list(slot.values())
    else:
        ties = [[i] for i in range(3)]
    return {
        "version": PLAN["version"],
        "model": k,
        "protocol_sha256": hashlib.sha256(
            (HERE / "protocol.json").read_bytes()
        ).hexdigest(),
        "graph_sha256": hashlib.sha256(
            m.SerializeToString(deterministic=True)
        ).hexdigest(),
        "scope": "holdout" if heldout else "development",
        "fields": cfg["fields"],
        "cells": cfg["cells"],
        "forwards": len(cfg["fields"]),
        "vjp": 3 * len(records),
        "tied_levels": ties,
        "roles": PLAN["roles"],
        "records": records,
    }


def run(k, heldout=False, verify=False):
    started = time.monotonic()
    work = WORK / ("holdout" if heldout else "development")
    work.mkdir(parents=True, exist_ok=True)
    raw = source(k).read_bytes()
    if hashlib.sha256(raw).hexdigest() != registry()[k]["sha256"]:
        raise ValueError("Unexpected source model")
    m = onnx.load_model_from_string(raw)
    del raw
    p = work / (k + ".json")
    record = capture(k, m, heldout, True)
    data = (json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n").encode()
    if verify:
        if data != p.read_bytes():
            raise ValueError("Replay changed evidence")
    else:
        temp = p.with_suffix(".tmp")
        temp.write_bytes(data)
        temp.replace(p)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1024 ** (2 if sys.platform == "darwin" else 1)
    )
    print(
        k,
        "verify" if verify else "capture",
        len(record["records"]),
        round(time.monotonic() - started, 2),
        "s",
        round(peak),
        "MiB peak",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--keys", nargs="+")
    parser.add_argument("--heldout", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    setup()
    for key in args.keys or registry():
        run(key, args.heldout, args.verify)
        gc.collect()
