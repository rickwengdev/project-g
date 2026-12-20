"""Convert independent peer observations to one shared set of operator coordinates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .. import models, peers
from ..common import OUT, digest, save
from ..explore import pool
from ..explore import transfer as prior
from . import solver

HERE = Path(__file__).parent
REPORT = OUT / "delta"
PLAN = HERE / "plan.json"
RULES = REPORT / "corrections.json"
EDGES = np.array([16.0, 32.0, 64.0])


def group(p):
    return np.searchsorted(
        EDGES, np.sqrt(p[:, 2:4].astype(float).clip(0).prod(1)), side="right"
    )


def design(idx):
    return np.column_stack([np.ones(len(idx)), np.asarray(idx) - 1.5])


def displacement(p, t):
    """Post-NMS center and log-scale residuals, one row per aligned pair."""
    if np.any(p[:, 2:4] <= 0) or np.any(t[:, 2:4] <= 0):
        raise ValueError("Invalid geometry")
    return np.column_stack(
        [
            t[:, :2] - p[:, :2] + 0.5 * (t[:, 2:4] - p[:, 2:4]),
            np.log(t[:, 2:4].astype(float) / p[:, 2:4]),
        ]
    )


def teacher_bias(k, gt):
    arr = []
    for key, p in list(prior.detections(k).items())[: prior.N]:
        b = gt[key]
        b = b[(b[:, 4] == 0) & (b[:, 2] > 0) & (b[:, 3] > 0), :4]
        if not len(b) or not len(p):
            continue
        iou = pool.iou(p, b)
        j = iou.argmax(1)
        ix = np.flatnonzero(iou.max(1) >= 0.4)
        ix = ix[np.unique(j[ix], return_index=True)[1]]
        if len(ix):
            arr.append(displacement(p[ix].astype(float), b[j[ix]].astype(float)))
    return np.median(np.vstack(arr), axis=0)


def observations(k, teachers):
    ref = peers.peers(k)
    families = [models.family(a) for a in ref]
    if models.family(k) in families or len(set(families)) != len(families):
        raise ValueError("Require unique external families")
    chunks = []
    for n, (name, p) in enumerate(list(prior.detections(k).items())[prior.N :]):
        per = np.full((len(p), len(ref), 4), np.nan)
        for col, other in enumerate(ref):
            t = prior.detections(other)[name]
            i, j = peers.mutual(p, t)
            per[i, col] = displacement(p[i], t[j]) + teachers[other]
        keep = np.isfinite(per[:, :, 0]).sum(1) >= peers.QUORUM
        if keep.any():
            chunks.append((np.full(int(keep.sum()), n), group(p[keep]), per[keep]))
    if not chunks:
        raise ValueError("No supported correspondences")
    frames, idx, banks = [np.concatenate(t) for t in zip(*chunks, strict=True)]
    # Keep the same rows for all scenarios, including a three-of-four deletion.
    scenarios = [np.nanmedian(banks, axis=1)]
    for i in range(len(ref)):
        scenarios.append(np.nanmedian(np.delete(banks, i, axis=1), axis=1))
    return frames, idx, np.stack(scenarios), ref


def solve_blocks(frames, idx, values):
    ok = []
    estimates = []
    sizes = []
    for j in range(4):
        mask = idx == j
        if mask.sum() >= 24 and len(np.unique(frames[mask])) >= 8:
            ok.append(j)
            sizes.append(int(mask.sum()))
            estimates.append(np.median(values[:, mask, :], axis=1))
    total = np.median(values, axis=1)
    if len(frames) < 24 or len(np.unique(frames)) < 8:
        raise ValueError("Insufficient overall evidence")
    const = [solver.solve([[1.0]], total[:, j : j + 1]) for j in range(4)]
    affine = []
    if len(ok) >= 2:
        obs = np.stack(estimates, axis=1)
        affine = [
            solver.solve(design(ok), obs[:, :, j], weights=sizes) for j in range(4)
        ]
    coeff = {}
    for name in (
        "constant2",
        "constant4_plain",
        "constant4",
        "affine2",
        "affine4_plain",
        "affine4",
    ):
        key = "ordinary" if name.endswith("plain") else "delta"
        t = np.tile(np.column_stack([getattr(s, key) for s in const]), (4, 1))
        if name.startswith("affine") and affine:
            t[ok] = design(ok) @ np.column_stack([getattr(s, key) for s in affine])
        if name.endswith("2"):
            t[:, 2:] = 0.0
        coeff[name] = t.tolist()
    return {
        "groups": ok,
        "counts": sizes,
        "pairs": len(frames),
        "coeff": coeff,
        "constant": [s.receipt() for s in const],
        "affine": [s.receipt() for s in affine],
    }


def apply(p, table):
    a = np.asarray(p)
    b = np.asarray(table, float)
    if a.ndim != 2 or a.shape[1] != 5 or b.shape != (4, 4) or not np.isfinite(b).all():
        raise ValueError("Expected finite corrections and five-column proposals")
    y = a.copy()
    shift = b[group(a)]
    wh = a[:, 2:4].astype(float)
    size = wh * np.exp(shift[:, 2:4])
    y[:, :2] = a[:, :2].astype(float) + shift[:, :2] + 0.5 * (wh - size)
    y[:, 2:4] = size
    if not np.isfinite(y).all():
        raise ArithmeticError("Nonfinite result")
    return y


def main():
    if RULES.exists():
        raise FileExistsError("The exploratory corrections are frozen.")
    # Only teacher predictions are matched to labels. The labelled target
    # baseline below is never an input to the transfer equations.
    source = prior.split_labels(0, prior.N)
    teachers = {k: teacher_bias(k, source) for k in peers.REFERENCES}
    keys = sorted(set(models.FILES) - {"y5p"})
    records = {}
    for k in keys:
        frames, idx, values, refs = observations(
            k, {a: teachers[a] for a in peers.peers(k)}
        )
        record = solve_blocks(frames, idx, values)
        record.update(
            refs=refs, family=models.family(k), weight=digest(models.FILES[k])
        )
        records[k] = record
        print(k, record["pairs"], record["groups"], flush=True)
    # The unshrunk center must reproduce the previous calibrated rule exactly.
    control = json.loads((prior.REPORT / "rules.json").read_text())["models"]
    for k, r in records.items():
        np.testing.assert_allclose(
            r["coeff"]["constant4_plain"][0][:2],
            control[k]["corrected"],
            atol=1.0e-8,
            rtol=0,
        )
    save(
        RULES,
        {
            "plan": digest(PLAN),
            "solver": digest(solver.__file__),
            "calibration": digest(__file__),
            "models": records,
            "teachers": {k: v.tolist() for k, v in teachers.items()},
        },
    )


if __name__ == "__main__":
    main()
