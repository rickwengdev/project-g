"""Paired event-level uncertainty over the full continuum of axis translations."""

from __future__ import annotations

import ctypes as ct
import subprocess
import sys
from collections import defaultdict
from fractions import Fraction as Q
from time import perf_counter

import numpy as np

from experiments.frontier.wider_ap import annotations
from experiments.selective.common import ROOT
from experiments.selective.explore import compare
from experiments.selective.public import pg_metrics as pg

from ..common import digest, read, save
from . import events, study

DRAWS = 4000
SEED = 342702
CHECK = tuple(map(Q, (-1, -0.5, 0, 0.5, 1)))
CPP = study.HERE / "trace.cpp"
LIB = study.WORK / "trace.so"


def trajectory(pred, target, a, axis, iou, group, changes):
    all_bins = pg.bins(np.concatenate([p[:, 4] for p in pred]))
    state = np.zeros((max(group) + 1, 1000, 2), np.int32)
    offset = 0
    for p, (t, m), g in zip(pred, target, group, strict=True):
        bins = all_bins[offset : offset + len(p)]
        offset += len(p)
        if not len(p) or not len(t):
            continue
        labels = m[:, 2]
        np.add.at(state[g, :, 0], bins, 1)
        updates = defaultdict(list)
        for i, touch in enumerate(events.possible(p, t, axis, 1)):
            arcs = [
                v
                for j in np.flatnonzero(touch)
                if (v := events.trapezoid(p[i], t[j], axis, int(j), Q(iou, 100), Q(1)))
                is not None
            ]
            for k, new in events.route(arcs, Q(1)):
                updates[k].append((i, new))
        # Deliberately recompute the complete per-frame assignment at each
        # event, independently of the incremental duplicate logic in sweep.
        seen = np.full(len(p), -1, dtype=int)
        previous = np.zeros((len(p), 2), np.int32)
        previous[:, 0] = 1
        for point, items in sorted(updates.items()):
            for i, new in items:
                seen[i] = new
            rows = np.flatnonzero(seen >= 0)
            latest = np.zeros_like(previous)
            latest[:, 0] = (seen < 0) | labels[seen]
            if len(rows):
                unique = rows[np.unique(seen[rows], return_index=True)[1]]
                latest[unique, 1] = labels[seen[unique]]
            change = latest - previous
            for j in np.flatnonzero(np.any(change != 0, 1)):
                changes[point].append((a, g, bins[j], *change[j]))
            previous = latest
    return state


def compile_kernel():
    study.WORK.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "c++",
            "-O3",
            "-std=c++17",
            "-fPIC",
            "-dynamiclib" if sys.platform == "darwin" else "-shared",
            str(CPP),
            "-o",
            str(LIB),
        ],
        check=True,
    )
    kernel = ct.CDLL(str(LIB)).bootstrap
    kernel.restype = ct.c_int
    kernel.argtypes = (
        [ct.c_int] * 5
        + [np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")] * 6
        + [np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")] * 3
    )
    return kernel


def compute(kernel, files, axis, iou, draws):
    t = perf_counter()
    gt = annotations()
    targets = list(gt.values())
    _, group = np.unique([k.split("/", 1)[0] for k in gt], return_inverse=True)
    mass = np.bincount(group, weights=[v[:, 2].sum() for _, v in targets]).astype(
        np.int32
    )
    n = len(mass)
    assert n == 61 and mass.sum() == 31958
    changes = defaultdict(list)
    initial = np.stack(
        [
            trajectory([p[k] for k in gt], targets, a, axis, iou, group, changes)
            for a, p in enumerate(files)
        ]
    )
    points = sorted(set(changes) | {(q, 0) for q in CHECK})
    records = np.array([e for point in points for e in changes[point]], np.int32)
    ptr = np.cumsum([0, *[len(changes[p]) for p in points]], dtype=np.int32)
    requested = np.array([points.index((q, 0)) for q in CHECK], np.int32)
    # After each change the state persists to the next change. At an
    # isolated vertex both endpoints are equal. x=0 is always a probe.
    distance = np.array(
        [
            max(0.0, float(t), -float(points[min(i + 1, len(points) - 1)][0]))
            for i, (t, _) in enumerate(points)
        ]
    )
    weights = np.vstack(
        [
            np.ones(n, np.int32),
            np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), draws),
        ]
    ).astype(np.int32)
    nominal = np.empty(len(points))
    buf = np.empty((len(weights), len(CHECK) + 4))
    assert records.shape == (int(ptr[-1]), 5) and initial.shape == (2, n, 1000, 2)
    assert (
        (records[:, 0] >= 0)
        & (records[:, 0] < 2)
        & (records[:, 1] >= 0)
        & (records[:, 1] < n)
        & (records[:, 2] >= 0)
        & (records[:, 2] < 1000)
    ).all()
    print(
        "starting",
        axis,
        iou,
        len(points),
        len(records),
        round(perf_counter() - t, 2),
        flush=True,
    )
    status = kernel(
        n,
        1000,
        len(points),
        len(weights),
        len(CHECK),
        initial,
        weights,
        mass,
        ptr,
        records,
        requested,
        distance,
        nominal,
        buf,
    )
    if status or not np.isfinite(buf).all():
        raise ArithmeticError("Bootstrap failure")
    a = study.AXES[axis]
    base = read(study.REPORT / "quartet.json")["axes"][a][str(iou)]
    check = [
        base["minimum"],
        base["maximum"],
        base["radius"] if base["radius"] is not None else 2.0,
    ]
    np.testing.assert_allclose(buf[0, 1:4], check, atol=1.0e-8, rtol=0.0)
    ref = read(study.OUT.parent / "selective/explore/val/paired_decision.json")[
        "fusion_conditions"
    ]
    for i, x in enumerate(CHECK):
        col = buf[:, 4 + i]
        if iou == 75:
            original = ref["original" if not x else f"{a}{float(x):+g}px"]
            np.testing.assert_allclose(
                [col[0], *np.quantile(col[1:], [0.025, 0.975])],
                [original["delta_pp"], *original["ci95_pp"]],
                atol=1.0e-8,
                rtol=0,
            )
    np.savez_compressed(
        study.WORK / f"bootstrap_{a}_{iou}.npz",
        nominal=nominal,
        stats=buf,
        distance=distance,
        t=np.array([float(x) for x, _ in points]),
        phase=np.array([j for _, j in points]),
    )
    critical = float(np.quantile(buf[1:, 0], 1 - 0.05 / 4))

    def radius(values):
        return (
            float(distance[values <= 1.0e-10].min())
            if (values <= 1.0e-10).any()
            else None
        )

    result = {
        "observed_states": len(points),
        "maximum_sup95": float(np.quantile(buf[1:, 0], 0.95)),
        "bonferroni_sup95": critical,
        "first_observed": base["radius"],
        "inverted_radius_limits": [
            radius(nominal - critical),
            radius(nominal + critical),
        ],
        "no_loss_through_one": float(np.mean(buf[1:, 3] > 1.0)),
        "nominal_ci": np.quantile(buf[1:, 6], [0.025, 0.975]).tolist(),
        "point_estimates": buf[0, 4:].tolist(),
        "ci_probes": np.quantile(buf[1:, 4:], [0.025, 0.975], axis=0).tolist(),
    }
    print(
        "complete",
        axis,
        iou,
        result["inverted_radius_limits"],
        round(perf_counter() - t, 2),
        flush=True,
    )
    return result


def main(draws):
    kernel = compile_kernel()
    raw = [
        compare.read(f)
        for f in [
            ROOT / "explore/warm_quartet_dynamic.npz",
            ROOT / "consensus/quartet_consensus_v2.npz",
        ]
    ]
    info = {}
    for i, k in enumerate(study.AXES):
        info[k] = {}
        for iou in (75, 50):
            info[k][str(iou)] = compute(kernel, raw, i, iou, draws)
    save(
        study.REPORT / "simultaneous.json",
        {
            "study": digest(study.REPORT / "quartet.json"),
            "scope": "Exploratory paired bootstrap of 61 event categories over complete axis curves, 1000 original score bins. Raw sup-norm band percentiles, Bonferroni for four curves. Inversion at zero gives limits on the first loss of a positive lead. Null radius means no crossing within 1 pixel. Not a distribution of label offsets.",
            "probes": [float(q) for q in CHECK],
            "seed": SEED,
            "draws": draws,
            "kernel": digest(CPP),
            "script": digest(__file__),
            "axes": info,
        },
        once=True,
    )


if __name__ == "__main__":
    main(DRAWS)
