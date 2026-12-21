"""Condition the fixed external confirmation test on many primary-label samples."""

from __future__ import annotations

import ctypes as ct
import hashlib
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.selective import peers
from experiments.selective.public.pg_metrics import bins
from experiments.selective.reserve import statistics as st

from ..common import digest, read, save
from . import calibrate as cal
from . import external as ext
from . import fewshot, score

CPP = Path(__file__).with_suffix(".cpp").with_name("resample.cpp")
BUDGETS = (1, 2, 4, 8, 16, 32, 64)
COUNT = 256
BOOT = 4
SEED = 2420192
ARMS = ("base", "worst4", "direct", "after", "peer", "peer_after", "direct_one")
STORE = ext.WORK / "repeats"
RESULT = ext.REPORT / "calibration_sensitivity.json"


def kernel():
    STORE.mkdir(exist_ok=True, parents=True)
    path = STORE / "score.so"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-ffp-contract=off",
            "-dynamiclib" if sys.platform == "darwin" else "-shared",
            "-fPIC",
            str(CPP),
            "-o",
            str(path),
        ],
        check=True,
    )
    f = ct.CDLL(str(path)).evaluate

    def arg(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype, flags="C_CONTIGUOUS")

    f.argtypes = [ct.c_int] * 4 + [
        arg(t) for t in ("i", "i", "d", "i", "f", "i", "i", "d", "d")
    ]
    f.restype = ct.c_int
    return f


def encode(keys, items):
    return np.asarray([0, *[len(items[i]) for i in keys]], dtype="i").cumsum(dtype="i")


def compute(run, p, gt, w, d):
    keys = sorted(gt)
    assert set(keys) == set(p)
    rows = np.vstack([p[k] for k in keys])
    x = np.ascontiguousarray(rows[:, :4], dtype="f")
    ids = np.ascontiguousarray(bins(rows[:, 4]), dtype="i")
    assert len(ids) == len(x) and 0 <= ids.min() <= ids.max() < 1000
    off = encode(keys, p)
    boxes = {k: gt[k][0] for k in keys}
    b = np.ascontiguousarray(np.concatenate([boxes[k] for k in keys]), dtype="d")
    m = np.ascontiguousarray(np.concatenate([gt[k][1] for k in keys]), dtype="i")
    assert b.shape == (len(m), 4) and np.isfinite(b).all()
    motion = np.ascontiguousarray(d, dtype="d").copy()
    motion[:, :, 2:] = np.exp(motion[:, :, 2:])
    steps, arms, c = motion.shape
    assert (
        c == 4 and np.isfinite(motion).all() and w.shape == (steps, BOOT + 1, len(keys))
    )
    values = np.zeros((steps, arms, BOOT + 1, 2), "d")
    ret = run(
        len(keys),
        steps,
        BOOT + 1,
        arms,
        off,
        encode(keys, boxes),
        b,
        m,
        x,
        ids,
        w,
        motion,
        values,
    )
    if (
        ret != 0
        or not np.isfinite(values).all()
        or values.min() < 0
        or values.max() > 100.00000001
    ):
        raise ArithmeticError("Invalid score")
    return values


def subsets(r, s, rng):
    frames = r.table(s)
    source = fewshot.ids(frames, s)
    scene = {}
    for k in source:
        scene.setdefault(frames[k]["scene"], []).append(k)
    groups = list(scene.values())
    ids = [source[:64]]
    for _ in range(COUNT):
        which = rng.choice(len(groups), 64, replace=False)
        ids.append([groups[i][rng.integers(len(groups[i]))] for i in which])
    return ids


def estimate(rows, order):
    values = np.full((len(order), len(BUDGETS), 4), np.nan)
    counts = np.zeros(values.shape[:2], dtype=int)
    for i, sequence in enumerate(order):
        z = [rows[k] for k in sequence]
        n = np.cumsum([len(v) for v in z])
        all_values = np.concatenate(z)
        for j, goal in enumerate(BUDGETS):
            m = n[goal - 1]
            if m > 0:
                values[i, j] = np.median(all_values[:m], axis=0)
                counts[i, j] = m
    return values, counts


def peer_estimate(bank, count, k):
    data = np.stack([bank[m] for m in peers.peers(k)])
    enough = np.stack([count[m] >= 4 for m in peers.peers(k)])
    use = np.sum(enough, axis=0) >= 3
    data[~enough] = np.nan
    m = np.zeros(data.shape[1:])
    m[use] = np.nanmedian(data[:, use], axis=0)
    return m, use


def fresh_trials(r, s, rng):
    z = r.scene_ids(s)
    n = max(z) + 1
    w = np.ones((COUNT + 1, BOOT + 1, len(z)), np.int32)
    ids = rng.multinomial(n, np.full(n, 1.0 / n), size=(COUNT + 1, BOOT))
    w[:, 1:] = ids[:, :, z]
    return w


def summaries(v):
    original = v[0, 0]
    x = v[1:, 0]
    y = v[1:, 1:].reshape(-1, 2)

    def interval(t):
        return np.quantile(t, [0.025, 0.975], axis=0).T.tolist()

    return {
        "fixed": original.tolist(),
        "average": x.mean(0).tolist(),
        "random_calibration": interval(x),
        "calibration_and_test": interval(y),
        "positive_pct": (100 * np.mean(x > 1.0e-8, axis=0)).tolist(),
        "negative_pct": (100 * np.mean(x < -1.0e-8, axis=0)).tolist(),
    }


def summarize(out):
    return {
        a: [summaries(v[:, j]) for j in range(len(BUDGETS))] for a, v in out.items()
    }


def domain(run, first, second, entries, s, index):
    start = perf_counter()
    rng = np.random.default_rng(SEED + index)
    order = subsets(first, s, rng)
    train_gt = first.ground_truth(s)
    sizes = first.table(s)
    test_sizes = second.table(s)
    gt = second.ground_truth(s)
    weights = fresh_trials(second, s, rng)
    bank, counts, post, cn = {}, {}, {}, {}
    for k, e in entries.items():
        p = ext.load(first, k, s)
        raw = {i: fewshot.offset(z, train_gt[i]) for i, z in p.items()}
        calibrated = {
            i: fewshot.offset(cal.apply(e, "worst4", z, sizes[i]["wh"]), train_gt[i])
            for i, z in p.items()
        }
        bank[k], counts[k] = estimate(raw, order)
        post[k], cn[k] = estimate(calibrated, order)
    original = read(ext.REPORT / "confirm.json")["panels"][s]["models"]
    pinned = fewshot.sealed()[s]["models"]
    fam = {k: v["family"] for k, v in entries.items()}
    by_m = {}
    support = {}
    for k, e in entries.items():
        m = counts[k] >= 4
        n = cn[k] >= 4
        direct = np.where(m[:, :, None], bank[k], 0.0)
        weak = np.where((counts[k] > 0)[:, :, None], bank[k], 0.0)
        adjusted = np.where(n[:, :, None], post[k], 0.0)
        donated, out = peer_estimate(bank, counts, k)
        shared, ok = peer_estimate(post, cn, k)
        support[k] = np.stack(
            [a[1:].mean(0) for a in (m, n, out, ok, counts[k] > 0)], axis=1
        )
        p = ext.load(second, k, s)
        prepared = {
            i: cal.apply(e, "worst4", v, test_sizes[i]["wh"]) for i, v in p.items()
        }
        zero = np.zeros((COUNT + 1, 1, 4))
        left = compute(
            run, p, gt, weights, np.concatenate([zero, direct, donated, weak], axis=1)
        )
        right = compute(
            run, prepared, gt, weights, np.concatenate([zero, adjusted, shared], axis=1)
        )
        width = len(BUDGETS)
        results = {
            "base": np.repeat(left[:, :1], width, axis=1),
            "worst4": np.repeat(right[:, :1], width, axis=1),
        }
        for a, idx, ref in [
            ("direct", 0, left),
            ("peer", 1, left),
            ("direct_one", 2, left),
            ("after", 0, right),
            ("peer_after", 1, right),
        ]:
            results[a] = ref[:, 1 + idx * width : 1 + (idx + 1) * width]
        for label in ("base", "worst4"):
            np.testing.assert_allclose(
                results[label][0, 0, 0], original[k][label]["ap"], rtol=0.0, atol=1.0e-8
            )
        for j, num in enumerate(BUDGETS):
            for name, ref, target in (
                ("direct", direct, "direct"),
                ("after", adjusted, "direct_after"),
                ("peer_after", shared, "peers_after"),
            ):
                if num in fewshot.BUDGETS:
                    q = target + str(num)
                    np.testing.assert_allclose(
                        ref[0, j], pinned[k][q]["delta"], rtol=0.0, atol=1.0e-12
                    )
                    np.testing.assert_allclose(
                        results[name][0, j, 0],
                        original[k][q]["ap"],
                        rtol=0.0,
                        atol=1.0e-8,
                    )
        if k in ("y7", "scrfd34plain", "yunet", "m6s"):
            t = fewshot.apply(p[next(iter(p))], {"delta": direct[4, -1]})
            assert np.isfinite(t).all()
            moved = {
                i: fewshot.apply(x, {"delta": direct[4, -1]}) for i, x in p.items()
            }
            np.testing.assert_allclose(
                results["direct"][4, -1],
                score.distributions(moved, gt, weights[4]).T,
                rtol=0.0,
                atol=1.0e-8,
            )
        by_m[k] = results
        print(s, k, round(perf_counter() - start, 1), flush=True)
    pooled = {
        a: st.balanced({k: v[a] for k, v in by_m.items()}, sorted(entries), fam)
        for a in ARMS
    }
    coverage = st.balanced(support, sorted(entries), fam)
    return pooled, {
        "scores": summarize(pooled),
        "support": coverage.tolist(),
        "order": hashlib.sha256(str(order).encode()).hexdigest(),
        "test": hashlib.sha256(weights.tobytes()).hexdigest(),
    }


def main():
    run = kernel()
    first, entries = ext.state("primary")
    second, _ = ext.state("confirm")
    aggregate = []
    details = {}
    for i, s in enumerate(ext.SPLITS):
        rows, details[s] = domain(run, first, second, entries, s, i)
        aggregate.append(rows)
        np.savez_compressed(STORE / (s + ".npz"), **rows)
    macro = score.cross(aggregate)
    contrasts = {
        a + "-" + b: macro[a] - macro[b]
        for a, b in [
            ("direct", "base"),
            ("peer_after", "base"),
            ("peer", "direct"),
            ("peer_after", "direct"),
            ("after", "direct"),
            ("peer_after", "peer"),
            ("direct_one", "direct"),
        ]
    }
    out = {
        "program": digest(__file__),
        "kernel": digest(CPP),
        "confirm": digest(ext.REPORT / "confirm.json"),
        "budgets": BUDGETS,
        "draws": COUNT,
        "test_replicates": BOOT,
        "seed": SEED,
        "details": details,
        "averages": summarize(macro),
        "comparisons": summarize(contrasts),
        "support_columns": ["direct", "after", "peer", "peer_after", "direct_one"],
        "scope": "Secondary sensitivity conditional on observed primary and confirmation cohorts. Uniform sampling of distinct primary scenes within each domain, one random image per scene, nested label budgets. Original source offset needs four face pairs; direct_one uses one. Every model uses the same scene draws. The fixed point reproduces the original hashed prefix and its 16/64 evaluations. Intervals are empirical spread over calibration choices with or without paired test scene resampling, not another independent test or a population guarantee.",
    }
    save(RESULT, out, once=True)
    for a in ARMS:
        print(a, [round(t["average"][1], 3) for t in out["averages"][a]], flush=True)


if __name__ == "__main__":
    main()
