"""Post-hoc sign-interval refusals following the repeated calibration experiment."""

from __future__ import annotations

import hashlib
from time import perf_counter

import numpy as np

from experiments.selective.reserve import statistics as st

from .. import median
from ..common import digest, read, save
from . import external as ext
from . import fewshot, score
from . import repeats as old

ARMS = (
    "direct",
    "scene",
    "count8",
    "fixed_norm",
    "certified",
    "projection",
    "fallback",
)
BUDGETS = (4, 8, 16, 32, 64)
OUTPUT = ext.REPORT / "gate_sensitivity.json"


def policies(rows, order, lookup):
    frame = {k: np.median(q, axis=0) for k, q in rows.items() if len(q)}
    z = np.zeros((len(order), len(BUDGETS), len(ARMS), 4))
    for i, ids in enumerate(order):
        for j, n in enumerate(BUDGETS):
            subset = ids[:n]
            q = np.concatenate([rows[k] for k in subset])
            by_scene = {}
            for k in subset:
                if k in frame:
                    by_scene.setdefault(lookup[k], []).append(frame[k])
            if not by_scene:
                continue
            values = np.stack(
                [
                    a[0] if len(a) == 1 else np.median(a, axis=0)
                    for a in by_scene.values()
                ]
            )
            result = median.solve(values)
            if len(q) >= 4:
                z[i, j, 0] = np.median(q, axis=0)
            if len(values) >= 4:
                z[i, j, 1] = result["median"]
            if len(values) >= 8:
                z[i, j, 2] = result["median"]
            if len(values) >= 4 and np.linalg.norm(result["median"]) > 0.1:
                z[i, j, 3] = result["median"]
            for h, k in enumerate(("certified", "projection", "fallback"), start=4):
                z[i, j, h] = result[k]
    return z


def run(first, last, entries, s, i, cpp):
    seed = np.random.default_rng(old.SEED + i)
    order = old.subsets(first, s, seed)
    test = old.fresh_trials(last, s, seed)
    checks = read(old.RESULT)["details"][s]
    if (
        checks["order"] != hashlib.sha256(str(order).encode()).hexdigest()
        or checks["test"] != hashlib.sha256(test.tobytes()).hexdigest()
    ):
        raise ValueError("Different calibration or bootstrap")
    train_labels = first.ground_truth(s)
    scenes = {k: t["scene"] for k, t in first.table(s).items()}
    test_labels = last.ground_truth(s)
    families = {k: r["family"] for k, r in entries.items()}
    samples = {}
    counts = {}
    t = perf_counter()
    for k in entries:
        x = ext.load(first, k, s)
        p = ext.load(last, k, s)
        pairs = {name: fewshot.offset(q, train_labels[name]) for name, q in x.items()}
        steps = policies(pairs, order, scenes)
        trials = old.compute(
            cpp, p, test_labels, test, steps.reshape(len(order), -1, 4)
        )
        samples[k] = trials.reshape(
            len(order), len(BUDGETS), len(ARMS), old.BOOT + 1, 2
        )
        counts[k] = np.any(steps[1:] != 0.0, axis=3).mean(0)
        print(s, k, round(perf_counter() - t, 2), flush=True)
    all_values = st.balanced(samples, sorted(entries), families)
    q = {a: all_values[:, :, j] for j, a in enumerate(ARMS)}
    active = st.balanced(counts, sorted(entries), families)
    with np.load(old.STORE / (s + ".npz")) as earlier:
        np.testing.assert_allclose(
            q["direct"], earlier["direct"][:, 2:], rtol=0.0, atol=1.0e-8
        )
        q["base"] = earlier["base"][:, 2:]
    return q, active


def summary(data):
    return {
        arm: [old.summaries(a[:, j]) for j in range(len(BUDGETS))]
        for arm, a in data.items()
    }


def details(data, coverage):
    comparisons = {
        a + "-" + b: data[a] - data[b]
        for a, b in [
            ("certified", "direct"),
            ("certified", "count8"),
            ("certified", "fixed_norm"),
            ("fallback", "certified"),
        ]
        + [(a, "base") for a in ARMS]
    }
    return {
        "values": summary(data),
        "contrasts": summary(comparisons),
        "coverage": dict(zip(ARMS, (coverage.T * 100).tolist(), strict=True)),
    }


def main():
    old_result = read(old.RESULT)
    if old_result["program"] != digest(old.__file__) or old_result["kernel"] != digest(
        old.CPP
    ):
        raise ValueError("Earlier study drift")
    first, entries = ext.state("primary")
    last, _ = ext.state("confirm")
    measures = {}
    all_values = []
    cov = []
    cpp = old.kernel()
    for i, s in enumerate(ext.SPLITS):
        q, c = run(first, last, entries, s, i, cpp)
        measures[s] = details(q, c)
        all_values.append(q)
        cov.append(c)
        np.savez_compressed(old.STORE / ("guard_" + s + ".npz"), **q)
    overall = score.cross(all_values)
    doc = {
        "source": digest(old.RESULT),
        "program": digest(__file__),
        "rule": digest(median.__file__),
        "scope": "Post-hoc after seeing OI deterioration in the same test cohorts. 256 paired calibration samples as in calibration_sensitivity. Four coordinates per occasion, with median per matched scene. The Bonferroni sign intervals are for a conditional median vector under i.i.d. matched scenes, not for AP, test images or all files at once. fixed_norm uses 0.1 after seeing the data. count8 uses at least eight supported scenes.",
        "budgets": BUDGETS,
        "details": measures,
        "aggregate": details(overall, np.mean(cov, 0)),
    }
    save(OUTPUT, doc, once=True)
    for a, b in overall.items():
        print(a, b[1:, :, 0, 1].mean(0), flush=True)


if __name__ == "__main__":
    main()
