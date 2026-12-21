"""Detecting a nonzero median and certifying an entire update are different claims."""

from __future__ import annotations

import hashlib
from time import perf_counter

import numpy as np

from experiments.selective.reserve import statistics as st

from ..common import digest, read, save
from . import external as ext
from . import fewshot, guard, score
from . import repeats as old

NAMES = ("any_scene", "any_direct", "axis")
BASE = (
    "base",
    "scene",
    "direct",
    "count8",
    "fixed_norm",
    "certified",
    "projection",
    "fallback",
)
OUT = ext.REPORT / "presence.json"


def eligible(steps):
    # A nonzero projection means that at least one coordinate's interval
    # excludes zero. Only that global null is tested. Applying all empirical
    # coordinates is a sensitivity policy, not a worst-case gain certificate.
    direct, scene, projection = (
        steps[:, :, guard.ARMS.index(k)] for k in ("direct", "scene", "projection")
    )
    axes = projection != 0.0
    present = axes.any(2, keepdims=True)
    return np.stack([scene * present, direct * present, scene * axes], axis=2)


def cohort(first, last, entries, s, i, cpp):
    rng = np.random.default_rng(old.SEED + i)
    order = old.subsets(first, s, rng)
    weights = old.fresh_trials(last, s, rng)
    expected = read(old.RESULT)["details"][s]
    if (
        expected["order"] != hashlib.sha256(str(order).encode()).hexdigest()
        or expected["test"] != hashlib.sha256(weights.tobytes()).hexdigest()
    ):
        raise ValueError("Other examples")
    gt = first.ground_truth(s)
    scenes = {k: v["scene"] for k, v in first.table(s).items()}
    labels = last.ground_truth(s)
    values = {}
    t = perf_counter()
    for k in entries:
        rows = {q: fewshot.offset(a, gt[q]) for q, a in ext.load(first, k, s).items()}
        scenarios = guard.policies(rows, order, scenes)
        actions = eligible(scenarios)
        p = ext.load(last, k, s)
        z = old.compute(cpp, p, labels, weights, actions.reshape(len(order), -1, 4))
        values[k] = z.reshape(
            len(order), len(guard.BUDGETS), len(NAMES), old.BOOT + 1, 2
        )
        print(s, k, round(perf_counter() - t, 1), flush=True)
    raw = st.balanced(
        values, sorted(entries), {k: v["family"] for k, v in entries.items()}
    )
    result = {k: raw[:, :, j] for j, k in enumerate(NAMES)}
    with np.load(old.STORE / ("guard_" + s + ".npz")) as q:
        for name in BASE:
            result[name] = q[name]
    return result


def summarize(z):
    return {
        "values": guard.summary({a: z[a] for a in NAMES}),
        "contrasts": guard.summary(
            {a + "-" + b: z[a] - z[b] for a in NAMES for b in BASE}
        ),
    }


def main():
    previous = read(guard.OUTPUT)
    if previous["program"] != digest(guard.__file__) or previous["source"] != digest(
        old.RESULT
    ):
        raise ValueError("Earlier gate changed")
    f, entries = ext.state("primary")
    g, _ = ext.state("confirm")
    reports = {}
    values = []
    kernel = old.kernel()
    for i, s in enumerate(ext.SPLITS):
        raw = cohort(f, g, entries, s, i, kernel)
        reports[s] = summarize(raw)
        values.append(raw)
        np.savez_compressed(
            old.STORE / ("presence_" + s + ".npz"), **{a: raw[a] for a in NAMES}
        )
    macro = score.cross(values)
    save(
        OUT,
        {
            "code": digest(__file__),
            "previous": digest(guard.OUTPUT),
            "budgets": guard.BUDGETS,
            "details": reports,
            "summary": summarize(macro),
            "scope": "Post-hoc on the same calibration draws and confirmation images. Under i.i.d. median-null assumptions the four sign intervals control the chance of detecting any nonzero coordinate per detector and domain. Coverage is the same as the projection policy. This does not ensure a safe full update or AP improvement.",
        },
        once=True,
    )
    for a in NAMES:
        print(a, macro[a][1:, :, 0, 1].mean(0).round(4))


if __name__ == "__main__":
    main()
