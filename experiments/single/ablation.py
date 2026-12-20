"""FP32 replay of the shared forward pass with deployment comparisons reported separately."""

import itertools
import json
from time import perf_counter

import numpy as np
from scipy.special import expit, logit

from experiments.frontier.assets import LOCAL as FRONTIER
from experiments.frontier.paired import sample
from experiments.frontier.wider_ap import LEVELS, cached, evaluate

from .cache import chunks
from .dataset import LOCAL, OUT
from .head import BREAKS, CELLS, decode, identity, layout, load_graph


def replay(key, tag="folded"):
    prefix = key if tag == "folded" else f"{key}_{tag}"
    with np.load(LOCAL / f"{prefix}_maps.npz") as f:
        arms = dict(f)
    _, scales = layout(load_graph(key))
    unique = []
    route = {}
    for label, op in arms.items():
        matches = [k for k in unique if np.array_equal(op, arms[k])]
        route[label] = matches[0] if matches else label
        if not matches:
            unique.append(label)
    preds = {name: {} for name in unique}
    changes = [name for name in unique if name != "original"]
    matrices = np.concatenate([arms[name] for name in changes], axis=2)
    passthrough = np.stack([(arms[name] == identity()).all(axis=1) for name in changes], axis=1)
    start = perf_counter()
    for names, params, offsets, cells, _ in chunks(key, "val"):
        for i, name in enumerate(names):
            raw = cells[offsets[i] : offsets[i + 1]]
            if len(raw) != len(CELLS):
                raise ValueError("Dense replay required")
            preds["original"][name] = decode(raw, CELLS, params[i])
            z = raw.copy()
            z[:, :2] = logit(z[:, :2].clip(1e-12, 1 - 1e-7))
            active = []
            for level, (lo, hi) in enumerate(itertools.pairwise(BREAKS)):
                block = z[lo:hi]
                block[:, 2:10] /= scales[level]
                mat = matrices[level]
                # Find all cells that could reach the cutoff in any arm.
                k = mat[:, :].reshape(31, -1, 10)[:, :, :2].reshape(31, -1)
                logits = block @ k[:30] + k[-1]
                ids = np.flatnonzero((logits >= logit(0.05) - 1e-5).any(1))
                raw_out = (block[ids] @ mat[:30] + mat[-1]).reshape(len(ids), len(changes), 10)
                raw_out[:, :, :2] = expit(raw_out[:, :, :2])
                raw_out[:, :, 2:10] *= scales[level]
                np.copyto(raw_out, raw[ids + lo, None, :10], where=passthrough[level])
                active.append((ids + lo, raw_out))
            indices = np.concatenate([k for k, _ in active])
            y = np.concatenate([v for _, v in active])
            for j, label in enumerate(changes):
                preds[label][name] = decode(y[:, j], indices, params[i])
        if len(preds["original"]) % 512 == 0:
            print(key, len(preds["original"]), round(perf_counter() - start, 1), flush=True)
    folder = LOCAL / f"{prefix}_replay"
    folder.mkdir(exist_ok=True)
    for arm, rows in preds.items():
        np.savez(folder / f"{arm}.npz", **rows)
    (folder / "routing.json").write_text(json.dumps(route))


def compare(key, tag="folded"):
    prefix = key if tag == "folded" else f"{key}_{tag}"
    folder = LOCAL / f"{prefix}_replay"
    route = json.loads((folder / "routing.json").read_text())
    draws = np.random.default_rng(7043).multinomial(61, np.ones(61) / 61, 2000)
    weights = np.vstack([np.ones((1, 61)), draws])
    samples = {}
    for arm in dict.fromkeys(route.values()):
        with np.load(folder / f"{arm}.npz") as f:
            preds = dict(f)
        samples[arm] = sample(preds, weights)
        print(key, arm, samples[arm][0], flush=True)
    baseline = samples["original"]
    full = samples[route["selected"]]
    if (FRONTIER / f"{key}_640.npz").exists():
        control = evaluate(cached(key + "_640"))
    else:
        with np.load(folder / "original.npz") as f:
            control = evaluate(dict(f))
    np.testing.assert_allclose(baseline[0], [control[k] for k in LEVELS], atol=1e-6, rtol=0)

    def stats(delta):
        ci = np.percentile(delta[1:] * 100, [2.5, 97.5], axis=0)
        return {
            k: {"pp": float(100 * delta[0, i]), "ci95": ci[:, i].tolist()} for i, k in enumerate(LEVELS)
        }

    report = {}
    for name, r in route.items():
        values = samples[r]
        report[name] = {
            "ap": dict(zip(LEVELS, values[0].tolist())),
            "minus_original": stats(values - baseline),
            "selected_minus_arm": stats(full - values),
        }
    (OUT / f"{prefix}_ablation.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    from .deploy import options

    args = options()
    for key in args.keys:
        replay(key, args.tag)
        compare(key, args.tag)
