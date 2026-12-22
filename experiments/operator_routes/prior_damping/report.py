"""Tables, intervals and the literal decision rules.

usage: report {dev|confirm}
"""

from . import threads  # noqa: F401

import csv
import json
import sys

import numpy as np

from . import core, files, freeze, nets, run, series_cut, tokens

REPORT = freeze.REPORT
RESAMPLES = 5000
METRICS = ("kl", "agreement", "logit_error")
OURS, IDENTITY, SHUFFLED = (core.ARMS.index(k) for k in ("A14", "A3", "A13"))
LINEAR = [core.ARMS.index(k) for k in ("A6", "A7")]
SIMPLE = [core.ARMS.index(k) for k in core.SIMPLE]


def summary(M):
    """M: (draws, arms, 4, inputs) from core.compare. Mean KL, agreement in points, error ratio."""
    kl, same, err, size = np.moveaxis(M.astype("d"), 2, 0)
    return np.stack([kl.mean(2), 100 * same.mean(2), err.sum(2) / size.sum(2)])


def counts(rng, size):
    return rng.multinomial(size, np.full(size, 1 / size), RESAMPLES).astype("d")


def resampled(K, rng):
    """K: (rows, arms, columns). Means of every arm when rows and columns are redrawn together."""
    rows, cols = counts(rng, K.shape[0]), counts(rng, K.shape[2])
    total = np.stack([((rows @ K[:, i]) * cols).sum(1) for i in range(K.shape[1])], 1)
    return total / (K.shape[0] * K.shape[2])


def interval(v):
    return [float(q) for q in np.quantile(v, (0.025, 0.975))]


def compare(K, seed=20261222):
    """Ratio of mean KL, A14 over every arm and over the best simple arm of the same data."""
    K = K.astype("d")
    boot, point = resampled(K, np.random.default_rng(seed)), K.mean((0, 2))
    usable = [i for i in SIMPLE if np.isfinite(point[i])]
    best = min(usable, key=lambda i: point[i])
    rows = {
        k: {"ratio": point[OURS] / point[i], "interval": interval(boot[:, OURS] / boot[:, i])}
        for i, k in enumerate(core.ARMS) if i != OURS and np.isfinite(point[i])
    }
    gain = point[IDENTITY] - point[OURS]
    return {
        "best_simple": core.ARMS[best], **rows[core.ARMS[best]], "against": rows,
        "interval_when_best_is_chosen_again": interval(boot[:, OURS] / boot[:, usable].min(1)),
        "permuted_share": (point[IDENTITY] - point[SHUFFLED]) / gain if gain > 0 else None,
        "over_ours": {core.ARMS[i]: point[i] / point[OURS] for i in LINEAR},
    }


def table(values, names=METRICS):
    """values: (metrics, draws, arms)."""
    return {
        k: {n: float(v) for n, v in zip(names, values.mean(1)[:, i])}
        for i, k in enumerate(core.ARMS) if np.isfinite(values[0, 0, i])
    }


def photo_results(group, size, rows):
    out = {}
    for n in sorted({n for n, _ in run.grid(group, size)}):
        cells = [np.load(run.file(group, size, n, s)) for m, s in run.grid(group, size) if m == n]
        for layer in ("pooled", "hidden"):
            M = np.stack([c[f"{layer}_metrics"] for c in cells])
            knobs = np.stack([c[f"{layer}_knobs"] for c in cells])
            values = summary(M)
            rows += long_rows(f"mobilenet_{size}_{layer}", n, values, knobs)
            out[f"{layer}_{n}"] = {"draws": len(M), "arms": table(values), **compare(M[:, :, 0])}
    return out


def long_rows(setting, n, values, knobs):
    return [
        [setting, n, s, k, *(f"{v:.6g}" for v in values[:, s, i]), *(f"{v:g}" for v in knobs[s, i])]
        for s in range(values.shape[1]) for i, k in enumerate(core.ARMS) if np.isfinite(values[0, s, i])
    ]


def token_results(group, rows):
    out = {}
    for layer in tokens.LAYERS:
        for count in tokens.PASSAGES:
            n = count * tokens.LENGTH
            cells = [np.load(tokens.OUT / f"{group}_{layer}_{n}_{s}.npz") for s in range(tokens.DRAWS[group])]
            M = np.stack([c["metrics"] for c in cells])
            values = summary(M.reshape(*M.shape[:3], -1))
            rows += long_rows(f"gpt2_mlp_{layer}", n, values, np.stack([c["knobs"] for c in cells]))
            out[f"layer{layer}_{n}"] = {
                "draws": len(M), "arms": table(values), **compare(M[:, :, 0].mean(-1)),
            }
    return out


def series_values(group, keep_count):
    """(tasks, networks, sizes, draws, uncut + arms, 4 metrics)."""
    return np.stack([
        np.stack([
            np.load(series_cut.OUT / f"{group}_{keep_count}_{t}_{k}_{s}.npz")["values"]
            for k in nets.KINDS for s in nets.SEEDS
        ]) for t in nets.GROUPS[group]
    ])


def series_results(group, keep_count):
    V = series_values(group, keep_count)
    out = {"uncut_accuracy": float(V[..., 0, 3].mean())}
    for i, n in enumerate(series_cut.SIZES):
        A = V[:, :, i, :, 1:]
        K = A[..., 0].mean(1)
        own = table(np.moveaxis(A.mean((0, 1)), -1, 0), (*METRICS, "accuracy"))
        log = np.log(K.mean(1).clip(1e-12))
        for j, k in enumerate(core.ARMS):
            if k in own:
                own[k]["geometric_ratio_of_ours"] = float(np.exp((log[:, OURS] - log[:, j]).mean()))
                own[k]["tasks_where_ours_is_lower"] = int((log[:, OURS] < log[:, j]).sum())
        out[str(n)] = {"arms": own, **compare(K.transpose(1, 2, 0))}
    return out


def severity(group="dev"):
    """Accuracy points lost by the mean-only arm A1, for both cuts."""
    cost = {}
    for keep_count in (24, 12):
        V = series_values(group, keep_count)[..., 3]
        cost[keep_count] = float((V[..., 0] - V[..., 1]).mean())
    return cost


def decide(small, series):
    layers = {k: small[f"{k}_64"] for k in ("pooled", "hidden")}
    success = {k: v["interval"][1] < 1 for k, v in layers.items()}
    shares = {k: v["permuted_share"] for k, v in layers.items()}
    near = {a: all(v["over_ours"][a] <= 1.02 for v in layers.values()) for a in ("A6", "A7")}
    second = series["16"]
    return {
        "success_by_layer": success,
        "prediction_met": {"pooled": layers["pooled"]["ratio"] <= 0.93, "hidden": layers["hidden"]["ratio"] <= 0.90},
        "stop_both_layers_fail": not any(success.values()),
        "narrow_one_layer_fails": sum(success.values()) == 1,
        "permuted_share_of_gain": shares,
        "stop_permuted_control": any(v is None or v > 1 / 3 for v in shares.values()),
        "linear_within_2_percent_on_both": near,
        "stop_linear_is_enough": any(near.values()),
        "series_counts_as_second_family": second["interval"][1] < 1,
    }


def main(group):
    rows, result = [], {}
    if group == "dev":
        result["severity"] = severity()
        keep_count = next((k for k, v in result["severity"].items() if v >= 3), 12)
        result["keep_count"] = keep_count
        result["large"] = photo_results(group, "large", rows)
    else:
        keep_count = json.loads(freeze.FREEZE.read_text())["choices"]["series_keep_count"]
        result["small"] = photo_results(group, "small", rows)
        result["large"] = photo_results(group, "large", rows)
    result["series"] = series_results(group, keep_count)
    result["gpt2"] = token_results(group, rows)
    if group == "confirm":
        result["decision"] = decide(result["small"], result["series"])
        files.save_arrays(run.OUT.parent / "series_confirm.npz", values=series_values(group, keep_count).astype("f"),
                          tasks=np.array(nets.GROUPS[group]), sizes=series_cut.SIZES, arms=("uncut", *core.ARMS))
    files.save_json(REPORT / ("result.json" if group == "confirm" else "dev_result.json"), result)
    with open(REPORT / f"{group}_draws.csv", "w", newline="") as f:
        csv.writer(f).writerows([["setting", "n", "draw", "arm", *METRICS, "a", "lam"], *rows])


if __name__ == "__main__":
    main(sys.argv[1])
