"""Matched image bootstrap, recomputing the OLS denominator in every draw."""

from __future__ import annotations

import csv

import numpy as np

from ...common import digest, read, save
from . import launch

DRAWS = 10000
PRIMARY = (
    ("white_bound", "ols", "top1", 1),
    ("white_bound", "white_radial", "top1", 1),
    ("white_bound", "white_bound_mean", "top1", 1),
    ("white_bound", "plain_bound", "logit_ratio", -1),
)


def values(v, arms):
    p = v.mean(axis=0)
    return {
        "top1": 100 * p[:, 0],
        "top5": 100 * p[:, 1],
        "agreement": 100 * p[:, 2],
        "logit_ratio": p[:, 3] / p[arms.index("ols"), 3],
        "layer_ratio": p[:, 4] / p[arms.index("ols"), 4],
        "nll": p[:, 5],
    }


def matched(t, arms, rng, draws=DRAWS):
    """t has shape (fixed models, paired images, arms, six measurements)."""
    m, n, _, _ = t.shape
    ix = arms.index("white_bound")
    tests = [(a, b, metric, sign) for a, b, metric, sign in PRIMARY]
    tests.extend(
        [
            ("white_bound", b, "top1", 1)
            for b in arms
            if b not in ("white_bound", "ols", "white_radial", "white_bound_mean")
        ]
    )
    q = t[:, :, :, 0].mean(axis=0)
    ratios = t[:, :, :, 3]
    left = ratios[:, :, ix]
    right = ratios[:, :, arms.index("plain_bound")]
    ref = ratios[:, :, arms.index("ols")]
    stacked = np.column_stack([100 * q, *[a.T for a in (left, right, ref)]])
    avg = [stacked.mean(0, keepdims=True)]
    for start in range(0, draws, 128):
        w = rng.multinomial(n, np.full(n, 1 / n), size=min(draws - start, 128))
        avg.append(w @ stacked / n)
    all_scores = np.vstack(avg)
    lhs, rhs, den = np.split(all_scores[:, -3 * m :], 3, axis=1)
    if den.min() <= 0:
        raise ValueError("No relevant error for normalization")
    res = []
    for a, b, metric, sign in tests:
        if metric == "top1":
            d = all_scores[:, arms.index(a)] - all_scores[:, arms.index(b)]
        else:
            d = np.mean((lhs - rhs) / den, axis=1)
        z = sign * d
        l, u = np.quantile(z[1:], [0.025, 0.975])
        c = np.quantile(z[1:], 0.05 / len(PRIMARY))
        res.append(
            {
                "first": a,
                "second": b,
                "metric": metric,
                "sign": sign,
                "advantage": float(z[0]),
                "ci95": [float(l), float(u)],
                "lower4": float(c),
                "primary": len(res) < len(PRIMARY),
                "passes": bool(c > 0) if len(res) < len(PRIMARY) else None,
            }
        )
    return res


def rows(m, arms):
    return {
        a: {metric: float(row[i]) for metric, row in m.items()}
        for i, a in enumerate(arms)
    }


def main():
    launch.validate()
    meta = None
    repeats = None
    scores = []
    per = {}
    for k in launch.NETS:
        file = launch.WORK / (k + ".npz")
        record = read(launch.REPORT / (k + ".json"))
        if digest(file) != record["input"] or digest(launch.LOCK) != record["lock"]:
            raise ValueError("Study changed")
        fields = record["metadata"]
        if meta is not None and fields != meta:
            raise ValueError("Different data or worker metadata")
        meta = fields
        arms = meta["arms"]
        with np.load(file, allow_pickle=False) as q:
            a = q["scores"].astype("d")
            if scores and not np.array_equal(repeats, q["repeat"]):
                raise ValueError("Changed sample mask")
            repeats = q["repeat"]
        scores.append(a)
        m = rows(values(a, arms), arms)
        for arm, v in m.items():
            p = record["fit"]["physical"][arm]
            v["mac"] = p["mac"]
            v["parameters"] = p["parameters"]
            v["replay_error"] = p["error"]
            v["step"] = record["fit"]["fit"]["fits"].get(arm, {}).get("step")
        per[k] = m
    a = np.stack(scores)

    def summarize(raw):
        groups = [values(v, arms) for v in raw]
        return rows(
            {n: np.mean([g[n] for g in groups], axis=0) for n in groups[0]}, arms
        )

    global_scores = summarize(a)
    exclusions = summarize(a[:, ~repeats])
    diffs = matched(a, arms, np.random.default_rng(read(launch.LOCK)["plan"]["seed"]))
    for d in diffs:
        x = (
            global_scores[d["first"]][d["metric"]]
            - global_scores[d["second"]][d["metric"]]
        )
        np.testing.assert_allclose(x * d["sign"], d["advantage"], atol=1.0e-9)
    f = launch.REPORT / "accuracy.csv"
    with f.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "method", *list(per[launch.NETS[0]]["original"])])
        for k, t in per.items():
            for name, r in t.items():
                writer.writerow([k, name, *r.values()])
    output = {
        "lock": digest(launch.LOCK),
        "images": len(repeats),
        "duplicated": int(repeats.sum()),
        "csv": digest(f),
        "networks": per,
        "macro": global_scores,
        "without_duplicates": exclusions,
        "contrasts": diffs,
        "draws": DRAWS,
        "scope": "Four fixed networks, one fixed block each. Paired image uncertainty on this 1000-class benchmark. Teacher means the unpruned model. All ratios to unregularized reconstruction, per network then equal weight.",
    }
    save(launch.REPORT / "result.json", output, once=True)
    print("macro", global_scores["white_bound"], flush=True)
    print("passes", [v["passes"] for v in diffs[:4]], flush=True)


if __name__ == "__main__":
    main()
