"""Post-hoc controls on the same 512 development frames. No tuning on their labels."""

import json

import numpy as np

from ..common import digest, save
from ..explore import compare, replicate
from ..explore import transfer as prior
from ..reserve import statistics as st
from . import fit
from .eval import SEED


def run():
    results = fit.REPORT / "development.json"
    main = json.loads(results.read_text())
    if main["rules"] != digest(fit.RULES):
        raise ValueError("Stale evidence")
    records = json.loads(fit.RULES.read_text())["models"]
    keys = sorted(records)
    f = {k: records[k]["family"] for k in keys}
    source = prior.split_labels(0, prior.N)
    gt = {}
    all_gt = prior.labels()
    for i in replicate.frames():
        b = all_gt[i]
        b = b[(b[:, 2:4] > 0).all(1)]
        gt[i] = (b[:, :4], b[:, 4] == 0)
    group = np.unique([k.split("/", 1)[0] for k in sorted(gt)], return_inverse=True)[1]
    weights = st.weights(len(set(group)), SEED)[:, group]
    methods = (
        "zero",
        "translation",
        "size_only",
        "four",
        "target_four",
        "affine_plain",
        "affine_robust",
    )
    saved = {}
    ref = json.loads((prior.REPORT / "replication.json").read_text())["models"]
    for k in keys:
        coeff = records[k]["coeff"]
        pth = replicate.WORK / (k + ".npz")
        if digest(pth) != ref[k]["sha"]:
            raise ValueError("Input changed")
        forecasts = compare.read(pth)
        four = np.asarray(coeff["constant4_plain"])
        target = fit.teacher_bias(k, source)
        arms = (
            np.zeros_like(four),
            four * [1, 1, 0, 0],
            four * [0, 0, 1, 1],
            four,
            np.tile(target, (4, 1)),
            coeff["affine4_plain"],
            coeff["affine4"],
        )
        saved[k] = {}
        for method, a in zip(methods, arms, strict=True):
            pred = {i: fit.apply(p, a) for i, p in forecasts.items()}
            u = (
                np.array(
                    [
                        st.measure(pred, gt, weights, cut=threshold)
                        for threshold in (0.50, 0.75)
                    ]
                )
                * 100
            )
            saved[k][method] = u
        for method, control in (
            ("zero", "zero"),
            ("translation", "corrected"),
            ("four", "constant4_plain"),
            ("affine_plain", "affine4_plain"),
            ("affine_robust", "affine4"),
        ):
            np.testing.assert_allclose(
                saved[k][method][:, 0],
                main["per_model"][k][control],
                rtol=0,
                atol=1.0e-8,
            )
        print(k, flush=True)

    def summarize(members):
        curves = {
            a: st.balanced({k: saved[k][a] for k in members}, members, f)
            for a in methods
        }
        diffs = {}
        for a in methods:
            if a == "four":
                continue
            delta = curves["four"] - curves[a]
            diffs[a] = [
                {
                    "pp": y[0],
                    "ci95": np.quantile(y[1:], [0.025, 0.975]).tolist(),
                    "wins": sum(
                        int(saved[k]["four"][i, 0] > saved[k][a][i, 0]) for k in members
                    ),
                    "losses": sum(
                        int(saved[k]["four"][i, 0] < saved[k][a][i, 0]) for k in members
                    ),
                }
                for i, y in enumerate(delta)
            ]
        return {
            "models": len(members),
            "ap": {a: t[:, 0].tolist() for a, t in curves.items()},
            "four_minus": diffs,
        }

    all_stats = summarize(keys)
    without = {
        g: summarize([k for k in keys if f[k] != g]) for g in sorted(set(f.values()))
    }
    save(
        fit.REPORT / "diagnostics.json",
        {
            "scope": "Post-hoc dissection, equal family weight. Omitting a family changes evaluation aggregation only. No correction refit. Target-four uses the same 160 annotated calibration frames and the target detector. Paired CIs are pointwise, conditional on fixed parameters.",
            "baseline": digest(results),
            "code": digest(__file__),
            "columns": ["AP50_pct", "AP75_pct"],
            "all": all_stats,
            "omitted": without,
            "per_model": {
                k: {a: z[:, 0].tolist() for a, z in r.items()} for k, r in saved.items()
            },
        },
    )
    print(all_stats["ap"], flush=True)


if __name__ == "__main__":
    run()
