"""Compare detector updates under one shared evaluation convention, public development only."""

import json

import numpy as np

from experiments.frontier.wider_ap import annotations

from ..common import OUT, ROOT, digest, save
from ..public.pg_metrics import bins
from . import compare
from . import evaluate as study
from . import policy_sensitivity as sim


def ranges(a, b):
    if len(a) != len(b) or not len(a):
        raise ValueError("Same nonempty policy list required")
    d = np.asarray(b) - np.asarray(a)
    return {
        "paired_pp": [float(d.min()), float(d.max())],
        "independent_extrema_pp": [float(min(b) - max(a)), float(max(b) - min(a))],
        "positive": int((d > 0).sum()),
        "negative": int((d < 0).sum()),
    }


def main():
    gt = annotations()
    names = sorted({k.split("/")[0] for k in gt})
    events = {k: names.index(k.split("/")[0]) for k in gt}
    m = np.zeros(len(names))
    for k, (_, mask) in gt.items():
        m[events[k]] += mask[:, 2].sum()
    assert len(names) == 61 and m.sum() == 31958
    w = np.vstack(
        [
            np.ones(61),
            np.random.default_rng(sim.SEED).multinomial(
                61, np.full(61, 1 / 61), sim.DRAWS
            ),
        ]
    )
    path = [
        ROOT / "explore/warm_quartet_dynamic.npz",
        ROOT / "consensus/quartet_consensus_v2.npz",
    ]
    expected = json.loads((OUT / "consensus/verification.json").read_text())["sets"][
        "all"
    ]["metrics"]
    preds = [compare.read(f) for f in path]
    indexes = []
    for z in preds:
        if set(z) != set(gt) or any(np.any(np.diff(p[:, 4]) > 0) for p in z.values()):
            raise ValueError("Mismatched prediction set")
        idx = bins(np.concatenate([z[k][:, 4] for k in gt]))
        indexes.append(
            dict(
                zip(
                    gt,
                    np.split(idx, np.cumsum([len(z[k]) for k in gt])[:-1]),
                    strict=True,
                )
            )
        )
    report = {}
    differences = []
    for name, *geom in sim.POLICIES:
        a, b = [
            sim.boot(sim.hard_histograms(p, gt, ix, events, geom), m, w)
            for p, ix in zip(preds, indexes, strict=True)
        ]
        if name == "original":
            np.testing.assert_allclose(
                [a[0], b[0]],
                [expected["dynamic"][-1], expected["v2"][-1]],
                rtol=0,
                atol=1.0e-8,
            )
        d = b - a
        differences.append(d)
        report[name] = {
            "first_pct": a[0],
            "second_pct": b[0],
            "delta_pp": d[0],
            "ci95_pp": np.quantile(d[1:], [0.025, 0.975]).tolist(),
        }
        print(name, round(d[0], 4), flush=True)
    mat = np.array(differences)
    c = np.quantile(np.max(abs(mat[:, 1:] - mat[:, 0:1]), axis=0), 0.95)
    for t in report.values():
        t["simultaneous_band_pp"] = [t["delta_pp"] - c, t["delta_pp"] + c]
    path1 = study.REPORT / "policy_sensitivity.json"
    single = json.loads(path1.read_text())["conditions"]
    assert list(single) == list(report)
    save(
        study.REPORT / "paired_decision.json",
        {
            "scope": "Exploratory WIDER Hard AP75, artificial box-definition sensitivity, not independent evidence. Same labels including ignore flags for both competitors, separate precomputed predictions and score bins per model. 4000 paired event resamples. Centered maximum-deviation bands within each method comparison only.",
            "code": digest(__file__),
            "scoring": digest(sim.__file__),
            "input_sha256": [digest(f) for f in [*path, path1]],
            "single": ranges(
                [x["global_pct"] for x in single.values()],
                [x["learned_pct"] for x in single.values()],
            ),
            "fusion": ranges(
                [x["first_pct"] for x in report.values()],
                [x["second_pct"] for x in report.values()],
            ),
            "fusion_conditions": report,
        },
    )


if __name__ == "__main__":
    main()
