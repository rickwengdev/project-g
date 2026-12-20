"""Blind AP, independent AP50 recheck, paired family macro estimates and attribution."""

import json
import sys
from itertools import permutations
from time import sleep

import numpy as np

from experiments.direction.verify_results import direct
from experiments.l4.common import finish, save
from experiments.l4.evaluate import measure
from experiments.l4.registry import family
from experiments.robust.data import digest

from .build import verify
from .capture import dest, load
from .core import DIRECT, FAMILIES, FILES, LOCK, ORIGINAL, OUT, PLAN, ROOT, replay
from .panels import SPLITS, ground_truth

PAIRED = (
    "base",
    "equal",
    "shuffle",
    "fixed_shift",
    "no_guard",
    "legacy_projection",
    *DIRECT,
)
LEVELS = ("ap50", "ap75")
FACTORS = [
    "base",
    "center",
    "scale",
    "center_scale",
    "rank",
    "center_rank",
    "scale_rank",
    "adapt",
]


def weights(n):
    return np.vstack(
        (
            np.ones(n),
            np.random.default_rng(PLAN["seed"]).multinomial(n, np.ones(n) / n, 4000),
        )
    )


def stats(v):
    return {
        "pp": float(v[0]),
        "ci95_pp": np.quantile(v[1:], [0.025, 0.975]).tolist(),
        "lower8_pp": float(np.quantile(v[1:], 0.05 / 8)),
    }


def score(k, s, gt, record):
    raw, real, count = load(k, s)
    report = {}
    samples = {}
    w = weights(len(gt))
    for arm in PLAN["controls"]:
        t = np.asarray(record["parameters"][arm])
        p = {name: replay(k, x, t, arm) for name, x in raw.items()}
        n = sum(map(len, p.values()))
        pred = {name: finish(x)[:, :5] for name, x in p.items()}
        row = {}
        if arm in DIRECT:
            row["replay_ap50"] = direct(pred, gt)["ap50"]
            row["max_count_error"] = max(
                abs(len(pred[name]) - len(real[arm][name])) for name in pred
            )
            pred = real[arm]
            n = count[arm]
        row.update(direct(pred, gt))
        row.update(kept=sum(map(len, pred.values())), proposals=n)
        first = measure(pred, gt, w if arm in PAIRED else None)
        strict = measure(pred, gt, w if arm in ("base", *DIRECT) else None, cut=0.75)
        np.testing.assert_allclose(first[0], row["ap50"], atol=1.0e-9, rtol=0)
        row["ap75"] = float(strict[0])
        if arm in PAIRED:
            samples[arm] = first
            row["vs_base"] = stats((first - samples["base"]) * 100)
        if arm in ("base", *DIRECT):
            samples[arm + "_75"] = strict
        if arm in DIRECT:
            row["replay_gap_pp"] = 100 * (first[0] - row["replay_ap50"])
        report[arm] = row
    print(
        k,
        s,
        "AP50",
        *[round(report[a]["ap50"] * 100, 4) for a in ["base", "pure", "adapt"]],
        flush=True,
    )
    return report, samples


def average(values, keys=ORIGINAL):
    families = sorted({family(k) for k in keys})
    return np.mean(
        [
            np.mean([values[k] for k in keys if family(k) == g], axis=0)
            for g in families
        ],
        axis=0,
    )


def components(values):
    v = [values[a] for a in FACTORS]
    result = np.zeros(3)
    for sequence in permutations(range(3)):
        ix = 0
        for x in sequence:
            j = ix | (1 << x)
            result[x] += (v[j] - v[ix]) / 6
            ix = j
    np.testing.assert_allclose(result.sum(), v[7] - v[0], atol=1.0e-10, rtol=0)
    return dict(zip(["center", "scale", "rank"], result.tolist(), strict=True))


def summarize(values, draws, small):
    def sizes(keys):
        def avg(a):
            return average({k: draws[k][a] for k in keys}, keys)

        estimates = {}
        for a in PLAN["controls"]:
            v = [
                float(average({k: values[k][a][m] for k in keys}, keys)) for m in LEVELS
            ]
            entry = {"ap50": v[0], "ap75": v[1]}
            if a in PAIRED:
                entry["vs_base"] = stats((avg(a) - avg("base")) * 100)
            if a in DIRECT:
                entry["strict_vs_base"] = stats((avg(a + "_75") - avg("base_75")) * 100)
                for control in [
                    "equal",
                    "shuffle",
                    "fixed_shift",
                    "legacy_projection",
                    "no_guard",
                    "pure",
                ]:
                    entry["vs_" + control] = stats((avg(a) - avg(control)) * 100)
            estimates[a] = entry
        for obj in estimates.values():
            for m in LEVELS:
                obj[m + "_pp"] = (obj[m] - estimates["base"][m]) * 100
        return estimates

    overall = sizes(ORIGINAL)
    families = {g: sizes([k for k in ORIGINAL if family(k) == g]) for g in FAMILIES}
    return {
        "models": values,
        "macro": overall,
        "under24": sizes(small),
        "family": families,
        "positive_families": {
            a: [g for g in families if families[g][a]["ap50_pp"] > 0] for a in DIRECT
        },
        "components": {
            m: components({k: r[m] * 100 for k, r in overall.items()}) for m in LEVELS
        },
    }


def decision(panels):
    decision = {}
    for arm in DIRECT:
        gates = {}
        for s, p in panels.items():
            a = p["macro"][arm]
            gates[s] = {
                "simultaneous_gain": a["vs_base"]["lower8_pp"] > 0,
                "majority": len(p["positive_families"][arm]) > 4,
                "ap75_protected": a["ap75_pp"] >= -1,
            }
        decision[arm] = {
            "gates": gates,
            "passes": all(all(t.values()) for t in gates.values()),
        }
    attribution = all(
        p["macro"]["adapt"]["vs_" + c]["lower8_pp"] > 0
        for p in panels.values()
        for c in ["equal", "shuffle"]
    )
    decision["weight_specific"] = attribution
    return decision


def run(wait):
    lock = verify()
    gt = {s: ground_truth(s) for s in SPLITS}
    data = {s: {} for s in SPLITS}
    paired = {s: {} for s in SPLITS}
    pending = {(k, s) for k in FILES for s in SPLITS}
    while pending:
        ready = [
            (k, s) for k, s in sorted(pending) if dest(k, s).with_suffix(".ok").exists()
        ]
        if not ready:
            if not wait:
                raise FileNotFoundError(pending)
            sleep(4)
            continue
        for k, s in ready:
            p = ROOT / "scores" / f"{k}_{s}.npz"
            p.parent.mkdir(exist_ok=True)
            source = digest(LOCK) + digest(dest(k, s))
            if not p.exists():
                model, samples = score(k, s, gt[s], lock["models"][k])
                with p.with_suffix(".tmp").open("wb") as f:
                    np.savez(
                        f,
                        source=source,
                        report=json.dumps(model, allow_nan=False),
                        **samples,
                    )
                p.with_suffix(".tmp").replace(p)
            with np.load(p) as f:
                if str(f["source"]) != source:
                    raise ValueError("Score drift")
                data[s][k] = json.loads(str(f["report"]))
                paired[s][k] = {
                    a: f[a] for a in f.files if a not in ("report", "source")
                }
            pending.remove((k, s))
    small = [
        k for k in ORIGINAL if lock["models"][k]["before"]["conv_mac"] <= 24_000_000_000
    ]
    panels = {s: summarize(data[s], paired[s], small) for s in SPLITS}
    save(
        OUT / "blind.json",
        {
            "panels": panels,
            "eligible": ORIGINAL,
            "under24": small,
            "decision": decision(panels),
            "freeze": digest(LOCK),
        },
    )
    print(decision(panels))


if __name__ == "__main__":
    run("--wait" in sys.argv)
