"""Confirm-only evaluation. Leave the original primary and confirmation tables intact."""

from __future__ import annotations

import sys

import numpy as np

from ..common import digest, read, save
from . import calibrate as cal
from . import external as ext
from . import fewshot, policy, score

METHODS = ("base", "peers_after64", "direct64", *policy.ARMS)


def sealed():
    state = read(policy.RULES)
    if state["stamp"] != policy.pins() or list(policy.ARMS) != state["arms"]:
        raise ValueError("Policy changed")
    return state


def measure(reader, params, s, k, e, gt, w):
    p = ext.load(reader, k, s)
    source = {
        i: cal.apply(e, "worst4", q, reader.table(s)[i]["wh"]) for i, q in p.items()
    }
    old = fewshot.sealed()[s]["models"][k]
    out = {}
    for a in METHODS:
        data = p if a in ("direct64", "direct_refit64", "base") else source
        if a == "base":
            t = p
        elif a in old:
            t = {i: fewshot.apply(q, old[a]) for i, q in data.items()}
        else:
            t = {i: policy.move(q, params[a]) for i, q in data.items()}
        score.validate_predictions(t, gt)
        if any(not np.array_equal(q[:, 4], p[i][:, 4]) for i, q in t.items()):
            raise ArithmeticError("Scores changed")
        out[a] = score.distributions(t, gt, w)
    return out


def interval(d):
    return {
        "pp": float(d[0]),
        "ci95": np.quantile(d[1:], [0.025, 0.975]).tolist(),
        "lower4": float(np.quantile(d[1:], 0.05 / 4)),
    }


def comparisons(values):
    tables = {}
    for a in METHODS:
        if a == "joint64":
            continue
        point = values["joint64"] - values[a]
        tables["joint64-" + a] = {
            "ap50": interval(point[0]),
            "ap75": interval(point[1]),
        }
    for a in (
        "base",
        "median1",
        "median4",
        "median16",
        "joint16",
        "median64",
        "mean64",
        "joint64",
        "robust64",
        "direct_refit64",
    ):
        tables[a + "-base"] = {
            "ap50": interval(values[a][0] - values["base"][0]),
            "ap75": interval(values[a][1] - values["base"][1]),
        }
    return tables


def panel(s, index, state, original, reader, entries):
    gt = reader.ground_truth(s)
    seeds = read(policy.PLAN)["seed"]
    w = score.st.grouped_weights(reader.scene_ids(s), seeds + 10 + index)
    w.flags.writeable = False
    data = {}
    rows = {}
    target = ext.WORK / "policy"
    target.mkdir(exist_ok=True, parents=True)
    for k, e in entries.items():
        out = target / (s + "_" + k + ".npz")
        mark = out.with_suffix(".ok")
        code = digest(policy.RULES) + digest(ext.archive(reader, k, s, "base"))
        if mark.exists():
            if mark.read_text() != code + digest(out):
                raise ValueError("Invalid cache")
            with np.load(out, allow_pickle=False) as z:
                record = {a: z[a] for a in METHODS}
        else:
            record = measure(reader, state["models"][s][k]["actions"], s, k, e, gt, w)
            np.savez_compressed(out, **record)
            mark.write_text(code + digest(out))
        data[k] = record
        rows[k] = {a: z[:, 0].tolist() for a, z in record.items()}
        prior = original["panels"][s]["models"][k]
        for a in ("base", "peers_after64", "direct64"):
            np.testing.assert_allclose(rows[k][a], prior[a]["ap"], rtol=0, atol=1.0e-8)
        print("confirm supplement", s, k, flush=True)
    families = {k: r["family"] for k, r in entries.items()}
    keys = sorted(families)
    agg = {
        a: score.st.balanced({k: t[a] for k, t in data.items()}, keys, families)
        for a in METHODS
    }
    return {
        "scores": {a: v[:, 0].tolist() for a, v in agg.items()},
        "checks": comparisons(agg),
        "models": rows,
    }, agg


def main():
    config = sealed()
    original = read(ext.REPORT / "confirm.json")
    reader, entries = ext.state("confirm")
    if original["gate"] != digest(reader.GATE):
        raise ValueError("Wrong original confirmation")
    panels = {}
    curves = []
    for i, s in enumerate(ext.SPLITS):
        panels[s], vectors = panel(s, i, config, original, reader, entries)
        curves.append(vectors)
    overall = score.cross(curves)
    contrasts = comparisons(overall)
    decision = {}
    for a in policy.CONTRASTS:
        pair = "joint64-" + a
        main = contrasts[pair]
        decision[a] = bool(
            main["ap75"]["lower4"] > 0
            and main["ap50"]["pp"] >= -0.1
            and all(p["checks"][pair]["ap75"]["pp"] > 0 for p in panels.values())
        )
    out = {
        "lock": digest(policy.RULES),
        "confirm": digest(ext.REPORT / "confirm.json"),
        "panels": panels,
        "average": {a: v[:, 0].tolist() for a, v in overall.items()},
        "checks": contrasts,
        "decision": decision,
        "scope": "Separate supplementary evaluation on the fixed confirmation sample after inspecting primary results. AP50 and AP75 in percent, equal family and domain weight. Includes supervised calibration on primary images for all non-base arms.",
    }
    save(ext.REPORT / "policy_confirm.json", out, once=True)
    print(decision)


if __name__ == "__main__":
    if sys.argv[1] == "confirm":
        main()
    else:
        raise ValueError("Use confirm")
