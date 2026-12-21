"""Reweight existing pairwise outcomes, never refit or replace the previous experiments."""

import json
import sys

import numpy as np

from .. import bias, build, decision, score
from ..common import HERE, OUT, ROOT, digest, save
from ..reserve import panels, run
from ..reserve import statistics as st
from ..transport import verify

CONFIG = HERE / "uncapped/amendment.json"
REPORT = OUT / "uncapped"


def groups():
    plan = json.loads(CONFIG.read_text())
    old = build.verify()
    if (
        digest(decision.LOCK) != plan["prior_main"]
        or digest(panels.GATE) != plan["prior_reserve"]
    ):
        raise ValueError("Original lock changed")
    models = old["models"]
    allkeys = sorted(set(models) - {"y5p"})
    names = {k: m["family"] for k, m in models.items()}
    high = [k for k in allkeys if k not in old["eligible"]]
    if (
        len(allkeys) != 26
        or len({names[k] for k in allkeys}) != 9
        or len(high) != 8
        or set(high)
        != {k for k in allkeys if models[k]["before"]["total_mac"] > 24_000_000_000}
    ):
        raise ValueError("Model inventory drift")
    return {
        "all": allkeys,
        "high": high,
        "low": old["eligible"],
        "new5": old["new_models"],
    }, names


def inventory():
    parts, names = groups()
    state = json.loads(verify.LOCK.read_text())
    out = {
        "amendment": digest(CONFIG),
        "transport": digest(verify.LOCK),
        "families": names,
        "groups": parts,
    }
    profile = {}
    for g, keys in parts.items():
        costs = [state["models"][k]["before"]["total_mac"] for k in keys]
        profile[g] = {
            "files": len(keys),
            "families": sorted({names[k] for k in keys}),
            "min_mac": min(costs),
            "max_mac": max(costs),
            "updated": {
                a: sum(not state["models"][k][a]["abstain"] for k in keys)
                for a in st.METHODS
            },
        }
    out["summary"] = profile
    print(profile["all"])
    save(REPORT / "inventory.json", out)


def results(which):
    src = OUT / "main.json" if which == "main" else run.REPORT / "evaluation.json"
    parts, names = groups()
    names["yv2"] = "YOLO-FaceV2"
    study = json.loads(src.read_text())
    if study["lock"] != digest(decision.LOCK if which == "main" else panels.GATE):
        raise ValueError("Mismatched evaluation")
    methods = decision.METHODS if which == "main" else st.METHODS
    out = {}
    for s in st.SPLITS:
        q = study["panels"][s]
        items = q["models"]
        samples = {}
        for k in sorted(items):
            f = (
                ROOT / "metrics" if which == "main" else run.WORK / "metric"
            ) / f"{k}_{s}.npz"
            if which != "main" and not run.complete(f, digest(run.file(k, s))):
                raise FileNotFoundError(f)
            with np.load(f, allow_pickle=False) as rows:
                if which == "main" and str(rows["source"]) != digest(
                    decision.LOCK
                ) + digest(score.capture.dest(k, s)):
                    raise ValueError("Unbound primary samples")
                if items[k] != json.loads(
                    str(rows["result" if which == "main" else "tab"])
                ):
                    raise ValueError("Observed metrics changed")
                samples[k] = {
                    a: rows[a]
                    for a in rows.files
                    if a not in {"result", "source", "tab"}
                }
        normalized = st.summary(items, samples, parts["all"], names, methods)
        # Verify paired aggregation against both frozen populations, retaining
        # the old 18 and the originally descriptive all-originals row.
        for key, prev in [("all", "all_originals"), ("low", "primary")]:
            for a in ["base", *methods]:
                v = st.balanced(
                    {k: items[k][a]["delta_pp"] for k in items}, parts[key], names
                )
                np.testing.assert_allclose(v, q[prev][a]["delta_pp"], rtol=0, atol=1e-9)
        view = {
            a: normalized[a]
            for a in ("primary", "eligible_families", "new5", "prior20")
        }
        view["high"] = st.summary(items, samples, parts["high"], names, methods)[
            "primary"
        ]
        view["low"] = q["primary"]
        if which == "main":
            checks = score.summary(items, samples, parts["all"])
            for a in methods:
                for metric in ("ap50", "ap75", "delta_pp", "delta75_pp", "updated"):
                    np.testing.assert_allclose(
                        view["primary"][a][metric],
                        checks["primary"][a][metric],
                        atol=1e-9,
                        rtol=0,
                    )
                view["primary"][a].update(
                    {z: checks["primary"][a][z] for z in ("by_scene", "vs_raw")}
                )
        out[s] = view
    decision_table = st.decision(out, parts["all"], methods)
    save(
        REPORT / (which + ".json"),
        {
            "amendment": digest(CONFIG),
            "original": digest(src),
            "groups": parts,
            "panels": out,
            "decision": decision_table,
        },
    )
    print(which, {k: v["pass"] for k, v in decision_table.items()})


def forecast():
    parts, _ = groups()
    data = json.loads((OUT / "bias.json").read_text())
    result = {}
    for name, keys in parts.items():
        result[name] = {}
        for s, q in data["panels"].items():
            cells = [c for c in q["cells"] if c["key"] in keys and c["reliable_count"]]
            v = {a: bias.summary(cells, a) for a in bias.ARMS}
            if name == "low":
                for a, y in v.items():
                    for m, f in y.items():
                        old = q["eligible"][a][m]
                        if f is None and old is None:
                            continue
                        np.testing.assert_allclose(old, f, atol=1.0e-11)
            result[name][s] = v
    save(
        REPORT / "forecast.json",
        {
            "amendment": digest(CONFIG),
            "prior": digest(OUT / "bias.json"),
            "panels": result,
        },
    )


if __name__ == "__main__":
    for a in sys.argv[1:]:
        if a == "inventory":
            inventory()
        elif a == "forecast":
            forecast()
        elif a in ("main", "reserve"):
            results(a)
        else:
            raise ValueError(a)
