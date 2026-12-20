"""Declared, paired and family-balanced estimates. Every abstention counts."""

import json
import sys
from time import sleep

import numpy as np

from experiments.direction.verify_results import direct
from experiments.l4.common import finish
from experiments.l4.evaluate import measure

from . import capture
from .build import verify
from .cohorts import panels
from .common import OUT, ROOT, digest, save
from .decision import LOCK, METHODS, PLAN
from .models import EXTERNAL, FILES, ORIGINAL, family, replay

CONTROL = {"cert": "raw_cert", "field": "field_raw", "real": "real_raw"}
N = 4000
LEVEL = 0.05 / (len(METHODS) * len(panels.SPLITS))


def weights(n):
    return np.vstack(
        [
            np.ones(n),
            np.random.default_rng(PLAN["seed"]).multinomial(n, np.full(n, 1 / n), N),
        ]
    )


def interval(v):
    if len(v) != N + 1 or not np.isfinite(v).all():
        raise ValueError("Bad draws")
    return {
        "pp": float(v[0]),
        "ci95": np.quantile(v[1:], [0.025, 0.975]).tolist(),
        "lower15": float(np.quantile(v[1:], LEVEL)),
    }


def balanced(values, keys):
    groups = sorted({family(k) for k in keys})
    return np.mean(
        [np.mean([values[k] for k in keys if family(k) == g], axis=0) for g in groups],
        axis=0,
    )


def distribution(p, gt, w=None, threshold=0.5):
    if all(not len(x) for x in p.values()):
        return np.zeros(len(w) if w is not None else 1)
    return measure(p, gt, w, threshold)


def pair(k, s, gt, e, matrix, scene):
    raw, outputs, counts = capture.read(k, s)
    samples = {}
    table = {}
    repeated = {}
    for a, t in e["theta"].items():
        theta = np.array(t, "d")
        if a in outputs:
            pred = outputs[a]
            npre = counts[a]
        else:
            if theta.tobytes() in repeated:
                other = repeated[theta.tobytes()]
                if other not in METHODS and a not in CONTROL.values():
                    table[a] = dict(table[other])
                    continue
            pre = {i: replay(k, x, theta) for i, x in raw.items()}
            pred = {i: finish(x)[:, :5] for i, x in pre.items()}
            npre = sum(map(len, pre.values()))
        record = direct(pred, gt)
        paired = a in ("base", *METHODS, *CONTROL.values())
        curve = distribution(pred, gt, matrix if paired else None)
        np.testing.assert_allclose(curve[0], record["ap50"], atol=1.0e-9, rtol=0)
        record.update(proposed=npre, kept=sum(map(len, pred.values())))
        if paired:
            samples[a] = curve
            record["delta"] = interval(100 * (curve - samples["base"]))
        record["delta_pp"] = float(
            100 * (record["ap50"] - table.get("base", record)["ap50"])
        )
        strict = distribution(
            pred, gt, matrix if a in ("base", *METHODS) else None, 0.75
        )
        record["ap75"] = float(strict[0])
        record["delta75_pp"] = float(
            100 * (record["ap75"] - table.get("base", record)["ap75"])
        )
        if a in ("base", *METHODS):
            samples[a + "_75"] = strict
            samples[a + "_cluster"] = distribution(pred, gt, scene)
        if a in METHODS:
            test = {i: finish(replay(k, x, theta))[:, :5] for i, x in raw.items()}
            record["replay_gap_pp"] = float(100 * (direct(test, gt)["ap50"] - curve[0]))
            record["refused"] = e[a]["abstain"]
            if e[a]["abstain"] and (
                record["delta_pp"] != 0
                or record["delta75_pp"] != 0
                or npre != counts["base"]
            ):
                raise ValueError("Bad rejection")
        table[a] = record
        repeated[theta.tobytes()] = a
    print("score", k, s, [round(table[a]["delta_pp"], 4) for a in METHODS], flush=True)
    return table, samples


def summary(items, samples, main):
    def one(keys):
        v = {}

        def avg(arm):
            return balanced({k: samples[k][arm] for k in keys}, keys)

        for a in PLAN["arms"]:
            usable = [k for k in keys if a in items[k]]
            if not usable:
                continue
            v[a] = {
                m: float(balanced({k: items[k][a][m] for k in usable}, usable))
                for m in ("ap50", "ap75", "delta_pp", "delta75_pp")
            }
            v[a]["weights"] = len(usable)
            if a in METHODS:
                for suffix, name in [
                    ("", "gain"),
                    ("_75", "strict"),
                    ("_cluster", "by_scene"),
                ]:
                    v[a][name] = interval(
                        100 * (avg(a + suffix) - avg("base" + suffix))
                    )
                v[a]["vs_raw"] = interval(100 * (avg(a) - avg(CONTROL[a])))
                v[a]["updated"] = sum(not items[k][a]["refused"] for k in keys)
                v[a]["weight_wins"] = sum(items[k][a]["delta_pp"] > 0 for k in keys)
        return v

    families = sorted({family(k) for k in main})
    by_family = {g: one([k for k in main if family(k) == g]) for g in families}
    return {
        "primary": one(main),
        "all_originals": one([k for k in FILES if k != "y5p"]),
        "prior20": one(ORIGINAL),
        "supplementary": one(EXTERNAL),
        "eligible_families": by_family,
        "models": items,
    }


def decision(data, main):
    out = {}
    for a in METHODS:
        gates = {}
        for s, r in data.items():
            v = r["primary"][a]
            fam = r["eligible_families"]
            positive = sum(q[a]["delta_pp"] > 0 for q in fam.values())
            gates[s] = {
                "gain": v["gain"]["lower15"] > 0,
                "majority": positive > len(fam) / 2,
                "ap75": v["delta75_pp"] >= -1,
                "coverage": v["updated"] > len(main) / 2,
            }
        out[a] = {"gates": gates, "pass": all(all(g.values()) for g in gates.values())}
    return out


def run(wait):
    state = verify()
    gt = {s: panels.ground_truth(s) for s in panels.SPLITS}
    clusters = json.loads((OUT / "cohorts/scene_sensitivity.json").read_text())[
        "by_domain"
    ]
    scene = {}
    for s, g in clusters.items():
        assert g["n_images"] == len(gt[s])
        scene[s] = weights(g["n_blocks"])[:, g["block_ids_in_sorted_key_order"]]
    matrix = {s: weights(len(v)) for s, v in gt.items()}
    todo = {(k, s) for k in FILES for s in gt}
    tables = {s: {} for s in gt}
    samples = {s: {} for s in gt}
    while todo:
        ready = [
            (k, s)
            for k, s in sorted(todo)
            if capture.dest(k, s).with_suffix(".ok").exists()
        ]
        if not ready:
            if not wait:
                raise FileNotFoundError(todo)
            sleep(6)
            continue
        for k, s in ready:
            f = ROOT / "metrics" / f"{k}_{s}.npz"
            f.parent.mkdir(exist_ok=True)
            token = digest(LOCK) + digest(capture.dest(k, s))
            if not f.exists():
                tab, rows = pair(k, s, gt[s], state["models"][k], matrix[s], scene[s])
                with f.with_suffix(".tmp").open("wb") as temp:
                    np.savez(
                        temp,
                        **rows,
                        source=token,
                        result=json.dumps(tab, allow_nan=False),
                    )
                f.with_suffix(".tmp").replace(f)
            with np.load(f, allow_pickle=False) as z:
                if str(z["source"]) != token:
                    raise ValueError("Stale metrics")
                tables[s][k] = json.loads(str(z["result"]))
                samples[s][k] = {
                    a: z[a] for a in z.files if a not in ("source", "result")
                }
            todo.remove((k, s))
    data = {s: summary(tables[s], samples[s], state["eligible"]) for s in panels.SPLITS}
    result = decision(data, state["eligible"])
    save(
        OUT / "main.json",
        {
            "lock": digest(LOCK),
            "eligible": state["eligible"],
            "panels": data,
            "decision": result,
        },
    )
    print("passed", {a: v["pass"] for a, v in result.items()})


if __name__ == "__main__":
    run("--wait" in sys.argv)
