"""Paired AP and explicit deployment decisions on the two frozen external panels."""

from __future__ import annotations

import json
import sys
from time import perf_counter, sleep

import numpy as np

from experiments.selective.reserve import statistics as st

from ..common import digest, save
from . import calibrate as cal
from . import external as ext
from . import fewshot

PAIRED = (
    "base",
    "corrected",
    "constant4",
    "affine4",
    "worst4",
    "worst_affine",
    "folded",
)
PRIMARY = (
    ("worst4", "base"),
    ("worst4", "constant4"),
    ("folded", "base"),
    ("worst_affine", "affine4"),
)
EXTRA = (("constant4", "base"), ("worst4", "corrected"), ("folded", "worst4"))
SEED = 9713492


def interval(values):
    if values.shape != (4001,) or not np.isfinite(values).all():
        raise ArithmeticError("Invalid distribution")
    return {
        "pp": float(values[0]),
        "ci95": np.quantile(values[1:], [0.025, 0.975]).tolist(),
        "lower8": float(np.quantile(values[1:], 0.05 / 8)),
    }


def stats(x, y):
    return {s: interval((x - y)[j]) for j, s in enumerate(("AP50", "AP75"))}


def summarize(curves, base_pairs):
    return {a + "-" + b: stats(curves[a], curves[b]) for a, b in base_pairs}


def distributions(pred, gt, w):
    return 100.0 * np.stack([st.measure(pred, gt, w, cut=t) for t in (0.50, 0.75)])


def validate_predictions(x, g):
    if set(x) != set(g):
        raise ValueError("Different population")
    for p in x.values():
        if not np.isfinite(p).all() or p.shape[1] != 5 or np.any(np.diff(p[:, 4]) > 0):
            raise ValueError("Invalid prediction order or coordinates")


def metric(r, s, k, e, gt, matrix, wh, strict, extra):
    out = ext.WORK / r.stage / "metrics" / f"{k}_{s}.npz"
    stamp = digest(r.GATE) + ext.archive(r, k, s, "base").with_suffix(".ok").read_text()
    if not e["refused"]:
        stamp += ext.archive(r, k, s, "folded").with_suffix(".ok").read_text()
    if extra is not None:
        stamp += digest(fewshot.PIN)
    if out.is_file():
        if out.with_suffix(".ok").read_text() != stamp + digest(out):
            raise ValueError("Changed metric cache")
        with np.load(out, allow_pickle=False) as z:
            return json.loads(str(z["points"])), {
                a: z[a] for a in z.files if a != "points"
            }
    original = ext.load(r, k, s)
    points = {}
    samples = {}
    methods = cal.ARMS + (fewshot.ARMS if extra is not None else ())
    for a in methods:
        if a == "folded":
            pred = original if e["refused"] else ext.load(r, k, s, a)
        elif a in fewshot.ARMS:
            apply_raw = a.startswith("direct") and not a.startswith("direct_after")
            pred = {
                i: fewshot.apply(
                    x if apply_raw else cal.apply(e, "worst4", x, wh[i]), extra[k][a]
                )
                for i, x in original.items()
            }
        else:
            pred = {i: cal.apply(e, a, x, wh[i]) for i, x in original.items()}
        validate_predictions(pred, gt)
        if a != "folded" and any(
            not np.array_equal(original[i][:, 4], p[:, 4]) for i, p in pred.items()
        ):
            raise ValueError("Post-NMS translation changed the candidates")
        paired = a in PAIRED or a in fewshot.ARMS
        values = distributions(pred, gt, matrix if paired else None)
        row = {
            "ap": values[:, 0].tolist(),
            "outputs": sum(len(y) for y in pred.values()),
        }
        if paired:
            samples[a] = values
        if s == "mmd":
            row["strict"] = distributions(
                {i: pred[i] for i in strict}, {i: gt[i] for i in strict}, None
            )[:, 0].tolist()
        points[a] = row
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.with_suffix(".tmp").open("wb") as file:
        np.savez_compressed(file, points=json.dumps(points, allow_nan=False), **samples)
    out.with_suffix(".tmp").replace(out)
    out.with_suffix(".ok").write_text(stamp + digest(out))
    return points, samples


def summary(items, curves, families, methods, pairs, s):
    keys = sorted(items)

    def avg(x, subset):
        return st.balanced(x, subset, families)

    def metrics(subset):
        points = {}
        for a in methods:
            row = {
                "ap": avg(
                    {k: np.array(items[k][a]["ap"]) for k in subset}, subset
                ).tolist()
            }
            if s == "mmd":
                row["strict"] = avg(
                    {k: np.array(items[k][a]["strict"]) for k in subset}, subset
                ).tolist()
            points[a] = row
        return points

    points = metrics(keys)
    by_group = {
        g: metrics([k for k in keys if families[k] == g])
        for g in sorted(set(families.values()))
    }
    draws = {a: avg({k: curves[k][a] for k in keys}, keys) for a in curves[keys[0]]}
    checks = summarize(draws, pairs)
    for a, b in pairs:
        for j, t in enumerate(("AP50", "AP75")):
            v = checks[a + "-" + b][t]
            loss = np.array([items[k][a]["ap"][j] - items[k][b]["ap"][j] for k in keys])
            group = np.array([y[a]["ap"][j] - y[b]["ap"][j] for y in by_group.values()])
            v.update(
                wins=int((loss > 0).sum()),
                losses=int((loss < 0).sum()),
                family_wins=int((group > 0).sum()),
                worst_file=keys[int(np.argmin(loss))],
                minimum=float(loss.min()),
            )
            if abs(v["pp"] - np.mean(group)) > 1.0e-9:
                raise ValueError("Wrong aggregation")
    return {
        "averages": points,
        "comparisons": checks,
        "families": by_group,
        "models": items,
    }, draws


def cross(panels):
    keys = panels[0].keys()
    return {k: np.mean([v[k] for v in panels], axis=0) for k in keys}


def run(stage, wait=False):
    r, entries = ext.state(stage)
    families = {k: e["family"] for k, e in entries.items()}
    few = fewshot.sealed() if stage == "confirm" else None
    methods = cal.ARMS + (fewshot.ARMS if few else ())
    pairs = PRIMARY + EXTRA
    if few:
        pairs += tuple((a, "worst4") for a in fewshot.ARMS)
        pairs += tuple((f"peers_after{n}", f"direct{n}") for n in fewshot.BUDGETS)
    key_order = sorted(entries, key=ext.ordered)
    tables = {s: {} for s in ext.SPLITS}
    curves = {s: {} for s in ext.SPLITS}
    extra_arms = {s: None if not few else few[s]["models"] for s in ext.SPLITS}
    config = {}
    for i, s in enumerate(ext.SPLITS):
        gt = r.ground_truth(s)
        group = r.scene_ids(s)
        w = st.grouped_weights(group, SEED + i + (10 if few else 0))
        w.flags.writeable = False
        config[s] = (
            gt,
            w,
            {k: v["wh"] for k, v in r.table(s).items()},
            r.sensitivity_ids(s),
        )
    pending = [(k, s) for k in key_order for s in ext.SPLITS]
    while pending:
        ready = [
            (k, s)
            for k, s in pending
            if ext.ready(r, k, s, "base")
            and (entries[k]["refused"] or ext.ready(r, k, s, "folded"))
        ]
        if not ready:
            if not wait or (ext.REPORT / (stage + "_inference.json")).exists():
                raise FileNotFoundError(pending[:3])
            sleep(12)
            continue
        for k, s in ready:
            start = perf_counter()
            t, d = metric(r, s, k, entries[k], *config[s], extra_arms[s])
            tables[s][k] = t
            curves[s][k] = d
            pending.remove((k, s))
            print(
                "evaluated",
                stage,
                k,
                s,
                round(perf_counter() - start, 2),
                len(pending),
                flush=True,
            )
    panels = {}
    overall = []
    fused = []
    fusion_pairs = (
        ("dynamic", "vote"),
        ("consensus", "dynamic"),
        ("dynamic_worst", "dynamic"),
    )
    for s in ext.SPLITS:
        p, draws = summary(tables[s], curves[s], families, methods, pairs, s)
        gt, w, _, _ = config[s]
        f = {}
        for a in ext.FUSION:
            pred = ext.load(r, "fusion", s, a)
            f[a] = distributions(pred, gt, w)
        p.update(
            fusion={name: z[:, 0].tolist() for name, z in f.items()},
            fusion_comparisons=summarize(f, fusion_pairs),
        )
        overall.append(draws)
        fused.append(f)
        panels[s] = p
    pooled = cross(overall)
    central = summarize(pooled, pairs)
    gates = {}
    for a, b in PRIMARY:
        label = a + "-" + b
        passed = {
            "all_domains": all(
                v["comparisons"][label]["AP75"]["pp"] > 0 for v in panels.values()
            ),
            "lower_above_zero": central[label]["AP75"]["lower8"] > 0,
            "ap50_guard": central[label]["AP50"]["pp"] >= -0.1,
        }
        gates[label] = {**passed, "pass": all(passed.values())}
    avg = {
        a: np.mean([p["averages"][a]["ap"] for p in panels.values()], axis=0).tolist()
        for a in methods
    }
    report = {
        "stage": stage,
        "gate": digest(r.GATE),
        "head_lock": digest(cal.LOCK),
        "draws": st.N,
        "columns": ["AP50_pct", "AP75_pct"],
        "averages": avg,
        "contrasts": central,
        "decision": gates,
        "fusion_comparisons": summarize(cross(fused), fusion_pairs),
        "panels": panels,
    }
    save(ext.REPORT / (stage + ".json"), report, once=True)
    print(stage, avg, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], "--wait" in sys.argv)
