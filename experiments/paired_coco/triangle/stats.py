"""NumPy-only replay from grouped counts. Groups retain all three paired rotations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPORT = HERE.parents[2] / "reports/paired_coco/triangle"
SOURCES = ("coco", "sama", "rem")
THRESHOLDS = (0.50, 0.75, 0.90)
ARMS = ("first", "second", "midpoint", "geometric")
SPLITS = ("C", "D")


def read(p):
    return json.loads(Path(p).read_bytes())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def other(t):
    return [x for x in SOURCES if x != t]


def summarize(observation):
    n, p = observation["candidates"], observation["reference"]
    if n <= 0 or p <= 0:
        raise ValueError("Undefined scores")
    hits = np.array(observation["hits"])
    metric = 200 * hits / (n + p)
    cont = 100 * np.array(observation["iou_sum"]) / n
    return {
        "F1_" + str(round(100 * u)): metric[:, j].tolist()
        for j, u in enumerate(THRESHOLDS)
    } | {"matched_IoU_pct": cont.tolist()}


def draw(groups, panel, plan):
    data = np.asarray(groups, dtype=np.int64)
    unique, n = data[:, :-1], data[:, -1]
    if (
        unique.shape[1] != 9
        or n.min() <= 0
        or not np.array_equal(np.unique(unique, axis=0), unique)
    ):
        raise ValueError("Check group shape, counts and ordering")
    rng = np.random.default_rng(plan["seed"] + SPLITS.index(panel))
    values = np.empty((plan["draws"] + 1, 9), float)
    values[0] = n @ unique
    for i in range(1, len(values), 64):
        m = min(64, len(values) - i)
        values[i : i + m] = rng.gamma(n, size=(m, len(n))) @ unique
    tensor = values.reshape(len(values), 3, 3)
    if not (tensor[:, :, 0] > 0).all():
        raise ValueError("Undefined F1")
    return 200 * tensor[:, :, 1:] / tensor[:, :, :1]


def results(panel_data, plan):
    samples = []
    tables = {}
    for s in SPLITS:
        raw = panel_data[s]
        if sum(z[-1] for z in raw["groups"]) != raw["images"]:
            raise ValueError("Wrong image count")
        events = draw(raw["groups"], s, plan)
        summary = {}
        for i, t in enumerate(SOURCES):
            leaf = raw["totals"][t]
            summary[t] = summarize(leaf)
            f = np.array(summary[t]["F1_75"])
            np.testing.assert_allclose(f[2] - f[:2], events[0, i], rtol=0, atol=1e-9)
            if (
                sum(r[-1] * r[3 * i] for r in raw["groups"])
                != leaf["candidates"] + leaf["reference"]
            ):
                raise ValueError("Inconsistent denominator")
        samples.append(events)
        tables[s] = summary
    all_draws = np.stack(samples, axis=1)
    point = all_draws[0]
    uncertainty = np.std(all_draws[1:], axis=0, ddof=1)
    extreme = np.max(
        abs(all_draws[1:] - point) / np.maximum(uncertainty, 1e-8), axis=(1, 2, 3)
    )
    critical = float(np.quantile(extreme, 0.95))
    radius = critical * uncertainty
    lower, upper = point - radius, point + radius
    strong = bool(np.all(lower > plan["margin"]))
    counters = np.all(upper < -plan["margin"], axis=0)
    outcome = (
        "uniform_gain"
        if strong
        else "counterexample"
        if counters.any()
        else "not_established"
    )
    rows = {}
    pooled = {}
    counterexamples = []
    for i, t in enumerate(SOURCES):
        rows[t] = {}
        for j, method in enumerate(other(t)):
            rows[t][method] = {
                s: [float(x[h, i, j]) for x in (point, lower, upper)]
                for h, s in enumerate(SPLITS)
            }
            if counters[i, j]:
                counterexamples.append([t, method])
        sums = {
            key: np.sum(
                [panel_data[s]["totals"][t][key] for s in SPLITS], axis=0
            ).tolist()
            for key in ("candidates", "reference", "hits", "iou_sum")
        }
        pooled[t] = {
            "sources": other(t),
            "totals": sums,
            "descriptive": summarize(sums),
        }
    return {
        "decision": outcome,
        "counterexamples": counterexamples,
        "critical": critical,
        "orientation": "reference -> midpoint minus endpoint -> panel [point, lower, upper]",
        "contrasts": rows,
        "by_panel": tables,
        "pooled": pooled,
        "arms": list(ARMS),
        "thresholds": list(THRESHOLDS),
        "draws": plan["draws"],
    }


def equal(x, y):
    if isinstance(x, dict):
        assert x.keys() == y.keys()
        for key, value in x.items():
            equal(value, y[key])
    elif isinstance(x, list):
        for a, b in zip(x, y, strict=True):
            equal(a, b)
    elif isinstance(x, float):
        np.testing.assert_allclose(x, y, atol=1e-8, rtol=0, equal_nan=False)
    elif x != y:
        raise ValueError((x, y))


def verify():
    if not __debug__:
        raise RuntimeError("Assertions required")
    anchor = read(REPORT / "lock.json")
    for file, h in anchor["files"].items():
        assert sha(HERE / file) == h
    p = read(REPORT / "result.json")
    assert p["lock"] == sha(REPORT / "lock.json")
    assert p["inventory"] == sha(REPORT / "inventory.json")
    assert p["scoring"] == sha(REPORT / "scoring.json")
    for file, h in read(REPORT / "scoring.json")["code"].items():
        assert sha(HERE / file) == h
    data = {}
    for s in SPLITS:
        source = REPORT / (s + ".json")
        assert sha(source) == p["evidence"][s]
        data[s] = read(source)
        assert data[s]["checked"] >= 500 and data[s]["scoring"] == p["scoring"]
    equal(results(data, read(HERE / "plan.json")), p["summary"])
    print(
        "PASS",
        p["summary"]["decision"],
        sum(q["images"] for q in data.values()),
        "images",
    )


if __name__ == "__main__":
    verify()
