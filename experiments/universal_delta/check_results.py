"""Small, dataset-free cross-check of the numbers in the delivery artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import defaultdict
from zipfile import ZipFile

import numpy as np

from .common import BASE, OUT, digest, read, save


def values(name):
    return read(OUT / (name + ".json"))


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1.0e-8)


def pools(series, groups):
    first = defaultdict(list)
    for k, r in series.items():
        first[groups[k]].append(r)
    return np.mean([np.mean(v, axis=0) for v in first.values()], axis=0)


def numeric():
    for a in (
        "bench_ucr",
        "bench_other",
        "projection",
        "recovery",
        "subset",
        "frontier",
    ):
        q = values(a)
        if digest(OUT / (a + ".csv")) != q.get("csv", q.get("data")):
            raise ValueError("Changed data table " + a)
    z = values("subset")
    with (OUT / "subset.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 288 * 12 or len({v["dataset"] for v in rows}) != 24:
        raise ValueError("Different subsample")
    report = z["groups"]["all"]
    for a, v in report["arms"].items():
        arm = [x for x in rows if x["arm"] == a]
        assert len(arm) == 288
        for field in [
            "accuracy",
            "agreement",
            "logit",
            "worst_logit",
            "violation",
            "stress_violation",
        ]:
            close(v[field], sum(float(r[field]) for r in arm) / len(arm))
    for t in report["primary"]:
        x, y, m = t["a"], t["b"], t["metric"]
        close(t["mean"], t["sign"] * (report["arms"][x][m] - report["arms"][y][m]))
        assert (t["lo4"] > 0) == t["passed"]
    return len(rows)


def detectors():
    entries = values("face/head_lock")["models"]
    groups = {k: v["family"] for k, v in entries.items()}
    assert len(entries) == 26 and len(set(groups.values())) == 9
    for e in entries.values():
        assert e["source"]["total_mac"] == e["output"]["total_mac"]
    results = values("face/coordinate/results")
    previous = values("face/public/physical")
    for v in previous["parity"].values():
        assert v["input"] and v["output"]
    for tag, target in results["mean"].items():
        close(target, pools({k: v[tag] for k, v in results["models"].items()}, groups))
    for label, contrast in results["paired"].items():
        a, b = label.split("-")
        diffs = {k: np.asarray(v[a]) - v[b] for k, v in results["models"].items()}
        close(contrast["model_wins"], np.sum([d > 0 for d in diffs.values()], axis=0))
        close(contrast["delta_pp"], pools(diffs, groups))
    for alias in ["base", "folded"]:
        for name, r in previous["models"].items():
            close(r[alias], results["models"][name][alias])
    return groups


def external(groups):
    for cohort in ("primary", "confirm"):
        raw = values("face/outside/" + cohort)
        for label, value in raw["averages"].items():
            panels = []
            for q in raw["panels"].values():
                results = {m: w[label]["ap"] for m, w in q["models"].items()}
                assert set(results) == set(groups)
                est = pools(results, groups)
                close(est, q["averages"][label]["ap"])
                panels.append(est)
            close(value, np.mean(panels, axis=0))
        for key, decision in raw["decision"].items():
            left, right = key.split("-")
            delta = np.array(raw["averages"][left]) - raw["averages"][right]
            contrast = raw["contrasts"][key]
            close(delta, [contrast["AP50"]["pp"], contrast["AP75"]["pp"]])
            same = all(
                t["comparisons"][key]["AP75"]["pp"] > 0 for t in raw["panels"].values()
            )
            assert decision["pass"] == (
                same and contrast["AP75"]["lower8"] > 0 and delta[0] >= -0.1
            )
    rep = values("face/outside/calibration_sensitivity")
    direct = values("face/outside/confirm")["averages"]
    for n in (16, 64):
        ix = rep["budgets"].index(n)
        for a, k in [
            ("direct", "direct"),
            ("peer_after", "peers_after"),
            ("after", "direct_after"),
        ]:
            close(rep["averages"][a][ix]["fixed"], direct[k + str(n)])


def geometry():
    fixed = values("ranking/fit")
    for m in fixed["models"].values():
        for axis in ("x", "y"):
            row = m[axis]
            proof = row["proof"]
            assert proof["upper"] >= proof["lower"] - 1.0e-8 >= -1.0e-8
            close(proof["deploy_min"], row["minimum"]["robust"])
    q = values("ranking/quartet")
    repeat = values("ranking/simultaneous")
    for axis, c in q["axes"].items():
        for metric, t in c.items():
            x = repeat["axes"][axis][metric]
            close(t["nominal"], x["point_estimates"][2])
            assert x["first_observed"] == t["radius"]
    with (OUT / "ranking/revision_pairs.csv").open() as file:
        rows = list(csv.DictReader(file))
    for s, data in values("ranking/same_pairs")["results"].items():
        for level, records in data.items():
            for name, item in records.items():
                part = [
                    x
                    for x in rows
                    if x["source"] == s
                    and x["endpoint"] == level
                    and x["alternative"] == name
                ]
                assert len(part) == 325
                assert (
                    sum(int(x["consistent_flip"]) for x in part)
                    == item["same_reversal"]
                )
                assert (
                    sum(int(x["margin_1"]) for x in part)
                    == item["same_reversal_material"]
                )


def kits(extra):
    result = {}
    for file, source, manifest in [
        ("project-g-delta", "face/kit", "bundle"),
        ("coordinate-delta", "face/coordinate/portable", "archive"),
        ("weight-only", "vision/analytic/portable", "bundle"),
        *([("box-rules", "face/outside/rules_export", "archive")] if extra else []),
    ]:
        path = BASE / "output/universal_delta" / (file + ".zip")
        spec = values(source)
        if digest(path) != spec[manifest]:
            raise ValueError("Unverified bundle")
        with ZipFile(path) as z:
            assert z.testzip() is None
            if "files" in spec:
                assert set(z.namelist()) == set(spec["files"])
                for k, v in spec["files"].items():
                    assert hashlib.sha256(z.read(k)).hexdigest() == v
            result[file] = len(z.namelist())
    return result


def verify(final):
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    groups = detectors()
    external(groups)
    geometry()
    report = {
        "models": len(groups),
        "families": len(set(groups.values())),
        "narrow_rows": numeric(),
        "kits": kits(final),
    }
    if final:
        for k in (
            "face/coordinate/strict",
            "face/coordinate/timing",
            "face/coordinate/coreml",
            "face/coordinate/external_primary",
            "face/coordinate/external_confirm",
            "vision/analytic/result",
            "vision/analytic/controls_result",
            "vision/analytic/directed_result",
        ):
            values(k)
        r = values("vision/analytic/result")
        for a, s in r["macro"].items():
            close(
                s,
                np.mean(
                    [
                        q["models"][net][a]["accuracy"]
                        for q in r["panels"].values()
                        for net in r["models"]
                    ]
                ),
            )
        for a, flag in r["decisions"].items():
            assert flag == (r["contrasts"][a]["lower4"] > 0.0)
        q = values("face/coordinate/strict")
        assert len(q["estimates"]) == 4
        report["benchmarks"] = len(r["panels"])
        report["models_classification"] = len(r["models"])
        report["script"] = digest(__file__)
        save(OUT / "checks.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    verify("--complete" in sys.argv)
