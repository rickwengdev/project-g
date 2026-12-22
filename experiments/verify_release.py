"""Verify published Project G summaries from hashes, aggregate tables and fixed decisions."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports"
ROUTES = REPORT / "operator_routes"


def read(file):
    return json.loads(file.read_bytes())


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def close(x, y, tol=1e-8):
    np.testing.assert_allclose(x, y, rtol=0, atol=tol, equal_nan=False)


def bindings():
    plans = [*ROUTES.glob("*/*.sha256"), REPORT / "mech_estimate/plan.sha256"]
    assert len(plans) == 6
    for path in plans:
        expected, name = path.read_text().split()
        assert digest(ROOT / name) == expected, name
    n = 0
    for path in sorted(ROUTES.glob("*/freeze.json")):
        spec = read(path)
        sources = spec.get("sha256", spec.get("scripts"))
        assert sources
        if path.parent.name == "steering_forecast":
            for amendment in read(path.parent / "amendments.json"):
                assert amendment["confirmation_seen"]
                sources.update(amendment["sha256"])
        for name, h in sources.items():
            base = ROOT / "experiments/operator_routes" / path.parent.name
            candidates = [ROOT / name, ROOT / "experiments" / name, base / name]
            assert any(f.is_file() and digest(f) == h for f in candidates), name
            n += 1
    pub = read(REPORT / "mech_estimate/publication.json")
    for gate in "ab":
        for name, h in read(REPORT / f"mech_estimate/freeze_{gate}.json")[
            "files"
        ].items():
            path = ROOT / "experiments/mech_estimate" / name
            if name == "data.py":
                assert (
                    h == pub["original_data_py"]
                    and digest(path) == pub["public_data_py"]
                )
            elif name == "DEVIATIONS.md":
                part = path.read_bytes().split("## 關卡 B".encode())[0].rstrip() + b"\n"
                assert hashlib.sha256(part).hexdigest() == h
            else:
                assert digest(path) == h, name
            n += 1
    print(
        f"PASS {len(plans)} plans, {n} source bindings (including declared amendments and relocated lookup)",
        flush=True,
    )


def routes():
    mix = read(ROUTES / "interchange/confirm.json")
    vote = [v["vote_mixed"] - v["vote_same"] for v in mix["per_task"].values()]
    assert len(vote) == 44 and mix["networks"] == 1100
    close(np.mean(vote), mix["primary_vote_mixed_minus_same"]["mean"])
    with (ROUTES / "repair_audit/per_task.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    v = read(ROUTES / "repair_audit/result.json")
    for k, arm in v["arms"].items():
        part = [x for x in rows if x["arm"] == k]
        assert len(part) == len({x["task"] for x in part}) == 24
        close(np.mean([float(x["accuracy"]) for x in part]), arm["accuracy"])
    a = v["arms"]
    assert (
        a["D3"]["accuracy"]
        < a["D7"]["accuracy"]
        < a["D4"]["accuracy"]
        < a["E2"]["accuracy"]
    )
    assert not v["decision"]["recorded_advantage_survives_intercept"]
    selected = read(ROUTES / "noise_metric/freeze.json")["stage1"]
    z = read(ROUTES / "noise_metric/result.json")
    with np.load(ROUTES / "noise_metric/cells.npz", allow_pickle=False) as x:
        assert set(x.files) == {
            "task",
            "arm",
            "shot",
            "draw",
            "accuracy",
            "accuracy_loo",
        }
        for arm in ("B1", "B2", "B7"):
            m = (x["arm"] == arm) & np.isin(x["task"], selected) & (x["shot"] > 0)
            assert int(m.sum()) == 2560
            close(
                x["accuracy"][m].mean(dtype=float), z["stage1"]["accuracy"][arm]["few"]
            )
    assert z["decision"]["success"] and not z["decision"]["practical"]
    prior = read(ROUTES / "prior_damping/result.json")
    with (ROUTES / "prior_damping/confirm_draws.csv").open(newline="") as stream:
        trials = list(csv.DictReader(stream))
    for k in ("pooled", "hidden"):
        v = prior["small"][k + "_64"]
        close(v["arms"]["A14"]["kl"] / v["arms"][v["best_simple"]]["kl"], v["ratio"])
        for arm in ("A14", v["best_simple"]):
            values = [
                float(t["kl"])
                for t in trials
                if t["setting"] == "mobilenet_small_" + k
                and t["n"] == "64"
                and t["arm"] == arm
            ]
            assert len(values) == v["draws"]
            close(np.mean(values), v["arms"][arm]["kl"], 1e-5)
    rows = read(ROUTES / "steering_forecast/result.json")["decision"]["rows"]
    assert (
        len(
            [
                x
                for x in rows
                if x["rule"] == "P1" and x["k"] == 1 and x["outcome"] == "met"
            ]
        )
        == 3
    )
    a = read(REPORT / "mech_estimate/gate_a_confirm.json")
    b = read(REPORT / "mech_estimate/gate_b_confirm.json")
    assert (
        a["layers_passing"] == 2 and a["decision"] == "pass" and b["chosen"] == "R1+R2"
    )
    assert len(b["layers"]) == 3 and not b["layers_passing"] and b["decision"] == "stop"
    for k, value in b["layers"].items():
        assert value["vectors"] == 200 and value["R1+R2"]["ratio"] > 0.70
        assert (
            a["layers"][k]["vectors"] == 48
            and a["layers"][k]["ratios"]["all"]["ratio"] < 0.5
        )
    print(
        "PASS 44 task mixer comparison, 24 task repair, noise, prior, steering and mechanism checks",
        flush=True,
    )


def sweep():
    p = ROUTES / "pruning_ablation"
    for k, record in read(p / "replay.json")["results"].items():
        filename = p / (k + "_result.json")
        assert digest(filename) == record["raw"]
        data = read(filename)
        assert data.pop("seconds") == record["original_seconds"]
        value = json.dumps(
            data,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
        assert (
            hashlib.sha256(value).hexdigest()
            == record["original_statistics"]
            == record["rerun_statistics"]
        )
        assert sorted(data) == record["compared"]
    data = read(p / "ablation_result.json")
    groups = defaultdict(list)
    for row in data["rows"]:
        assert 0 < row["size"] <= row["budget"]
        groups[(row["keep"], row["budget"])].append(row)
    assert len(groups) == 8 and len(data["rows"]) == 384
    text = (p / "README.md").read_text()
    for (keep, size), g in groups.items():
        assert {(z["task"], z["seed"]) for z in g} == {
            (t, s) for t in data["tasks"] for s in data["seeds"]
        }
        mean = np.mean(
            [
                [v["arms"][a][0] for a in ("full", "cut", "ls", "ls_b", "distil")]
                for v in g
            ],
            axis=0,
        )
        assert (
            f"| {keep} | {size} | " + " | ".join(f"{v:.3f}" for v in mean) + " |"
            in text
        )
    print("PASS 384 exploratory pruning records and all table rows", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    bindings()
    routes()
    sweep()
    for script in ("reproduce.py", "triangle/stats.py"):
        subprocess.run(
            [sys.executable, "-B", str(ROOT / "experiments/paired_coco" / script)],
            check=True,
        )
