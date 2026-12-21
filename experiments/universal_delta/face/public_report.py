"""WIDER replay from pinned FP32 candidates plus separate physical graph evaluation."""

from __future__ import annotations

import csv
import json
import sys
from time import perf_counter

import numpy as np

from experiments.frontier.wider_ap import LEVELS, annotations
from experiments.selective.explore import warm
from experiments.selective.public import pg_metrics as pg
from experiments.selective.public import results
from experiments.selective.reserve import statistics as st

from ..common import digest, read, save
from . import build, wider
from . import calibrate as cal

WORK = cal.WORK / "public_metrics"
REPORT = cal.REPORT / "public"
METHODS = tuple(m for m in cal.ARMS if m != "folded")
COMPARE = (
    "base",
    "constant4",
    "worst4",
    "corrected",
    "worst_affine",
    "affine4",
    "mean4",
    "canvas4",
)
DRAWS = 4000
SEED = 576099


def recover(d, names):
    p = np.column_stack([d["boxes"], d["scores"]])
    return dict(zip(names, np.split(p, d["n"][:-1].cumsum()), strict=True))


def candidates(p, gt):
    return pg.evidence(list(p.values()), gt, list(map(len, p.values())))[0]


def single(k, e, shape, gt, counts, sampler):
    p = WORK / (k + ".npz")
    record = results.records(True) / k / "receipt.json"
    stamp = digest(cal.LOCK) + digest(record) + digest(__file__)
    if p.exists():
        if p.with_suffix(".ok").read_text() != stamp + digest(p):
            raise ValueError(k)
        with np.load(p) as cache:
            return json.loads(str(cache["points"])), {
                a: cache[a] for a in cache.files if a != "points"
            }
    t = perf_counter()
    raw = results.read_evidence(k, boxes=True)
    original = recover(raw, list(gt))
    info = read(record)["model"]
    if info["arms"]["base"]["sha256"] != e["source"]["sha256"]:
        raise ValueError(k)
    points, curves = {}, {}
    targets = list(gt.values())
    for a in METHODS:
        if a == "base":
            data = raw
        else:
            pred = {n: cal.apply(e, a, x, shape[n]) for n, x in original.items()}
            data = candidates(pred, targets)
            if not np.array_equal(data["n"], raw["n"]) or not np.array_equal(
                data["scores"], raw["scores"]
            ):
                raise ValueError("Score identity changed")
        stats = pg.summarize(data, counts)
        points[a] = np.array(
            [[100 * stats[q][s] for s in LEVELS] for q in ("AP50", "AP75")]
        ).tolist()
        if a in COMPARE:
            cur = 100 * np.stack([sampler.sample(data, v) for v in (50, 75)], axis=1)
            np.testing.assert_allclose(cur[0], points[a], rtol=0, atol=1.0e-8)
            curves[a] = cur
    p.parent.mkdir(exist_ok=True, parents=True)
    with p.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(
            stream, points=json.dumps(points, allow_nan=False), **curves
        )
    p.with_suffix(".partial").replace(p)
    p.with_suffix(".ok").write_text(stamp + digest(p))
    print(k, round(perf_counter() - t, 2), np.round(points["worst4"][0], 3), flush=True)
    return points, curves


def summarize(items, draws, families, arms, pairs):
    keys = sorted(items)

    def mean(which):
        return {
            a: st.balanced(
                {k: np.array(items[k][a]) for k in which}, which, families
            ).tolist()
            for a in arms
        }

    overall = mean(keys)
    family = {
        g: mean([k for k in keys if families[k] == g])
        for g in sorted(set(families.values()))
    }
    contrasts = {}
    for a, b in pairs:
        d = st.balanced({k: draws[k][a] - draws[k][b] for k in keys}, keys, families)
        pooled = {
            q: dict(zip(LEVELS, r.tolist(), strict=True))
            for q, r in (("ap50", d[0, 0]), ("ap75", d[0, 1]))
        }
        pooled.update(
            delta_pp=d[0].tolist(),
            lower95=np.quantile(d[1:], 0.025, axis=0).tolist(),
            upper95=np.quantile(d[1:], 0.975, axis=0).tolist(),
            lower6=np.quantile(d[1:], 0.05 / 6, axis=0).tolist(),
            model_wins=np.sum(
                [(draws[k][a][0] - draws[k][b][0]) > 0 for k in keys], 0
            ).tolist(),
            family_wins=np.sum(
                [np.array(v[a]) > np.array(v[b]) for v in family.values()], 0
            ).tolist(),
        )
        contrasts[a + "-" + b] = pooled
    return {"mean": overall, "families": family, "models": items, "paired": contrasts}


def run(stage):
    physical = stage == "physical"
    lock = read(cal.LOCK)
    build.check(lock["models"])
    gt = annotations()
    names, counts = results.references()
    assert list(gt) == names
    sampler = pg.Sampler(names, counts, "event", DRAWS, SEED)
    families = {k: i["family"] for k, i in lock["models"].items()}
    wh = warm.shapes()
    points, draws = {}, {}
    parity = {}
    for k, e in lock["models"].items():
        if not physical:
            if not (results.records(True) / k / "receipt.json").exists():
                continue
            points[k], draws[k] = single(k, e, wh, gt, counts, sampler)
        elif (wider.WORK / k / "record.json").is_file():
            p = read(wider.WORK / k / "record.json")["result"]
            first = read(results.records(True) / k / "receipt.json")["model"]
            parity[k] = {
                "input": first["input_sha256"] == p["input_sha256"],
                "output": first["arms"]["base"]["prediction_sha256"]
                == p["arms"]["base"]["prediction_sha256"],
            }
            points[k] = {}
            draws[k] = {}
            for arm in ("base", "folded"):
                d = wider.load(k, arm)
                raw = 100 * np.stack([sampler.sample(d, i) for i in (50, 75)], axis=1)
                points[k][arm] = raw[0].tolist()
                draws[k][arm] = raw
            print(
                "physical",
                k,
                np.round(points[k]["folded"][0], 4),
                parity[k],
                flush=True,
            )
    if set(points) != set(families):
        print("Waiting for", sorted(set(families) - set(points)), flush=True)
        return
    if physical:
        arms = ("base", "folded")
        pairs = (("folded", "base"),)
    else:
        arms = METHODS
        pairs = (
            ("worst4", "base"),
            ("worst4", "constant4"),
            ("worst_affine", "affine4"),
            ("worst4", "corrected"),
            ("worst4", "mean4"),
            ("constant4", "base"),
            ("canvas4", "base"),
        )
    summary = summarize(points, draws, families, arms, pairs)
    summary.update(
        stage=stage,
        head=digest(cal.LOCK),
        code=digest(__file__),
        units="percentage points",
        levels=LEVELS,
        metrics=["AP50", "AP75"],
        samples=DRAWS,
        seed=SEED,
        parity=parity,
        scope="WIDER validation, 3226 frames, 61-event paired resampling, fixed score bins. Development set. No official test claim.",
    )
    save(REPORT / (stage + ".json"), summary, once=True)
    with (REPORT / (stage + ".csv")).open("w", newline="") as f:
        c = csv.writer(f)
        c.writerow(
            [
                "weight",
                "family",
                "mac_g",
                "arm",
                "easy50",
                "medium50",
                "hard50",
                "easy75",
                "medium75",
                "hard75",
                "three_targets",
            ]
        )
        for k, r in points.items():
            for a, x in r.items():
                c.writerow(
                    [
                        k,
                        families[k],
                        lock["models"][k]["source"]["total_mac"] / 1.0e9,
                        a,
                        *x[0],
                        *x[1],
                        all(
                            y >= t
                            for y, t in zip(x[0], [96.5, 95.5, 87.0], strict=True)
                        ),
                    ]
                )
    print("done", stage, flush=True)


if __name__ == "__main__":
    if sys.argv[1] not in ("physical", "post"):
        raise ValueError("Choose study")
    run(sys.argv[1])
