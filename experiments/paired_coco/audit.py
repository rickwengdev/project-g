"""Post-run checks using aggregate evidence only, optionally re-hashing local caches."""

from __future__ import annotations

import csv
import sys
from collections import Counter

import numpy as np

from . import analysis, dataset, envelope, predict, protocol, study
from .sources import DATA, REPORT, digest, read, seal

NAMES = {
    "xnano": "YOLOX-Nano",
    "xtiny": "YOLOX-Tiny",
    "xs": "YOLOX-S",
    "xm": "YOLOX-M",
    "v10n": "YOLOv10-N",
    "v10s": "YOLOv10-S",
    "v10m": "YOLOv10-M",
    "rt18": "RT-DETR R18",
    "rt34": "RT-DETR R34",
    "ytiny": "YOLOS-Tiny",
}


def label(row):
    a, _l, b, _r = row["spec"]
    if a == b:
        return NAMES[a]
    return NAMES[b] + " − " + NAMES[a]


def summarize(group):
    tests = np.asarray([v["values"] for v in group["details"]])
    switches = np.sign(tests[:, :, 0]) * np.sign(tests[:, :, 1]) < 0
    material = switches & (abs(tests[:, :, :2]).min(2) >= 0.1)
    same = switches.all(1) & (np.sign(tests[:, 0, 0]) == np.sign(tests[:, 1, 0]))
    strong = same & material.all(1)
    assert (
        list(switches.sum(0)) == group["flips"]
        and list(material.sum(0)) == group["material"]
    )
    assert (
        int(same.sum()) == group["replicated"]
        and int(strong.sum()) == group["replicated_material"]
    )
    return {
        "abs_gap_median": np.median(abs(tests), axis=(0, 1)).tolist(),
        "mean_abs_interaction": float(abs(tests[:, :, 2]).mean()),
        "max_abs_interaction": float(abs(tests[:, :, 2]).max()),
        "mean_by_panel": tests.mean(0).tolist(),
    }


def load_all(cache=True):
    current = read(REPORT / "result.json")
    bounds = read(REPORT / "envelope.json")
    assert current["lock"] == digest(study.SEAL) and bounds["plan"] == digest(
        envelope.EXTRA
    )
    assert current["table"] == digest(REPORT / "comparisons.csv") and bounds[
        "table"
    ] == digest(REPORT / "envelope.csv")
    keys = protocol.verify()["within"]
    receipts = {}
    scores = {}
    errors = []
    same = []
    manifests = {}
    for k in keys:
        f = read(REPORT / "fitted" / (k + ".json"))
        m = read(REPORT / "predictions" / (k + ".json"))
        assert m["inference"] == digest(predict.PINS)
        assert f["lock"] == digest(study.SEAL) and f["trace"] == digest(
            REPORT / "predictions" / (k + ".json")
        )
        assert m["source"] == read(protocol.LOCK)["design"]["models"][k]["sha256"]
        if cache:
            arr = predict.outputs(k)
            assert (
                m["images"] == len(arr)
                and sum(map(len, arr.values())) == m["candidates"]
            )
        receipts[k] = m
        for s in study.PANELS:
            path = REPORT / "evidence" / (s + "_" + k + ".json")
            assert digest(path) == current["inputs"][s + "_" + k]
            rec = read(path)
            assert rec["predictions"] == f["trace"] and rec["fit"] == digest(
                REPORT / "fitted" / (k + ".json")
            )
            assert (
                rec["resampling"]
                == read(REPORT / ("geometry_" + s + ".json"))["weights"]
            )
            errors.extend(rec["pycocotools_error"].values())
            assert all(
                a + "_" + t in rec["pycocotools_error"]
                for a in ("stock", "update")
                for t in ("coco", "sama")
            )
            if cache:
                draws, _ = study.records(k, s)
            for name, data in rec["points"].items():
                z = np.asarray(data["by_class"])
                assert (
                    z.shape == (2, 80) and (z >= 0).all() and z.max() <= 100 + 1.0e-10
                )
                np.testing.assert_allclose(
                    z.mean(1), current["scores"][s][k][name], atol=1.0e-9, rtol=0
                )
                if cache:
                    a, _, tag = name.partition("_")
                    np.testing.assert_allclose(
                        draws[a, tag][:, 0], z.mean(1), rtol=0.0, atol=1.0e-10
                    )
            scores[s, k] = rec["points"]
            manifests[s, k] = rec["classes"]
    assert max(errors) < 1.0e-8 and len(errors) * 160 == current["official_cells"]
    assert len({tuple(x) for x in manifests.values()}) == 1
    if cache:
        for src in ("coco", "sama", "rem", "images"):
            dataset.check(src)
    for endpoint, items in current["all"].items():
        tag, cut = endpoint.rsplit("_", 1)
        j = study.TARGETS.index(cut)
        for g, part in items.items():
            if not part["pairs"]:
                continue
            summarize(part)
            for row in part["details"]:
                k, a, l, b = row["spec"]
                for i, s in enumerate(study.PANELS):

                    def gap(t, s=s, k=k, a=a, l=l, b=b, j=j):
                        return (
                            scores[s, l][b + "_" + t]["mean"][j]
                            - scores[s, k][a + "_" + t]["mean"][j]
                        )

                    v = gap("coco")
                    h = gap(tag)
                    np.testing.assert_allclose(
                        row["values"][i], [v, h, h - v], rtol=0.0, atol=1.0e-8
                    )
                if g in ("within", "across") and endpoint == "sama_AP75":
                    lo, hi = np.array(row["lower"]), np.array(row["upper"])
                    crosses = (
                        (lo[:, 0] > analysis.EPS) & (hi[:, 1] < -analysis.EPS)
                    ) | ((hi[:, 0] < -analysis.EPS) & (lo[:, 1] > analysis.EPS))
                    assert row["supported"] == (np.all(crosses) and row["replicated"])
                    same.append(row["supported"])
    counts = 0
    for alt in envelope.ALTS:
        for tag, block in bounds["results"][alt].items():
            control = current["all"][alt + "_geom_AP75"][tag]["details"]
            for row, match in zip(block["pairs"], control, strict=True):
                assert row["pair"] == match["key"]
                for j, s in enumerate(study.PANELS):
                    x = row["policies"][s]
                    np.testing.assert_allclose(
                        [x["original"], x["substitution"]],
                        match["values"][j][:2],
                        atol=1.0e-8,
                        rtol=0.0,
                    )
                    for h, v in enumerate(x["global"]):
                        assert (
                            x["independent"][h] * (-1) ** h
                            <= x["by_class"][h] * (-1) ** h + 1.0e-8
                        )
                        assert x["by_class"][h] * (-1) ** h <= v * (-1) ** h + 1.0e-8
                    if cache:
                        k, a, l, b = match["spec"]

                        def tab(k, a, s=s, alt=alt):
                            with np.load(
                                DATA / "envelope" / (k + "_" + s + ".npz")
                            ) as p:
                                return p[alt + "_" + a]

                        t = tab(l, b) - tab(k, a)
                        for q, field in enumerate(("lower_witness", "upper_witness")):
                            np.testing.assert_allclose(
                                t[x[field], np.arange(80)].mean(),
                                x["by_class"][q],
                                atol=1.0e-9,
                                rtol=0,
                            )
                    counts += 1
    assert len(same) == 20 and counts == 80
    return {
        "verified_pair_curves": counts,
        "hypotheses": len(same),
        "compared_class_AP": len(errors) * 160,
        "official_max_abs_pp": max(errors),
        "images_per_model": {k: v["images"] for k, v in receipts.items()},
        "calls": sum(v["images"] for v in receipts.values()),
        "boxes": sum(v["candidates"] for v in receipts.values()),
        "runtime": dict(Counter(v["backend"] for v in receipts.values())),
    }


def descriptive():
    p = read(REPORT / "result.json")
    glob = p["all"]
    samples = {}
    scores = {}
    csv_path = REPORT / "methods.csv"
    with csv_path.open("w", newline="") as stream:
        wr = csv.writer(stream, lineterminator="\n")
        wr.writerow(["detector", "family", "panel", "arm", "policy", "AP50", "AP75"])
        for k in NAMES:
            scores[k] = {}
            for q, s in enumerate(study.PANELS):
                x = p["scores"][s][k]
                for rec, r in x.items():
                    arm, _, t = rec.partition("_")
                    wr.writerow([k, protocol.family(k), s, arm, t, *r])
            for key in p["scores"]["A"][k]:
                scores[k][key] = np.mean(
                    [p["scores"][s][k][key] for s in study.PANELS], axis=0
                ).tolist()
    for t in ("sama", "rem"):
        changes = {}
        for method in ("stock", "update"):
            raw = np.array([v[method + "_coco"] for v in scores.values()])
            full = np.array([v[method + "_" + t] for v in scores.values()])
            match = np.array([v[method + "_" + t + "_geom"] for v in scores.values()])
            changes[method] = {
                "original": raw.mean(0).tolist(),
                "complete": full.mean(0).tolist(),
                "geometry_only": match.mean(0).tolist(),
                "full_minus_original": (full - raw).mean(0).tolist(),
                "geometry_minus_original": (match - raw).mean(0).tolist(),
                "complete_minus_geometry": (full - match).mean(0).tolist(),
            }
        samples[t] = changes
    blocks = {
        name: {g: summarize(t) for g, t in r.items() if t["pairs"]}
        for name, r in glob.items()
    }
    out = {
        "scope": "Exploratory equal-panel mean, ten models equally weighted. Complete minus geometry also includes changes to unmapped coordinates, ignore flags and categories. Not a causal missing-label estimator.",
        "panels": samples,
        "by_model": scores,
        "gap": blocks,
        "csv": digest(csv_path),
    }
    seal(REPORT / "diagnostics.json", out)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use assertions")
    cache = "--portable" not in sys.argv
    res = load_all(cache)
    if cache:
        descriptive()
        seal(
            REPORT / "audit.json",
            {
                "checked": res,
                "program": digest(__file__),
                "main": digest(REPORT / "result.json"),
                "extra": digest(REPORT / "envelope.json"),
            },
        )
    print(res)
