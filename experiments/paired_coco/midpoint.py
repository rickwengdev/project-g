"""Post-selection sensitivity intervals on val2017, without touching train2017."""

from __future__ import annotations

import hashlib
import io
import sys

import numpy as np

from . import analysis, dataset, metric, orientation, predict, study
from .sources import DATA, REPORT, digest, read, seal

LOCK = REPORT / "midpoint_lock.json"
RESULT = REPORT / "midpoint.json"
TRACES = REPORT / "midpoint_draws.zip"
CACHE = DATA / "midpoint"


def spec():
    study.check()
    return {
        "code": digest(__file__),
        "parent": digest(REPORT / "orientation.json"),
        "design": digest(REPORT / "orientation_lock.json"),
        "observation": "AP75 observed before choosing this check. New AP50 values are exploratory too. No fresh detector holdout.",
        "contrasts": "Midpoint versus each revised endpoint on the same triple support. Keep original inventory. Fixed stock predictions only. Original shared exponential draws. Max standardized critical value across 2 panels x 2 endpoints x 2 IoUs x (10 individual models + roster mean). Report each batch. No adjustment for earlier selection.",
    }


def run():
    if read(LOCK) != spec():
        raise ValueError("Plan drift")
    if read(orientation.LOCK) != orientation.spec():
        raise ValueError("Wrong parent implementation")
    keys = study.check()["within"]
    labels = {k: dataset.source(k) for k in dataset.FILES}
    earlier = read(orientation.OUTPUT)["results"]["common"]
    original = read(REPORT / "result.json")
    CACHE.mkdir(exist_ok=True, parents=True)
    curves = []
    for s in study.PANELS:
        ids = sorted(dataset.split()[s])
        support, targets = orientation.inputs("common", s, labels, ids)
        if support != earlier[s]["support"]:
            raise ValueError("Triangle drift")
        w = study.draw(s, len(ids))
        if (
            hashlib.sha256(w.tobytes()).hexdigest()
            != read(REPORT / f"geometry_{s}.json")["weights"]
        ):
            raise ValueError("Draw drift")
        panel = []
        for k in keys:
            cache = CACHE / f"{s}_{k}.npz"
            mark = cache.with_suffix(".ok")
            if not mark.exists():
                p = predict.outputs(k)
                obj = metric.Response([p[i] for i in ids], orientation.CATS)
                vals = np.stack(
                    [obj.run(q, w, orientation.CATS).mean(2) for q in targets]
                )
                with cache.with_suffix(".tmp").open("wb") as tmp:
                    np.savez_compressed(tmp, values=vals)
                cache.with_suffix(".tmp").replace(cache)
                seal(mark, {"file": digest(cache), "lock": digest(LOCK)})
            if read(mark) != {"file": digest(cache), "lock": digest(LOCK)}:
                raise ValueError("Wrong cache")
            with np.load(cache, allow_pickle=False) as r:
                m = r["values"]
            np.testing.assert_allclose(
                m[:, 1, 0] - original["scores"][s][k]["stock_coco"][1],
                earlier[s]["models"][k],
                rtol=0,
                atol=1e-9,
            )
            panel.append(m[2] - m[:2])
            print("support checked", s, k, flush=True)
        curves.append(panel)
    curves = np.asarray(curves)
    output = io.BytesIO()
    np.savez_compressed(output, contrasts=curves)
    if TRACES.exists():
        with np.load(TRACES, allow_pickle=False) as saved:
            np.testing.assert_array_equal(curves, saved["contrasts"])
    else:
        with TRACES.open("xb") as fp:
            fp.write(output.getvalue())
    seal(RESULT, describe(curves, keys))


def describe(d, keys):
    if d.shape != (2, 10, 2, 2, 2001) or not np.isfinite(d).all():
        raise ValueError("Unexpected dimensions")
    all_d = np.concatenate([d, d.mean(1, keepdims=True)], axis=1)
    c = analysis.simultaneous(all_d)
    raw = all_d[..., 0]
    margin = c * all_d[..., 1:].std(-1, ddof=1)
    table = {}
    for i, s in enumerate(study.PANELS):
        table[s] = {}
        for j, k in enumerate([*keys, "mean"]):
            table[s][k] = {}
            for h, t in enumerate(orientation.FIXED["common"][:2]):
                for l, metric_name in enumerate(study.TARGETS):
                    v = raw[i, j, h, l]
                    r = margin[i, j, h, l]
                    table[s][k][t + "_" + metric_name] = [
                        float(v),
                        float(v - r),
                        float(v + r),
                    ]
    return {
        "lock": digest(LOCK),
        "traces": digest(TRACES),
        "family": int(raw.size),
        "critical": c,
        "axes": [
            "panel A/B",
            keys,
            ["minus Sama", "minus ReM"],
            ["AP50", "AP75"],
            "point, then paired exponential draws",
        ],
        "report": ["delta", "simultaneous lower", "simultaneous upper"],
        "bands": table,
    }


def verify():
    if digest(__file__) != read(LOCK)["code"]:
        raise ValueError("Different interval program")
    output = read(RESULT)
    if output["lock"] != digest(LOCK) or output["traces"] != digest(TRACES):
        raise ValueError("Changed results")
    with np.load(TRACES, allow_pickle=False) as a:
        x = a["contrasts"]
    keys = read(REPORT / "design_lock.json")["design"]["plan"]["within"]
    q = describe(x, keys)
    np.testing.assert_allclose(q["critical"], output["critical"], rtol=0, atol=1e-8)
    for s in study.PANELS:
        for k in [*keys, "mean"]:
            for contrast, item in q["bands"][s][k].items():
                np.testing.assert_allclose(
                    item, output["bands"][s][k][contrast], rtol=0, atol=1e-8
                )
    print("checked", q["family"], "post-selection intervals")


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        if LOCK.exists() or CACHE.exists() or RESULT.exists() or TRACES.exists():
            raise ValueError("Late freeze")
        seal(LOCK, spec())
    elif sys.argv[1] == "run":
        run()
        verify()
    elif sys.argv[1] == "verify":
        verify()
    else:
        raise ValueError("freeze/run/verify")
