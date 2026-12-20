"""Frozen-prediction event resampling for WIDER development. Comparisons are exploratory."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.frontier import paired
from experiments.frontier.wider_ap import LEVELS, annotations, evaluate

from ..common import digest, save
from . import warm


def weights(n=4000):
    return np.vstack(
        [
            np.ones(61),
            np.random.default_rng(342702).multinomial(61, np.ones(61) / 61, n),
        ]
    )


def paired_interval(y):
    return {
        "delta_pp": float(y[0]),
        "ci95_pp": np.quantile(y[1:], [0.025, 0.975]).tolist(),
        "lower3": float(np.quantile(y[1:], 0.05 / 3)),
    }


def summarize(pred, draw):
    v = paired.sample(pred, draw)
    out = evaluate(pred)
    np.testing.assert_allclose(v[0], list(out.values()), rtol=0, atol=1.0e-10)
    return {
        "ap50": out,
        "ap75": evaluate(pred, min_iou=0.75),
        "frames": len(pred),
        "kept": sum(len(x) for x in pred.values()),
    }, v


def read(f):
    with np.load(f, allow_pickle=False) as z:
        ids = z["keys"].tolist() if "keys" in z else list(annotations())
        return dict(
            zip(ids, np.split(z["pred"], z["counts"][:-1].cumsum()), strict=True)
        )


def store(path, pred):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(
            f,
            keys=list(pred),
            counts=list(map(len, pred.values())),
            pred=np.concatenate(list(pred.values())),
        )
    path.with_suffix(".tmp").replace(path)


def compare(y, ref):
    return {
        g: paired_interval(d) for g, d in zip(LEVELS, 100 * (y - ref).T, strict=True)
    }


def run(names, file):
    draw = weights()
    source = {}
    curves = {}
    for name in names:
        t0 = perf_counter()
        if name in warm.SOURCES:
            d = warm.read(name)
            receipt = {"source": name}
        else:
            p = Path(name) if name.endswith(".npz") else warm.WORK / f"warm_{name}.npz"
            d = read(p)
            receipt = {"prediction_sha": digest(p)}
        source[name], curves[name] = summarize(d, draw)
        source[name].update(receipt)
        print(
            name,
            round(perf_counter() - t0, 1),
            [round(v * 100, 4) for v in source[name]["ap50"].values()],
            flush=True,
        )
    comparisons = {k: compare(curves[names[0]], curves[k]) for k in names[1:]}
    save(
        warm.REPORT / file,
        {
            "candidate": names[0],
            "scope": "Development only. Data-dependent comparisons, fixed prediction bank. No post-selection coverage claim.",
            "event_draws": len(draw) - 1,
            "endpoints": source,
            "comparisons": comparisons,
        },
    )
    for name, table in comparisons.items():
        print(name, [round(v["delta_pp"], 3) for v in table.values()], flush=True)


if __name__ == "__main__":
    run(sys.argv[2:], sys.argv[1])
