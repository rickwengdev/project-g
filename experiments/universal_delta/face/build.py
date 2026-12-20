"""Verify and bind the new head projections before external evaluation."""

from __future__ import annotations

import sys
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.l4.build import audit
from experiments.selective import build as legacy
from experiments.selective import models, responses
from experiments.selective.delta import fit as old
from experiments.selective.transport import law, shift

from .. import solver
from ..common import BASE, HERE, digest, read, save
from . import calibrate as cal
from . import native

WEIGHTS = cal.WORK / "onnx"


def physical(k, entry):
    return models.FILES[k] if entry["refused"] else WEIGHTS / (k + ".onnx")


def sources():
    objects = [
        cal.PLAN,
        HERE / "plan.json",
        solver.__file__,
        native.__file__,
        cal.__file__,
        __file__,
        law.__file__,
        shift.__file__,
        old.__file__,
        old.RULES,
        cal.transfer.__file__,
        cal.transfer.REPORT / "rules.json",
    ]
    return {str(Path(p).relative_to(BASE)): digest(p) for p in objects}


def derivative(k):
    data = native.calibration(k)
    rng = np.random.default_rng(94721)
    used = rng.choice(len(data["z"]), min(160, len(data["z"])), replace=False)
    samples = native.subset(data, used)
    maxima = []
    for j in (0, 1):
        x = native.basis(k, samples, j)
        direction = rng.standard_normal(x.shape[2])
        step = 1.0e-5
        got = (
            native.realized(k, samples, j, step * direction)
            - native.realized(k, samples, j, -step * direction)
        ) / (2 * step)
        expected = x @ direction
        np.testing.assert_allclose(got, expected, atol=2.0e-6, rtol=2.0e-5)
        maxima.append(float(np.max(abs(got - expected))))
    return maxima


def verify_forward(k, src, path, record, batch):
    fp = models.capture(k, path, coreml=False)
    raw = models.capture(k, coreml=False)
    srccheck = models.capture(k, src, coreml=False)
    count = 0
    high = np.zeros(3)
    for im in batch:
        x = raw(im)
        original = models.replay(k, x)
        plain = models.replay(k, srccheck(im))
        if not np.array_equal(original, plain):
            np.testing.assert_allclose(original, plain, atol=1.0e-3, rtol=1.0e-5)
        expected = native.replay(k, x, 640 / max(im.shape[:2]), record)
        actual = models.replay(k, fp(im))
        if len(actual) != len(expected) or not np.isfinite(actual).all():
            raise ValueError(("Unexpected membership", k, len(actual), len(expected)))
        if len(actual):
            delta = abs(actual - expected)
            high = np.maximum(
                high,
                [
                    delta[:, :4].max(),
                    delta[:, 4].max(),
                    abs(actual[:, 4] - plain[:, 4]).max(),
                ],
            )
            count += len(actual)
    if not count or high[0] > 0.02 or max(high[1:]) > 2.0e-5:
        raise ValueError(("Real output parity", k, count, high))
    return {
        "rows": count,
        "max_box_px": high[0],
        "max_score_error": high[1],
        "max_score_change": high[2],
        "backend": "ORT CPU FP32",
    }


def prepare(k, batch, prior):
    tick = perf_counter()
    src = models.FILES[k]
    e = cal.projected(k)
    before = prior["models"][k]["before"]
    if digest(src) != before["sha256"]:
        raise ValueError(k)
    rows = native.fit(k, e["canvas_scenarios"])
    path = native.compile_model(k, rows, WEIGHTS / (k + ".onnx"))
    refused = path == src
    changed = [] if refused else audit(src, path)
    after = models.inspect(k, path) if not refused else before
    for m in (
        "total_mac",
        "nodes",
        "conv_mac",
        "matmul_mac",
        "conv",
        "convtranspose_mac",
    ):
        if before.get(m, 0) != after.get(m, 0):
            raise ValueError((m, k))
    if not (changed or refused and digest(src) == after["sha256"]):
        raise ValueError("Bad graph")
    parity = verify_forward(k, src, path, rows, batch)
    e.update(
        family=models.family(k),
        source=before,
        output=after,
        changes=changed,
        refused=refused,
        blocks=rows,
        parity=parity,
        jacobian_error=derivative(k),
        probes=digest(responses.result(k, "real")),
        sources=sources(),
    )
    save(cal.WORK / "prepared" / (k + ".json"), e)
    print(
        "projected",
        k,
        sum(r["accepted"] for r in rows),
        len(rows),
        parity["rows"],
        parity["max_box_px"],
        round(perf_counter() - tick, 1),
        flush=True,
    )


def check(entries, deep=False):
    if sorted(entries) != list(cal.KEYS):
        raise ValueError("Missing models")
    pins = sources()
    for k, e in entries.items():
        if (
            e["sources"] != pins
            or e["source"]["sha256"] != digest(models.FILES[k])
            or e["output"]["sha256"] != digest(physical(k, e))
        ):
            raise ValueError(("Stale file", k))
        if (
            set(e["coeff"]) != set(cal.ARMS) - {"folded"}
            or digest(responses.result(k, "real")) != e["probes"]
        ):
            raise ValueError("Unknown method")
        if deep:
            rebuilt = cal.projected(k)
            if any(e[m] != v for m, v in rebuilt.items()) or e["blocks"] != native.fit(
                k, rebuilt["canvas_scenarios"]
            ):
                raise ValueError(("Calibration drift", k))


def run(keys):
    if cal.LOCK.exists():
        raise FileExistsError("Head projection frozen")
    batch = [img for _, img in islice(responses.images("real"), 6)]
    prior = legacy.verify()
    for k in keys or cal.KEYS:
        p = cal.WORK / "prepared" / (k + ".json")
        if not keys and p.is_file() and read(p)["sources"] == sources():
            continue
        prepare(k, batch, prior)
    if keys:
        return
    entries = {k: read(cal.WORK / "prepared" / (k + ".json")) for k in cal.KEYS}
    check(entries, deep=True)
    save(
        cal.LOCK,
        {
            "plan": read(cal.PLAN),
            "models": entries,
            "methods": cal.ARMS,
            "sources": sources(),
        },
        once=True,
    )
    print("locked", digest(cal.LOCK), flush=True)


if __name__ == "__main__":
    run(sys.argv[1:])
