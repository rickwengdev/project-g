"""Preflight the fixed-coordinate compiler and a matched mean-solver control."""

from __future__ import annotations

import sys
from itertools import islice

import numpy as np
import onnx

from experiments.selective import models, responses
from experiments.selective.public import catalog
from experiments.selective.public import pg_models as pg
from experiments.selective.public import pg_worker as worker

from ... import solver
from ...common import digest, read, save
from .. import calibrate as cal
from .. import native
from . import layout

WORK = cal.WORK / "coordinate"
REPORT = cal.REPORT / "coordinate"
LOCK = REPORT / "lock.json"


def program(k, raw, entry, t):
    role = entry["decoder"]
    m = onnx.load_model_from_string(raw)
    meta = {"role": role, "move": t.tolist(), "offset": t[:2].tolist()}
    if role == "anchors":
        meta.update(
            strategy="anchor_priors",
            anchors=(np.array(entry["anchors"], "d") * np.exp(t[2:])).tolist(),
        )
    elif role in ("dfl", "meituan"):
        variant = layout.configure(m, role, t)
        meta.update(strategy="lattice", variant=variant, offset=[0.0, 0.0])
    else:
        factor = {"retina": 5.0, "yunet": 1.0}
        size = t[2:] * factor[role] if role in factor else 0.5 * np.expm1(t[2:])
        records = [
            {
                "axis": a,
                "levels": levels,
                "accepted": True,
                "step": [0.0, float(size[a])],
            }
            for levels in native.law.structure(k)[0]
            for a in range(2)
        ]
        meta.update(strategy="linear", ops=native.recipe(k, m, records))
    return meta


def replay(raw, entry, images, meta=None):
    net, _ = worker.session(raw, False)
    out = []
    for img in images:
        canvas, scale = pg.center(img)
        x = pg.blob(canvas, entry["mode"], scale)
        values = net.run(None, {net.get_inputs()[0].name: x})
        if meta is not None:
            box = pg.decode(
                layout.decoder(entry, meta), values, layout.geometry(scale, meta)
            )
        else:
            box = pg.decode(entry, values, scale)
        out.append((box, values, scale[0]))
    return out


def check(k, raw, entry, t, batch):
    meta = program(k, raw, entry, t)
    compiled = layout.build(raw, meta)
    original = replay(raw, entry, batch)
    actual = replay(compiled, entry, batch, meta)
    nonbox = peak = 0.0
    count = 0
    for (q, v, r), (x, w, _) in zip(original, actual, strict=True):
        desired = layout.shift(q, r, t)
        np.testing.assert_array_equal(x[:, 4], q[:, 4])
        np.testing.assert_allclose(x[:, :4], desired[:, :4], rtol=0, atol=0.01)
        if entry["decoder"] == "dfl":
            nonbox = max(nonbox, float(abs(v[0][:, 4:] - w[0][:, 4:]).max()))
        if entry["decoder"] == "meituan":
            nonbox = max(nonbox, float(abs(v[0][:, :, 4:] - w[0][:, :, 4:]).max()))
        peak = max(peak, float(abs(x - desired).max(initial=0.0)))
        count += len(q)
    if nonbox > 1.0e-6 or not count:
        raise ValueError("Changed landmark or no verification")
    return {
        "source": pg.sha(raw),
        "output": pg.sha(compiled),
        "recipe": meta,
        "parity": peak,
        "nonbox": nonbox,
        "extra_bytes": len(compiled) - len(raw),
        "tested": count,
    }


def mean_control(k, scenarios, reference):
    data = native.calibration(k)
    records = []
    for original in reference:
        level, j = original["levels"], original["axis"]
        if original["reason"] == "support":
            records.append(original)
            continue
        active = np.isin(data["p"][:, 5], level)
        x, y = (native.subset(data, active & (data["id"] % 2 == i)) for i in (0, 1))
        b = native.basis(k, x, j)
        normal = np.sqrt(np.mean(b * b, axis=(0, 1))).clip(0.005)
        z = (b / normal).reshape(2 * len(b), -1)
        t = native.target(x["p"], j, scenarios)
        h = z.T @ z / len(b) + 0.002 * np.eye(z.shape[1])
        g = t.reshape(len(t), -1) @ z / len(b)
        d = solver.reference(h, g) / normal
        np.testing.assert_allclose(
            solver.solve(h, g).delta / normal,
            original["proposal"],
            rtol=1.0e-7,
            atol=1.0e-9,
        )
        ref = native.target(y["p"], j, scenarios)
        gain = 0.0
        selected = 0.0
        for rate in native.STEPS:
            v = native.realized(k, y, j, rate * d)
            value = float((2 * ref * v - v**2).sum(2).mean(1).min())
            if abs(v).max() <= 0.2 and value > max(gain, 1.0e-9):
                selected = rate
                gain = value
        records.append(
            {
                "axis": j,
                "levels": level,
                "accepted": selected != 0,
                "step": (selected * d).tolist(),
                "selection": selected,
                "gain": gain,
            }
        )
    return records


def main(keys):
    snap = catalog.freeze()
    model = read(cal.LOCK)["models"]
    batch = [u for _, u in islice(responses.images("real"), 6)]
    data = {}
    for k in keys or sorted(model):
        e = model[k]
        r = catalog.describe(snap, k)
        raw = models.FILES[k].read_bytes()
        result = check(k, raw, r, np.array(e["coeff"]["canvas4"][0]), batch)
        records = mean_control(k, np.array(e["canvas_scenarios"]), e["blocks"])
        graph = onnx.load_model_from_string(raw)
        rule = {"strategy": "linear", "ops": native.recipe(k, graph, records)}
        emit = layout.build(raw, rule)
        result["mean"] = {"blocks": records, "output": pg.sha(emit), "recipe": rule}
        data[k] = result
        print(
            k,
            result["recipe"]["strategy"],
            result["extra_bytes"],
            result["parity"],
            result["tested"],
            flush=True,
        )
    if not keys:
        save(
            LOCK,
            {
                "parent": digest(cal.LOCK),
                "layout": digest(layout.__file__),
                "prepare": digest(__file__),
                "models": data,
                "scope": "New post-hoc 640 decoder ablation, same original coefficients and original source models. Expanded compile-time constants and adjusted letterbox offsets are not weight-only adaptation.",
            },
            once=True,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
