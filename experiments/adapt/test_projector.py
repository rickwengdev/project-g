"""Synthetic-logit checks and offline graph verification. No data-set reads."""

import argparse
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from scipy.special import expit, softmax

from experiments.l4 import anchors, distance, distribution
from experiments.l4.convert import transform
from experiments.l4.registry import ADAPTERS, FILES

from . import project as pj

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/adapt/project"
DATA = ROOT / "data/adapt/project"
T = np.array(
    [
        [-0.024, 0.019, -0.054, 0.037, -0.05],
        [0.028, -0.021, 0.046, -0.078, -0.015],
        [0.008, 0.032, 0.019, 0.071, -0.083],
    ],
    "d",
)
ZERO = np.zeros((3, 5), "d")
N = 16384


def given(rng, zerosize):
    rows = rng.uniform(-1.0, 1.0, (128, 3, 5)) * [0.035, 0.035, 0.08, 0.08, 0]
    if zerosize:
        rows[:, :, 2:4] = 0.0
    return rows


def dfl_cache(z, levels):
    distances = softmax(z, axis=2) @ pj.K
    p = np.zeros((len(z), 71), "f")
    p[:, :2] = 100 - distances[:, :2]
    p[:, 2:4] = distances[:, :2] + distances[:, 2:]
    p[:, 4] = 0.7
    p[:, 5] = levels
    p[:, 6] = 1
    p[:, 7:] = z.reshape(len(z), 64)
    return p


def field(tag, rng):
    l = rng.integers(0, 3, N)
    if tag.startswith(("y5", "y7")):
        key = tag.split("_")[0]
        x = np.zeros((N, 13), "f")
        x[:, 0] = l
        x[:, 1] = rng.integers(0, 3, N)
        x[:, 2:4] = 3
        x[:, 4] = 1
        cx, w = (4.2, 2.4) if tag.endswith("saturated") else (1.4, 1.1)
        x[:, 7:9] = rng.uniform(-cx, cx, size=(N, 2))
        x[:, 9:11] = rng.uniform(-w, w, size=(N, 2))
        return key, x
    if tag.startswith("dfl"):
        z = (
            pj._dfl_prior(rng, 2 * N)
            .reshape(N, 2, 2, 16)
            .transpose(0, 2, 1, 3)
            .reshape(N, 4, 16)
        )
        if tag == "dfl_narrow":
            z *= 2.5
        if tag == "dfl_wide":
            z *= 0.4
        if tag == "dfl_flat":
            z = rng.normal(0, 0.03, z.shape)
        if tag == "dfl_onehot":
            z = np.full_like(z, -80.0)
            np.put_along_axis(z, rng.integers(1, 16, size=(N, 4, 1)), 0.0, axis=2)
        return "yolo11s", dfl_cache(z, l)
    x = np.ones((N, 11), "f")
    x[:, 0] = l
    x[:, 1:3] = 5.0
    x[:, 3:5] = 1.0
    x[:, 5:7] = 0.0
    x[:, 9] = 0.7
    key = tag.split("_")[0]
    if key == "retina50":
        z = 0.7 if tag == "retina50" else 1.6
        x[:, 7:9] = rng.uniform(-z, z, size=(N, 2)) / 0.2
    else:
        lo, hi = (1.0, 8.0) if tag == "yunet" else (3.0, 10.0)
        x[:, 7:9] = rng.uniform(np.log(lo), np.log(hi), size=(N, 2))
    return key, x


def metrics(result):
    c = result[:, :2]
    w = result[:, 2:]
    edge = np.column_stack((c - w * 0.5, c + w * 0.5))

    def rms(x):
        return float(np.sqrt(np.mean(x**2)))

    return {
        "edge_rms": rms(edge),
        "center_rms": rms(c),
        "size_rms": rms(w),
        "edge_abs_p95": float(np.quantile(abs(edge), 0.95)),
    }


def run_synthetic():
    rng = np.random.default_rng(730302)
    rules = given(rng, False)
    zero_size = rules.copy()
    zero_size[:, :, 2:4] = 0.0
    table = {}
    for tag in [
        "y5p",
        "y7s",
        "dfl",
        "retina50",
        "yunet",
        "y5p_saturated",
        "y7s_saturated",
        "dfl_narrow",
        "dfl_wide",
        "dfl_flat",
        "dfl_onehot",
        "retina50_wide",
        "yunet_large",
    ]:
        key, x = field(tag, rng)
        blocks = np.array_split(x, 128)
        p = ADAPTERS[key].replay(key, x, ZERO).astype("d")
        assert len(p) == len(x) and (p[:, 2:4] > 0).all()
        row = {}
        for label, ts in [("joint", rules), ("shift_only", zero_size)]:
            t = np.repeat(ts, len(x) // 128, 0)[np.arange(N), p[:, 5].astype(int)]
            c = p[:, :2] + (0.5 + t[:, :2]) * p[:, 2:4]
            w = p[:, 2:4] * np.exp(t[:, 2:4])
            out = {}
            for method, replay in [
                ("original", None),
                ("previous", ADAPTERS[key].replay),
                ("new", pj.replay),
            ]:
                r = (
                    p
                    if replay is None
                    else np.vstack(
                        [replay(key, b, s) for b, s in zip(blocks, ts, strict=True)]
                    ).astype("d")
                )
                np.testing.assert_array_equal(r[:, 4:], p[:, 4:])
                err = np.column_stack(
                    [
                        (r[:, :2] + 0.5 * r[:, 2:4] - c) / p[:, 2:4],
                        (r[:, 2:4] - w) / p[:, 2:4],
                    ]
                )
                out[method] = metrics(err)
            out["edge_rms_change_pct"] = (
                out["new"]["edge_rms"] / out["previous"]["edge_rms"] - 1
            ) * 100
            row[label] = out
        table[tag] = row
        print(tag, *[round(row[k]["edge_rms_change_pct"], 3) for k in row], flush=True)
    save("synthetic", {"cases_per_profile": N, "seed": 730302, "results": table})


def save(key, payload):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / (key + ".json")).write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n"
    )


def affine(mat, name, ops):
    y = mat.copy().astype("d")
    for part in ops[name]:
        i = part["start"]
        n = len(part["add"])
        sl = y[:, i : i + n]
        if part["matrix"]:
            sl[:] = sl @ np.array(part["matrix"]).T
        sl += np.array(part["add"])
    return y


def check_synthetic_fold(key, model, ops, t):
    """Verify affine reads against projected decoding without running a model."""
    rng = np.random.default_rng(7102)
    n = 150
    lvl = np.arange(n) % 3
    a = ADAPTERS[key]
    if a is distance:
        # Delegated unchanged; the older algebra is independently covered by test_distance.
        return {}
    if a is distribution:
        z = pj._dfl_prior(rng, 2 * n).reshape(n, 4, 16)
        x = dfl_cache(z, lvl)
        new = z.copy().reshape(n, -1)
        for i in range(3):
            mask = lvl == i
            name = f"{distribution.ASSETS[key][2]}.cv2.{i}.2.bias"
            new[mask] = affine(new[mask], name, ops)
        y = dfl_cache(new.reshape(n, 4, 16), lvl)
    elif a is anchors:
        x = np.ones((n, 13), "f")
        x[:, 0] = lvl
        x[:, 1] = (np.arange(n) // 3) % 3
        x[:, 5:7] = 0.0
        x[:, 7:] = rng.normal(0, 0.46, (n, 6))
        y = x.copy()
        params = {v.name: v for v in model.graph.initializer}
        for i in range(3):
            for layer, offset, anchor, scale in anchors._branches(
                key, params, f"model.{anchors.HEAD[key]}", i
            ):
                mask = (lvl == i) & (x[:, 1] == anchor)
                v = np.zeros((mask.sum(), params[layer + ".bias"].dims[0]))
                v[:, offset : offset + 5] = x[mask, 7:12] / scale
                y[mask, 7:12] = (
                    affine(v, layer + ".bias", ops)[:, offset : offset + 5] * scale
                )
    else:
        x = np.ones((n, 11), "f")
        x[:, 0] = lvl
        x[:, 5:9] = rng.normal(0, 0.8, (n, 4))
        x[:, 9] = 0.7
        y = x.copy()
        for i in range(3):
            mask = lvl == i
            index = (196 + 10 * i) if key == "retina50" else 59 + 2 * i
            name = model.graph.node[index].input[2]
            v = x[mask, 5:9]
            z = np.column_stack((v, v)) if key == "retina50" else v
            y[mask, 5:9] = affine(z, name, ops)[:, :4]
    scores = t.copy()
    scores[:, :4] = 0
    pred = a.replay(key, y, ZERO if a is anchors else scores)
    got = pj.replay(key, x, t)
    np.testing.assert_allclose(pred, got, atol=1.0e-4, rtol=0.0)
    return {"matches": len(pred), "max_abs": float(np.max(abs(pred - got)))}


def check_graphs():
    DATA.mkdir(exist_ok=True, parents=True)
    results = {}
    with tempfile.TemporaryDirectory(dir=DATA) as folder:
        dest = Path(folder) / "candidate.onnx"
        for key, src in FILES.items():
            row = {}
            for label, t in [("joint", T.copy()), ("shift_only", T * [1, 1, 0, 0, 0])]:
                original = onnx.load(src)
                ops = pj.make_ops(original, key, t)
                check = check_synthetic_fold(key, original, ops, t)
                pj.compile_model(key, t, dest)
                new = onnx.load(dest)
                changed = transform(original, ops)
                assert original.SerializeToString() == new.SerializeToString()
                del original
                before = onnx.load(src)
                for x, y in zip(
                    before.graph.initializer, new.graph.initializer, strict=True
                ):
                    assert (
                        x.name == y.name
                        and x.dims == y.dims
                        and x.data_type == y.data_type
                    )
                    if x != y:
                        y.CopyFrom(x)
                assert before.SerializeToString() == new.SerializeToString()
                row[label] = {
                    "changed": len(changed),
                    "nodes": len(new.graph.node),
                    "structural_equality": True,
                    **check,
                }
                del new, before
            results[key] = row
            print(key, row, flush=True)
    save(
        "graphs",
        {
            "test_rule": T.tolist(),
            "status": results,
            "project_sha256": hashlib.sha256(
                Path(pj.__file__).read_bytes()
            ).hexdigest(),
        },
    )


class TestProjection(unittest.TestCase):
    def test_invariance(self):
        u, v, b = pj._basis()
        for mat in (u, v):
            np.testing.assert_allclose(mat.sum(1), 0, atol=1.0e-12)
        self.assertEqual(b.shape, (16,))
        z = pj._dfl_prior(np.random.default_rng(7), 120).reshape(-1, 4, 16)
        x = dfl_cache(z, np.arange(len(z)) % 3)
        moved = x.copy()
        moved[:, 7:] += np.repeat([8.0, -4.0, 5.0, -2.0], 16)
        np.testing.assert_allclose(
            pj.replay("yolo11s", x, T),
            pj.replay("yolo11s", moved, T),
            atol=2.0e-5,
            rtol=0.0,
        )

    def test_identity(self):
        for tag in ["y5p", "y7s", "dfl", "retina50", "yunet"]:
            k, x = field(tag, np.random.default_rng(7))
            np.testing.assert_array_equal(
                pj.replay(k, x, ZERO), ADAPTERS[k].replay(k, x, ZERO)
            )

    def test_zero_size(self):
        for key in ["y5p", "y7s"]:
            gain, bias, _ = pj._anchor_map(key, (T * [1, 1, 0, 0, 0]).tobytes())
            np.testing.assert_allclose(gain[:, :, 2:4], 1.0, atol=1.0e-12)
            np.testing.assert_allclose(bias[:, :, 2:4], 0.0, atol=1.0e-12)

    def test_exact_anchor_integral(self):
        # New center loss cannot increase on the fixed quadrature.
        c = np.repeat(pj.NODES * 1.4, 12)
        w = np.tile(pj.NODES * 1.1, 12)
        area = np.outer(pj.WEIGHTS, pj.WEIGHTS).ravel()
        size = (2 * expit(w)) ** 2
        q = np.linspace(-0.47, 0.47, 40)

        def loss(m):
            y = 2 * expit(np.column_stack([c, w, np.ones_like(c)]) @ m)
            target = 2 * expit(c[:, None]) + size[:, None] * q
            return ((area / size.clip(0.25) ** 2)[:, None] * (target - y) ** 2).sum(0)

        old = np.vstack(
            (1 / (1 - q * q), 2 * q / (1 - q * q), np.log((1 + q) / (1 - q)))
        )
        new, _ = pj._anchor_projection(q, 0.02)
        self.assertTrue(np.all(loss(new) <= loss(old) + 1.0e-12))

    def test_rank_invariance(self):
        for tag in ["y5p", "y7s", "dfl", "retina50", "yunet"]:
            key, x = field(tag, np.random.default_rng(8))
            t = T * [0, 0, 0, 0, 1]
            np.testing.assert_array_equal(
                pj.replay(key, x, t), ADAPTERS[key].replay(key, x, t)
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--graphs", action="store_true")
    args = parser.parse_args()
    if args.synthetic:
        run_synthetic()
    if args.graphs:
        check_graphs()
