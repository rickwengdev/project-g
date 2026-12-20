"""Weight-only and synthetic invariants. Does not run a detector or load images."""

import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper as nh
from scipy.special import expit, logit, softmax

from . import prior as p

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/adapt/prior"


def rows_from_edges(z, w):
    ref, jac = p._edges(z, w)
    return p._summary(np.r_[ref, -1.0], jac, w[:1])


def transformed(k, m):
    """Change parameters while preserving output algebra."""
    arrays = {i.name: i for i in m.graph.initializer}

    def get(name):
        return nh.to_array(arrays[name]).copy()

    def put(name, a):
        arrays[name].CopyFrom(nh.from_array(a.astype(get(name).dtype), name))

    if k.startswith(("yolo1", "yolo8")):
        for i in range(3):
            key = next(
                s
                for s in arrays
                if s.endswith(f".cv2.{i}.2.weight")
                and s.removesuffix(f".cv2.{i}.2.weight") + ".dfl.conv.weight" in arrays
            )
            # Add the same affine function to every bin, independently for each side.
            for name in (key, key.removesuffix("weight") + "bias"):
                v = get(name)
                a = v.reshape(4, 16, -1)
                a += a[:, :1] * 0.125
                put(name, v)
        return "additive_bin_gauge"
    if k.startswith("scrfd"):
        # Insert W'=2W, b'=2b immediately before a compensating scalar.
        prod = {name: n for n in m.graph.node for name in n.output}
        seen = set()
        for output in m.graph.output[3:6]:
            n = prod[output.name]
            while n.op_type in ("Transpose", "Reshape"):
                n = prod[n.input[0]]
            if n.op_type != "Mul":
                # Scale the input to ReLU by a different positive factor in
                # each channel. Compensate in all consumers, including landmarks.
                act = prod[n.input[0]]
                prev = prod[act.input[0]]
                if act.op_type != "Relu" or prev.op_type != "Conv":
                    raise ValueError("Unsupported scale path")
                a = get(prev.input[2])
                scale = np.where(np.arange(len(a)) % 2 == 0, 0.5, 2.0)
                put(prev.input[2], a * scale)
                put(prev.input[1], get(prev.input[1]) * scale[:, None, None, None])
                for consumer in m.graph.node:
                    if n.input[0] in consumer.input:
                        if consumer.op_type != "Conv":
                            raise ValueError("Unexpected consumer")
                        par = consumer.input[1]
                        put(par, get(par) / scale[None, :, None, None])
                continue
            w = prod[n.input[0]]
            for param in w.input[1:]:
                if param not in seen:
                    put(param, get(param) * 2)
                    seen.add(param)
            gain = n.input[1]
            if gain not in seen:
                put(gain, get(gain) * 0.5)
                seen.add(gain)
        return "opposite_distance_scales" if seen else "channel_scale_at_relu"
    if k == "retina50":
        for i in range(3):
            for n in m.graph.node[227 + 10 * i].input[1:]:
                v = get(n)
                u = v.reshape(2, 2, -1)
                u += u[:, :1] * 0.125
                put(n, v)
        return "additive_class_gauge"
    if k == "yunet":
        for i in range(52, 70, 2):
            for n in m.graph.node[i].input[1:]:
                put(n, get(n) * 2)
            n = m.graph.node[i + 1].input[1]
            put(n, get(n) * 0.5)
        return "pointwise_depthwise_compensation"
    if k.startswith("y7"):
        for level in range(3):
            suffix = f".im.{level}.implicit"
            name = next(s for s in arrays if s.endswith(suffix))
            prefix = name.removesuffix(suffix)
            put(name, get(name) * 0.5)
            for w in ("weight", "bias"):
                par = f"{prefix}.m.{level}.{w}"
                put(par, get(par) * 2)
        return "output_gain_compensation"
    # Reverse the channels of the deepest feature producer and invert the
    # permutation at its sole consumer. The intervening SiLU is channelwise.
    prod = {name: n for n in m.graph.node for name in n.output}
    head = next(
        n
        for n in m.graph.node
        if n.op_type == "Conv" and n.input[1].endswith(".m.2.weight")
    )
    act = prod[head.input[0]]
    prev = prod[act.input[0]]
    if (
        act.op_type != "Mul"
        or prev.op_type != "Conv"
        or prod[act.input[1]].op_type != "Sigmoid"
        or prod[act.input[1]].input[0] != act.input[0]
        or sum(head.input[0] in n.input for n in m.graph.node) != 1
    ):
        raise ValueError("Invalid SiLU permutation path")
    for param in prev.input[1:]:
        put(param, get(param)[::-1])
    put(head.input[1], get(head.input[1])[:, ::-1])
    return "channel_permutation_at_silu"


def audit(extras=False):
    from experiments.l4.registry import FILES

    report = {}
    if extras:
        files = {
            "yolo11m_alt": ROOT / "data/adapt/yolo11m-face.onnx",
            "yolo12l": ROOT / "data/adapt/yolo12l-face.onnx",
        }
    else:
        files = FILES
    for k, f in files.items():
        m = onnx.load(f, load_external_data=False)
        d = p.describe(k, m)
        trust = p.trust(k, m)
        free = p.fully_unlabeled(k, m)
        if (
            d.shape != (3, len(p.FEATURES))
            or d.dtype != np.float64
            or not np.isfinite(d).all()
        ):
            raise ValueError(k)
        if (
            trust.dtype != np.float64
            or trust.shape != (3, 5)
            or not ((trust >= 0) & (trust <= 1)).all()
        ):
            raise ValueError("Invalid trust")
        if free.shape != (3, 5) or not (
            np.isfinite(free).all()
            and (abs(free[:, :2]) <= 0.018).all()
            and (free[:, 2:4] == 0).all()
            and (free[:, 4] >= -0.06).all()
            and (free[:, 4] <= 0).all()
        ):
            raise ValueError("Unbounded update")
        # The input graph must be immutable.
        if m.SerializeToString() != f.read_bytes():
            raise ValueError("Changed graph")
        change = transformed(k, m)
        onnx.checker.check_model(m)
        delta = np.abs(p.describe(k, m) - d).max()
        trust_delta = np.abs(p.trust(k, m) - trust).max()
        free_delta = np.abs(p.fully_unlabeled(k, m) - free).max()
        if max(delta, trust_delta, free_delta) > 1.0e-5:
            raise ValueError((k, delta, trust_delta, free_delta))
        report[k] = {
            "features": d.tolist(),
            "trust": trust.tolist(),
            "fully_unlabeled": free.tolist(),
            "algebraic_change": change,
            "max_abs_error": {
                "features": float(delta),
                "trust": float(trust_delta),
                "fully_unlabeled": float(free_delta),
            },
        }
    OUT.mkdir(parents=True, exist_ok=True)
    if extras:
        check_equivalent(FILES["yolo11m"], files["yolo11m_alt"])
    with (OUT / ("additional.json" if extras else "weights.json")).open("w") as stream:
        json.dump(
            {
                "features": p.FEATURES,
                "implementation": hashlib.sha256(
                    Path(p.__file__).read_bytes()
                ).hexdigest(),
                "rows": report,
            },
            stream,
            indent=2,
            allow_nan=False,
        )
        stream.write("\n")
    print(json.dumps({k: v["max_abs_error"] for k, v in report.items()}, indent=2))


def check_equivalent(first, second):
    # Compare tensors by normalized layer identity, independently of execution
    # order, exporter prefixes or differences in signed zero representations.
    def conv_map(file):
        m = onnx.load(file, load_external_data=False)
        params = {a.name: a for a in m.graph.initializer}
        out = {}
        for node in m.graph.node:
            if node.op_type != "Conv":
                continue
            name = node.input[1].replace("model.model.", "model.")
            if name in out:
                raise ValueError("Ambiguous tied kernels")
            out[name] = tuple(nh.to_array(params[v]) for v in node.input[1:])
        return out, p.describe("yolo11m", m)

    left, x = conv_map(first)
    right, y = conv_map(second)
    if set(left) != set(right):
        raise ValueError("Different convolution layouts")
    total = [0, 0]
    equal = [0, 0]
    for name, items in left.items():
        for i, (a, b) in enumerate(zip(items, right[name], strict=True)):
            total[i] += 1
            equal[i] += int(np.array_equal(a, b))
    details = {
        "sha256": [hashlib.sha256(f.read_bytes()).hexdigest() for f in (first, second)],
        "comparison": "Compare Conv tensors by normalized layer name, using np.array_equal on the values.",
        "kernel_total": total[0],
        "kernel_equal": equal[0],
        "bias_total": total[1],
        "bias_equal": equal[1],
        "max_abs_descriptor_delta": float(np.max(np.abs(x - y))),
    }
    (OUT / "alternate_export.json").write_text(json.dumps(details, indent=2) + "\n")


class ReadoutInvariants(unittest.TestCase):
    def test_channel_gauge(self):
        rng = np.random.default_rng(4257)
        b = rng.normal(size=5)
        w = rng.normal(size=(5, 37, 3, 3))
        a = p._summary(b, w[:4], w[4:])
        scale = np.geomspace(0.001, 1000.0, 37)
        perm = rng.permutation(37)
        transformed = w[:, perm] * scale[None, :, None, None]
        r = p._summary(b, transformed[:4], transformed[4:])
        np.testing.assert_allclose(a, r, atol=1e-12, rtol=1e-12)
        h = rng.normal(size=(37, 3, 3))
        np.testing.assert_allclose(
            (w * h).sum((1, 2, 3)),
            (transformed * h[perm] / scale[:, None, None]).sum((1, 2, 3)),
            atol=1e-12,
        )

    def test_probability_derivatives(self):
        rng = np.random.default_rng(178)
        z = rng.normal(size=2)
        w = rng.normal(size=(2, 8, 1, 1))
        for root in [False, True]:
            ref, g = p._product(z, w, root)

            def f(x, root=root):
                return logit(
                    expit(z + w[:, :, 0, 0] @ x).prod() ** (0.5 if root else 1.0)
                )

            self.assertAlmostEqual(f(np.zeros(8)), ref)
            h = 1.0e-5
            for j, e in enumerate(np.eye(8)):
                self.assertAlmostEqual(
                    (f(h * e) - f(-h * e)) / (2 * h), g[0, j, 0, 0], places=7
                )

    def test_dfl_gauge_and_jacobian(self):
        rng = np.random.default_rng(900)
        z = rng.normal(size=64)
        w = rng.normal(size=(64, 17, 1, 1))
        ref, jac = p._dfl(z, w)
        bias = z + np.repeat(rng.normal(size=4), 16)
        kernels = w + np.repeat(rng.normal(size=(4, 17, 1, 1)), 16, axis=0)
        origin, j2 = p._dfl(bias, kernels)
        np.testing.assert_allclose(origin, ref, atol=1.0e-12)
        np.testing.assert_allclose(jac, j2, atol=1.0e-12)

        # The center displacement is normalized by a FIXED reference size.
        def decode(x):
            r = softmax((z + w[:, :, 0, 0] @ x).reshape(4, 16), axis=1) @ np.arange(16)
            return np.r_[(r[2:] - r[:2]) / (2 * np.exp(ref[2:])), np.log(r[2:] + r[:2])]

        h = 1.0e-5
        for j, e in enumerate(np.eye(17)):
            diff = (decode(h * e) - decode(-h * e)) / (2 * h)
            np.testing.assert_allclose(diff, jac[:, j, 0, 0], atol=1.0e-8)
        np.testing.assert_array_equal(
            p._dfl(z, np.ones_like(w))[1],
            np.zeros_like(jac),
        )

    def test_coincident_directions(self):
        w = np.eye(5).reshape(5, 5, 1, 1)
        w[0] = w[1]
        d = p._summary(np.zeros(5), w[:4], w[4:])
        t = p._trust(np.tile(d, (3, 1)))
        self.assertTrue(np.all(t[:, :2] == 0))
        self.assertTrue(np.all(t[:, 2:4] > 0))

    def test_constant_head(self):
        # Constant outputs are uninformative even for strongly nonzero bias.
        z = np.array([0.2, 0.3, 0.4, 0.5])
        w = np.zeros((4, 12, 1, 1))
        np.testing.assert_array_equal(
            p._trust(np.tile(rows_from_edges(z, w), (3, 1))), np.zeros((3, 5))
        )

    def test_inputs_cannot_be_inferred_from_weights(self):
        # Same fixed affine weights, two input worlds with opposite latent means.
        u = np.array([1.0, 0.0, 0.0, 0.0])
        a, b = 1.0, -1.0
        for update in (-0.018, -0.002, 0.002, 0.018):
            risks = [(u[0] * x + update) ** 2 - (u[0] * x) ** 2 for x in [a, b]]
            self.assertGreater(max(risks), 0)
            self.assertAlmostEqual(sum(risks), 2 * update**2)

    def test_general_basis_is_not_invariant(self):
        # A non-diagonal mixing can preserve the function but change channel votes.
        rng = np.random.default_rng(217)
        w = rng.normal(size=(5, 6))
        h = rng.normal(size=6)
        a = np.eye(6)
        a[1, 0] = 4
        v = w @ np.linalg.inv(a)
        np.testing.assert_allclose(v @ (a @ h), w @ h)
        ref = p._summary(np.zeros(5), w[:4], w[4:])
        shifted = p._summary(np.zeros(5), v[:4], v[4:])
        self.assertGreater(np.linalg.norm(ref - shifted), 0.01)

    def test_pivot_and_polarity(self):
        z = np.linspace(-22.0, 22.0, 10000)
        for t in [0.05, 0.05**2]:
            for rho in [0.0, -0.005, -0.06]:
                pivot = logit(t)
                score = expit(z + (z - pivot) * rho)
                np.testing.assert_array_equal(score > t, expit(z) > t)
                above = score > t
                self.assertTrue((score[above] <= expit(z[above])).all())


if __name__ == "__main__":
    if "--audit" in sys.argv:
        audit("--extras" in sys.argv)
    else:
        unittest.main()
