"""Algebraic and real ONNX parity checks on archived training/dev images only."""

import argparse
import json
import tempfile
from pathlib import Path
from unittest import TestCase

import numpy as np
import onnx
from scipy.special import expit, logit

from experiments.frontier.runtime import Session
from experiments.l4.common import development

from . import six, yakhyo
from .audit import DATA, OUT, digest, graph
from .screen import input_tensor, proposals

ZERO = np.zeros((3, 5))
THETA = np.array(
    [
        [0.008, -0.013, 0.027, -0.016, -0.03],
        [-0.012, 0.004, -0.014, 0.021, 0],
        [0.011, 0.015, 0.02, -0.035, -0.08],
    ],
    "d",
)


class Algebra(TestCase):
    def test_edge_transform(self):
        rng = np.random.default_rng(314159)
        for row in THETA:
            dist = rng.uniform(0.1, 12, (90, 8))
            out = (dist @ six.mix(row, 2).T).reshape(-1, 4)
            x = dist.reshape(-1, 4)
            np.testing.assert_allclose(
                out[:, :2] + out[:, 2:],
                (x[:, :2] + x[:, 2:]) * np.exp(row[2:4]),
                rtol=1e-12,
            )
            np.testing.assert_allclose(
                (out[:, 2:] - out[:, :2] - x[:, 2:] + x[:, :2]) / 2,
                (x[:, :2] + x[:, 2:]) * row[:2],
                atol=1e-12,
            )

    def test_score_gate(self):
        scores = np.linspace(0.0051, 0.9999, 9999, dtype="f")
        a = np.zeros((len(scores), 6), "f")
        a[:, 4] = scores
        a[:, 5] = np.arange(len(scores)) % 3
        expected = a[scores > 0.05]
        raw = six.transform_rows(a, THETA)
        self.assertEqual(len(expected), len(raw))
        np.testing.assert_array_equal(expected[:, :4], raw[:, :4])
        z = logit(expected[:, 4].astype("d"))
        value = expit(z + (z - six.PIVOT) * THETA[expected[:, 5].astype(int), 4])
        np.testing.assert_allclose(value, raw[:, 4], atol=1e-7)

    def test_sparse_gate(self):
        x = np.zeros((1, 8400, 16), "f")
        x[:, :, 14] = 1
        x[0, [0, 200, 6400, 8000], 15] = [0.0049, 0.0051, 0.05, 0.99]
        x[0, :, 0:4] = [5, 10, 8, 16]
        raw = six.decode([x], 0.5, 1, 2)
        self.assertEqual(raw.shape, (3, 6))
        np.testing.assert_array_equal(raw[:, 5], [0, 1, 2])
        np.testing.assert_array_equal(raw[:, :4], np.tile([0, 0, 16, 32], (3, 1)))
        self.assertEqual(six.replay("m6s", raw, ZERO).shape, (1, 6))

    def test_yakhyo_levels(self):
        out = [
            np.ones((1, 16800, 4), "f"),
            np.zeros((1, 16800, 1), "f"),
            np.zeros((1, 16800, 10), "f"),
        ]
        out[1][0, [0, 12800, 16000], 0] = 0.55
        raw = yakhyo.decode(out, 0.5, 0, 0)
        np.testing.assert_array_equal(raw[:, 5], [0, 1, 2])
        np.testing.assert_array_equal(raw[:, 2], [32, 64, 128])
        np.testing.assert_array_equal(raw[:, 0], [-16, -32, -64])

    def test_bad_input(self):
        for value in [np.empty((1, 5)), np.full((3, 5), np.nan), np.full((3, 5), -1.0)]:
            with self.assertRaises(ValueError):
                six.rule(value)
        for api in (six, yakhyo):
            for k, p in api.models().items():
                with self.assertRaises(ValueError):
                    api.compile_model(k, ZERO, p)

    def test_baseline_identity(self):
        with tempfile.TemporaryDirectory(dir=DATA) as d:
            for api in (six, yakhyo):
                for k, p in api.models().items():
                    dest = Path(d) / (k + ".onnx")
                    api.compile_model(k, ZERO, dest)
                    self.assertEqual(digest(p), digest(dest))


def validate(api, k, batch, coreml):
    base = api.source(k)
    before = api.inspect(base)
    with tempfile.TemporaryDirectory(dir=DATA) as d:
        dest = Path(d) / (k + ".onnx")
        api.compile_model(k, THETA, dest)
        src = graph(base)
        alt = graph(dest)
        changed = []
        for x, y in zip(src.graph.initializer, alt.graph.initializer, strict=True):
            if x != y:
                assert (
                    x.name == y.name and x.dims == y.dims and x.data_type == y.data_type
                )
                assert x.name.startswith(
                    (
                        "detect.reg_preds.",
                        "detect.cls_preds.",
                        "class_head.class_head.",
                        "bbox_head.bbox_head.",
                    )
                )
                if "detect.reg_preds" in x.name:
                    np.testing.assert_array_equal(
                        onnx.numpy_helper.to_array(x)[4:],
                        onnx.numpy_helper.to_array(y)[4:],
                    )
                changed.append(x.name)
                y.CopyFrom(x)
        assert changed and src.SerializeToString() == alt.SerializeToString()
        after = api.inspect(dest)
        for metric in ("conv_mac", "total_mac", "nodes", "matmul_mac"):
            assert before[metric] == after[metric]
        source = api.capture(k, coreml)
        target = api.capture(k, coreml, dest)
        checked = 0
        absolute = np.zeros(2)
        api_diff = np.zeros(2)
        same = None
        if api is six:
            renamed = Path(d) / "renamed.onnx"
            onnx.save(six.runtime_graph(base), renamed)
            cpu = Session(k, 640, False, file=base)
            copy = Session(k, 640, False, file=renamed)
            same = True
            blob, *_ = input_tensor(k, batch[0])
            np.testing.assert_array_equal(cpu.run(blob)[0], copy.run(blob)[0])
            del cpu, copy
            ref = six.session(k, coreml)
        else:
            ref = Session(k, 640, coreml, file=base)
        for image in batch:
            cache = source(image)
            old = api.replay(k, cache, ZERO)
            blob, r, x, y = input_tensor(k, image)
            public = proposals(k, ref.run(blob), r, x, y)
            assert old.shape == public.shape
            if len(old):
                diff = np.abs(old - public)
                api_diff = np.maximum(api_diff, [diff[:, :4].max(), diff[:, 4].max()])
            expected = api.replay(k, cache, THETA)
            actual = api.replay(k, target(image), ZERO)
            assert expected.shape == actual.shape
            if len(actual):
                diff = np.abs(expected - actual)
                absolute = np.maximum(absolute, [diff[:, :4].max(), diff[:, 4].max()])
                checked += len(actual)
        if (
            absolute[0] > 0.002
            or absolute[1] > 0.0001
            or api_diff[0] > 0.002
            or api_diff[1] > 0.0001
            or not checked
        ):
            raise ValueError((k, absolute, api_diff, checked))
        report = {
            "key": k,
            "original": before,
            "updated": after,
            "source": api.URL[k],
            "status": "verified",
            "outputs": len(batch),
            "checked": checked,
            "changes": changed,
            "abs_err_pix_score": absolute.tolist(),
            "decoder_comparison": api_diff.tolist(),
            "cpu_reserved_name_exact": same,
        }
        print(k, checked, absolute, api_diff, flush=True)
        return report


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--coreml", action="store_true")
    options = args.parse_args()
    batch = [im for _, _, im, _ in development("dev", 3)]
    results = {}
    for adapter in (six, yakhyo):
        for key in adapter.models():
            results[key] = validate(adapter, key, batch, options.coreml)
    name = "verified_coreml" if options.coreml else "verified_cpu"
    (OUT / (name + ".json")).write_text(
        json.dumps({"theta": THETA.tolist(), "weights": results}, indent=2) + "\n"
    )
