"""Check the 4/8/16 layout, graph content, sparse decoding and folded CPU/Core ML parity."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
from onnx import numpy_helper as nh

from experiments.l4.common import development

from . import yv2 as y
from .audit import DATA, OUT, digest, graph
from .test_adapters import THETA, ZERO


class Layout(TestCase):
    def test_zero(self):
        with TemporaryDirectory(dir=DATA) as folder:
            src = y.source("yv2")
            m = graph(src)
            y.check_layout(m)
            p = y.compile_model("yv2", ZERO, Path(folder) / "id.onnx")
            self.assertEqual(digest(p), digest(src))

    def test_known_order(self):
        sizes = y.SIZES
        raw = [np.zeros((1, 100800, 6), "f")] + [
            np.zeros((1, 3, s, s, 6), "f") for s in sizes
        ]
        for i, offset in enumerate([0, 76800, 96000]):
            idx = offset + sizes[i] ** 2
            raw[0][0, idx, 4:] = 0.5
            raw[0][0, idx, :2] = y.STRIDES[i] * 0.5
            raw[0][0, idx, 2:4] = y.ANCHORS[i, 1]
        a = y.decode(raw, 1.0, 0, 0)
        np.testing.assert_array_equal(a[:, 5], np.arange(3))
        np.testing.assert_array_equal(a[:, 6], np.ones(3))
        np.testing.assert_allclose(y.reencode(a, ZERO), a[:, :6], atol=1.0e-6, rtol=0)

    def test_empty(self):
        x = np.empty((0, 18), "f")
        self.assertEqual(y.replay("yv2", x, THETA).shape, (0, 6))

    def test_pivot(self):
        t = ZERO.copy()
        t[:, 4] = [-0.02, -0.06, -0.01]
        rng = np.random.default_rng(454)
        z = np.zeros((2000, 18), "f")
        z[:, 5] = np.arange(len(z)) % 3
        z[:, 9] = 1
        z[:, 12:] = rng.normal(0, 1, (len(z), 6))
        z[:, :6] = y.reencode(z, ZERO)
        u = y.replay("yv2", z, t)
        self.assertLessEqual(len(u), int((z[:, 4] > 0.05).sum()))
        self.assertTrue(np.all(u[:, 4] > 0.05))


def verify(coreml):
    key = "yv2"
    src = y.source(key)
    with TemporaryDirectory(dir=DATA) as folder:
        dest = y.compile_model(key, THETA, Path(folder) / "test.onnx")
        m = graph(src)
        alt = graph(dest)
        changed = []
        for a, b in zip(m.graph.initializer, alt.graph.initializer, strict=True):
            if a != b:
                assert (
                    a.name == b.name and a.dims == b.dims and a.data_type == b.data_type
                )
                assert a.name.startswith("model.34.m.")
                np.testing.assert_array_equal(
                    nh.to_array(a)[5::6], nh.to_array(b)[5::6]
                )
                changed.append(a.name)
                b.CopyFrom(a)
        assert len(changed) == 6 and alt.SerializeToString() == m.SerializeToString()
        before = y.inspect(src)
        after = y.inspect(dest)
        assert (
            before["conv_mac"] == after["conv_mac"]
            and before["total_mac"] == after["total_mac"]
        )
        source = y.capture(key, coreml)
        folded = y.capture(key, coreml, dest)
        admitted = 0
        count = 0
        dec_error = np.zeros(2)
        compare_error = np.zeros(2)
        for _, _, image, _ in development("dev", 3):
            raw = source(image)
            rebuilt = y.reencode(raw, ZERO)
            if len(rebuilt):
                delta = abs(rebuilt - raw[:, :6])
                dec_error = np.maximum(
                    dec_error, [delta[:, :4].max(), delta[:, 4].max()]
                )
            predicted = y.replay(key, raw, THETA)
            target = y.replay(key, folded(image), ZERO)
            count += len(rebuilt)
            admitted += len(target)
            if predicted.shape != target.shape:
                raise ValueError((len(predicted), len(target)))
            if len(target):
                delta = abs(predicted - target)
                compare_error = np.maximum(
                    compare_error, [delta[:, :4].max(), delta[:, 4].max()]
                )
        if (
            max(compare_error[0], dec_error[0]) > 0.002
            or max(compare_error[1], dec_error[1]) > 0.0001
        ):
            raise ValueError((compare_error, dec_error))
        return {
            "input": before,
            "output": after,
            "raw_count": count,
            "retained": admitted,
            "images": 6,
            "changes": changed,
            "decoder_max_xywh_score": dec_error.tolist(),
            "deployment_max_xywh_score": compare_error.tolist(),
            "strides": y.STRIDES.tolist(),
            "anchors": y.ANCHORS.tolist(),
            "theta": THETA.tolist(),
            "adapter_sha256": digest(Path(y.__file__)),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--coreml", action="store_true")
    cli = p.parse_args()
    stats = verify(cli.coreml)
    file = OUT / ("yv2_verification_" + ("coreml" if cli.coreml else "cpu") + ".json")
    file.write_text(json.dumps(stats, indent=2) + "\n")
    print(stats["deployment_max_xywh_score"])
