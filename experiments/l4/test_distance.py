"""Synthetic tests and a tiny local fit/dev-only check for distance heads."""

import argparse
import hashlib
import json
import unittest
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import onnx
from scipy.special import logit

from .distance import (
    EXTRA,
    LOW,
    PIVOT,
    SHARED,
    URL,
    _rule,
    _sparse,
    _transforms,
    capture,
    compile_model,
    models,
    replay,
)

THETA = np.array(
    [
        [-0.013, 0.023, 0.040, -0.009, -0.10],
        [0.008, -0.002, -0.022, 0.012, 0.063],
        [0.005, 0.019, 0.01, 0.027, 0.19],
    ]
)
ZERO = np.zeros_like(THETA)
PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "data/l4/distance"
REPORT = PROJECT / "reports/l4/distance"


class Distance(unittest.TestCase):
    def test_geometry_in_distance_space(self):
        d = np.array([[1.2, 0.8, 1.6, 2.0], [5.0, 3.2, 1.1, 0.8]])
        wh = d[:, :2] + d[:, 2:]
        c = (d[:, 2:] - d[:, :2]) / 2
        for k in models():
            for t in _rule(k, THETA):
                (a, b), (m, off) = _transforms(t)
                q = (m @ d.ravel() + off).reshape(2, 4)
                np.testing.assert_allclose(
                    (q[:, 2:] - q[:, :2]) / 2, c + t[:, :2] * wh, atol=1e-12
                )
                np.testing.assert_allclose(
                    q[:, 2:] + q[:, :2], np.exp(t[:, 2:4]) * wh, atol=1e-12
                )
                for delta in [-1.0, 0.0, 1.0]:
                    np.testing.assert_allclose(
                        a @ np.full(2, PIVOT + delta) + b, PIVOT + delta * (1 + t[:, 4])
                    )

    def test_shared_head(self):
        for key in SHARED:
            rule = _rule(key, THETA)
            np.testing.assert_allclose(
                rule[:, :, :4], np.tile(THETA[:, :4].mean(0), (3, 2, 1))
            )
            np.testing.assert_array_equal(
                rule[:, :, 4], np.tile(THETA[[0, 2], 4], (3, 1))
            )
            x = np.array(
                [[4, 5, 9, 10, 0.33, i, a] for i in range(3) for a in range(2)], "f"
            )
            y = replay(key, x, THETA)
            np.testing.assert_allclose(
                logit(y[:, 4]),
                PIVOT + (logit(0.33) - PIVOT) * (1 + rule[:, :, 4].ravel()),
                atol=3.0e-7,
            )
            np.testing.assert_array_equal(replay(key, x, ZERO), x[:, :6])
            self.assertEqual(replay(key, x[:0], THETA).shape, (0, 6))

    def test_admission(self):
        out = [np.full((n, 1), LOW, "f") for n in (12800, 3200, 800)]
        out.extend(np.ones((n, 4), "f") for n in (12800, 3200, 800))
        for i in range(3):
            out[i][2 * i + 1, 0] = 1.0
        x = _sparse(out, 0.5, 2, 0)
        self.assertEqual(x.shape, (3, 7))
        np.testing.assert_array_equal(x[:, 5:7], [[0, 1], [1, 1], [2, 1]])
        np.testing.assert_array_equal(x[0, :5], [-20, -16, 32, 32, 1.0])
        with np.errstate(invalid="raise"):
            np.testing.assert_array_equal(replay("scrfd05", x, THETA)[:, 4], np.ones(3))
        bad = THETA.copy()
        bad[0, 4] = -1.0
        with self.assertRaises(ValueError):
            replay("scrfd10", x, bad)

    def test_forbidden_overwrite(self):
        with self.assertRaises(ValueError):
            compile_model("scrfd05", THETA, models()["scrfd05"])


def local_images():
    from dataset import decode
    from experiments.robust.data import sources

    for domain in ("wider", "ufdd"):
        for part in ("fit", "dev"):
            archive, members = sources(domain, part)
            with ZipFile(archive) as f:
                yield decode(f.read(next(iter(members.values()))))


def audit(coreml=False):
    """Check exact graph and numerical reconstruction on four fixed local frames."""
    frames = list(local_images())
    receipt = {
        "backend": "Core ML" if coreml else "CPU",
        "samples": "first fit and dev in WIDER train and UFDD",
        "theta": THETA.tolist(),
        "checks": {},
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    fingerprints = {}
    for key, src in models().items():
        dest = compile_model(key, THETA, DATA / (key + ".onnx"))
        original, folded = onnx.load(src), onnx.load(dest)
        # Compare the actual filters of every non-output convolution. Different
        # export naming or stripped landmarks alone do not establish independence.
        tensors = {t.name: t for t in original.graph.initializer}
        kernels = [
            onnx.numpy_helper.to_array(tensors[n.input[1]])
            for n in original.graph.node
            if n.op_type == "Conv" and not n.input[1].startswith("bbox_head.stride_")
        ]
        fingerprints[key] = [hashlib.sha256(k.tobytes()).hexdigest() for k in kernels]
        changed = []
        for x, y in zip(
            original.graph.initializer, folded.graph.initializer, strict=True
        ):
            if x != y:
                if (
                    x.name != y.name
                    or x.dims != y.dims
                    or x.data_type != y.data_type
                    or not x.name.startswith(
                        ("bbox_head.stride_cls.", "bbox_head.stride_reg.")
                    )
                ):
                    raise ValueError(x.name)
                changed.append(x.name)
                y.CopyFrom(x)
        if original != folded or len(changed) != (4 if key in SHARED else 12):
            raise ValueError("Unexpected graph mutation")
        baseline = capture(key, coreml)
        deployed = capture(key, coreml, dest)
        stats = {
            "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
            "output_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
            "nodes": len(folded.graph.node),
            "changed": changed,
            "max_abs_box_px": 0.0,
            "max_abs_score": 0.0,
            "proposals": 0,
        }
        for im in frames:
            a = baseline(im)
            b = deployed(im)
            np.testing.assert_array_equal(a[:, 5:], b[:, 5:])
            ref = replay(key, a, THETA)
            np.testing.assert_allclose(b[:, :4], ref[:, :4], atol=0.002, rtol=0)
            np.testing.assert_allclose(b[:, 4], ref[:, 4], atol=1.0e-5, rtol=0)
            stats["proposals"] += len(a)
            for field, idx in [("max_abs_box_px", slice(0, 4)), ("max_abs_score", 4)]:
                stats[field] = max(
                    stats[field],
                    float(np.max(np.abs(b[:, idx] - ref[:, idx]), initial=0)),
                )
        if not stats["proposals"]:
            raise ValueError("No proposals to verify")
        stats["outputs"] = len(original.graph.output)
        stats["non_output_conv_count"] = len(fingerprints[key])
        stats["non_output_conv_sha256"] = hashlib.sha256(
            "".join(fingerprints[key]).encode()
        ).hexdigest()
        if key in EXTRA:
            stats["source"] = URL + EXTRA[key][0]
            if stats["source_sha256"] != EXTRA[key][1]:
                raise ValueError("Upstream mismatch")
        receipt["checks"][key] = stats
        print(
            key,
            stats["proposals"],
            stats["max_abs_box_px"],
            stats["max_abs_score"],
            flush=True,
        )
    receipt["shared_non_output_kernels"] = {
        f"{a} vs {b}": len(set(fingerprints[a]) & set(fingerprints[b]))
        for a, b in combinations(fingerprints, 2)
    }
    label = "coreml" if coreml else "cpu"
    (REPORT / f"{label}.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--coreml", action="store_true")
    audit(cli.parse_args().coreml)
