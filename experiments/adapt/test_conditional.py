"""Synthetic, weight-only audit of conditional references. No data loaders."""

import hashlib
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
from scipy.special import expit, logit

from . import conditional as c
from .test_prior import transformed

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/adapt/conditional"


def _probe(stats, kind, b, w, z, s, anchor=None):
    """Reconstruct h explicitly, as a check on the compact covariance calculation."""
    j = c._tangent(kind, b, w, anchor)
    stats["anchors"] += 1
    for gamma in c.GAMMAS:
        d = (j * j).sum((0, 2, 3)) + gamma * (s * s).sum((0, 2, 3))
        for smooth in (0.0, 0.5) if w.shape[2] * w.shape[3] > 1 else (0.0,):
            cov = c._cov(w, j, s, gamma, smooth)
            v = cov[6:, 6:]
            for target in c.LEVELS:
                q = np.sqrt(target) if kind == "anchor" else target
                off = logit(q) - z
                alpha = c._dual(v, off)
                if alpha is None:
                    stats["infeasible"] += 1
                    continue
                if not np.any(alpha):
                    stats["already_high"] += 1
                    continue
                h = (alpha[:, None, None, None] * s).sum(0)
                h = (1 - smooth) * h + smooth * h.sum((1, 2), keepdims=True)
                h = np.divide(
                    h,
                    d[:, None, None],
                    out=np.zeros_like(h),
                    where=d[:, None, None] > 0,
                )
                actual_box = b + (w * h).sum((1, 2, 3))
                actual_z = z + (s * h).sum((1, 2, 3))
                conf = np.prod(expit(actual_z)) ** (0.5 if kind == "depthwise" else 1.0)
                err = np.max(np.abs(actual_box - (b + cov[:4, 6:] @ alpha)))
                stats["references"] += 1
                stats["max_box_error"] = max(stats["max_box_error"], float(err))
                stats["max_confidence_shortfall"] = max(
                    stats["max_confidence_shortfall"], float(target - conf)
                )
                stats["max_kkt_error"] = max(
                    stats["max_kkt_error"],
                    float(np.max(np.abs((v @ alpha - off) * alpha))),
                )
                stats["negative_feature_references"] += int((h < 0).any())
                # A diagnostic only. Clipping the mode is not a constrained re-fit.
                if kind in {"distance", "ssd", "depthwise"}:
                    stats["relu_references"] += 1
                    positive = z + (s * h.clip(0)).sum((1, 2, 3))
                    clipped = np.prod(expit(positive)) ** (
                        0.5 if kind == "depthwise" else 1.0
                    )
                    stats["relu_clipped_below_target"] += int(clipped < target - 1.0e-7)
                if err > 1.0e-7 or conf < target - 1.0e-7:
                    raise ValueError("Inconsistent compact conditional reference")


def audit():
    from experiments.l4.registry import FILES

    files = {**FILES, "yolo12l": ROOT / "data/adapt/yolo12l-face.onnx"}
    result = {}
    original = c._proposal
    for k, f in files.items():
        m = onnx.load(f, load_external_data=False)
        stats = {
            "anchors": 0,
            "references": 0,
            "already_high": 0,
            "infeasible": 0,
            "max_box_error": 0.0,
            "max_confidence_shortfall": 0.0,
            "max_kkt_error": 0.0,
            "negative_feature_references": 0,
            "relu_references": 0,
            "relu_clipped_below_target": 0,
        }

        def wrapped(*args, stats=stats):
            _probe(stats, *args)
            return original(*args)

        with patch.object(c, "_proposal", wrapped):
            t = c.estimate(k, m)
        if (
            t.shape != (3, 5)
            or t.dtype != np.float64
            or not np.isfinite(t).all()
            or np.any(abs(t[:, :2]) > 0.018)
            or np.any(t[:, 2:] != 0)
        ):
            raise ValueError(k)
        if stats["anchors"] == 0:
            couples = []
            for i in range(3):
                ids = [
                    n.input[0]
                    for n in m.graph.node
                    if n.op_type == "Conv"
                    and n.input[1].endswith(
                        (f".cv2.{i}.2.weight", f".cv3.{i}.2.weight")
                    )
                ]
                couples.append(len(set(ids)))
            if couples != [2, 2, 2] or np.any(t):
                raise ValueError(f"Unverified branch refusal {k}")
        if m.SerializeToString() != f.read_bytes():
            raise ValueError("Model changed by read-only analysis")
        kind = transformed(k, m)
        onnx.checker.check_model(m)
        other = c.estimate(k, m)
        error = float(np.max(np.abs(t - other)))
        if error > 1.0e-6 or np.any((t == 0) != (other == 0)):
            raise ValueError((k, error))
        stats["reparameterization"] = kind
        stats["max_abs_rule_delta"] = error
        stats["active_axes"] = int(np.count_nonzero(t))
        stats["theta"] = t.tolist()
        result[k] = stats
    OUT.mkdir(exist_ok=True, parents=True)
    sha = hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest()
    receipt = {
        "method_sha256": sha,
        "rule": "Conditional algebra audit only. No inference, images, labels or task metrics.",
        "thresholds": c.LEVELS,
        "gammas": c.GAMMAS,
        "rows": result,
    }
    (OUT / "audit.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )
    print("checked", len(result), "graphs")
    for field in (
        "anchors",
        "references",
        "active_axes",
        "infeasible",
        "already_high",
        "negative_feature_references",
        "relu_references",
        "relu_clipped_below_target",
    ):
        print(field, sum(r[field] for r in result.values()))
    for field in (
        "max_abs_rule_delta",
        "max_box_error",
        "max_confidence_shortfall",
        "max_kkt_error",
    ):
        print(field, max(r[field] for r in result.values()))
    print("active", sum(bool(r["active_axes"]) for r in result.values()))
    print("max_shift", max(np.max(np.abs(r["theta"])) for r in result.values()))


class ReferenceChecks(unittest.TestCase):
    def test_zero_bias_nonzero_conditional(self):
        # At h=0 a perfectly symmetric box is produced. Foreground shifts it.
        b = np.ones(4)
        w = np.array([-0.05, 0, 0.05, 0]).reshape(4, 1, 1, 1)
        s = np.ones((1, 1, 1, 1))
        z = np.zeros(1)
        expected = -0.25 * 0.05 * logit(0.6) / 2
        np.testing.assert_allclose(c._decode("distance", b), [0.0, 0.0])
        np.testing.assert_allclose(
            c._proposal("distance", b, w, z, s), [expected, 0.0], atol=1.0e-14
        )
        np.testing.assert_allclose(
            c._proposal("distance", b, -w, z, s), [-expected, 0.0], atol=1.0e-14
        )

    def test_sign_disagreement(self):
        b = np.array([1.05, 1.0, 0.95, 1.0])
        w = np.array([-0.05, 0, 0.05, 0]).reshape(4, 1, 1, 1)
        np.testing.assert_array_equal(
            c._proposal("distance", b, w, np.zeros(1), np.ones((1, 1, 1, 1))),
            np.zeros(2),
        )

    def test_invisible_direction(self):
        b = np.array([1.1, 1.0, 0.9, 1.0])
        w = np.zeros((4, 2, 1, 1))
        w[0, 0, 0, 0] = 0.1
        s = np.array([0.0, 1.0]).reshape(1, 2, 1, 1)
        np.testing.assert_array_equal(
            c._proposal("distance", b, w, np.zeros(1), s), np.zeros(2)
        )
        np.testing.assert_array_equal(
            c._proposal("distance", b, w, np.zeros(1), s * 0), np.zeros(2)
        )

    def test_pair_constraints(self):
        v = np.array([[1.0, -1.0], [-1.0, 1.0]])
        self.assertIsNone(c._dual(v, np.array([1.0, 1.0])))
        np.testing.assert_array_equal(
            c._dual(np.eye(2), np.array([-1.0, -1.0])), np.zeros(2)
        )
        np.testing.assert_allclose(
            c._dual(np.eye(2), np.array([1.0, -2.0])), [1.0, 0.0]
        )
        rng = np.random.default_rng(693)
        for _ in range(100):
            a = rng.normal(size=(2, 5))
            t = rng.normal(size=2)
            alpha = c._dual(a @ a.T, t)
            h = a.T @ alpha
            self.assertTrue((alpha >= -1.0e-10).all())
            self.assertTrue((a @ h >= t - 1.0e-9).all())
            np.testing.assert_allclose(alpha * (a @ h - t), 0.0, atol=1.0e-9)

    def test_majority_counts_abstentions(self):
        np.testing.assert_array_equal(
            c._consensus([[0.01, 0], [-0.01, 0], [0, 0.01]]), [0, 0]
        )
        np.testing.assert_allclose(
            c._consensus([[0.01, -0.01], [0.02, -0.01], [-0.05, 0.03]]), [0.015, -0.01]
        )

    def test_channel_gauge(self):
        rng = np.random.default_rng(47)
        w = rng.normal(size=(4, 8, 3, 3))
        j = rng.normal(size=(4, 8, 3, 3))
        s = rng.normal(size=(2, 8, 3, 3))
        factor = np.geomspace(0.001, 1000, 8)[None, :, None, None]
        for gamma in c.GAMMAS:
            for corr in [0.0, 0.5]:
                g = c._cov(w, j, s, gamma, corr)
                moved = c._cov(*[(v * factor)[:, ::-1] for v in (w, j, s)], gamma, corr)
                np.testing.assert_allclose(moved, g, rtol=1.0e-12, atol=1.0e-12)

    def test_cap_and_rejection(self):
        self.assertIsNone(c._decode("distance", np.array([-1.0, 1.0, 0.0, 1.0])))
        self.assertIsNone(c._decode("ssd", np.array([6.0, 0.0, 0.0, 0.0])))
        self.assertIsNone(c._decode("depthwise", np.array([np.inf, 0.0, 0.0, 0.0])))
        f = np.zeros(4)
        w = np.array([1.81, 0.0, 0.0, 0.0]).reshape(4, 1, 1, 1)
        np.testing.assert_allclose(
            c._proposal("ssd", f, w, np.zeros(1), np.ones((1, 1, 1, 1))), [-0.018, 0.0]
        )

    def test_relu_failure(self):
        # Scalar foreground z=-h requires h<0 at high confidence, impossible
        # immediately after ReLU. A weight-only unconstrained surrogate can fail.
        a = np.array([[-1.0]])
        g = a @ a.T
        h = a.T @ c._dual(g, np.array([2.0]))
        self.assertLess(h.item(), 0.0)
        self.assertLess(float((a @ np.maximum(0, h)).item()), 2.0)


if __name__ == "__main__":
    if "--audit" in sys.argv:
        audit()
    else:
        unittest.main()
