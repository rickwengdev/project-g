"""Synthetic and ONNX-weight-only tests for the cone-constrained projection."""

import hashlib
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
from scipy.optimize import minimize
from scipy.special import expit, logit

from . import conditional as ref
from . import cone as c
from .test_prior import transformed

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/adapt/cone"


def _status(kind, b, w, z, s, stats):
    # Evaluate all constraints, including ones short-circuited by abstention.
    j = ref._tangent(kind, b, w, None)
    counts = {"inactive": 0, "optimal": 0, "uncertified": 0, "infeasible": 0}
    stats["anchor_status"].append(counts)
    index = len(stats["anchor_status"]) - 1
    for gamma in c.ref.GAMMAS:
        d = np.sqrt((j * j).sum((0, 2, 3)) + gamma * (s * s).sum((0, 2, 3)))
        rows = np.divide(
            s,
            d[None, :, None, None],
            out=np.zeros_like(s),
            where=d[None, :, None, None] > 0,
        )
        scores = rows.reshape(len(s), len(d), -1)
        p = scores.shape[2]
        for eta in (0.0, 0.5) if p > 1 else (0.0,):
            precision = np.linalg.inv(np.eye(p) * (1 - eta) + eta * np.ones((p, p)))
            for target in c.ref.LEVELS:
                threshold = logit(target) - z
                result = c.solve(scores, threshold, eta)
                counts[result.status] += 1
                if result.status == "infeasible":
                    u = result.witness
                    if (
                        u.min() < 0
                        or float(u @ threshold) <= 0
                        or np.max(np.einsum("i,icp->cp", u, scores)) > 1.0e-12
                    ):
                        raise ValueError("Invalid Farkas certificate")
                    if len(z) == 1:
                        if not np.all(s <= 0):
                            raise ValueError("No monotone upper bound")
                        stats["impossible"][index] = {
                            "max_weight": float(s.max()),
                            "bias": float(z[0]),
                            "upper_bound": float(expit(z[0])),
                        }
                    continue
                if result.status == "inactive":
                    if np.any(threshold > 0):
                        raise ValueError("Bad inactive condition")
                    continue
                if result.status != "optimal":
                    raise ValueError("Unverified solution")
                h = result.h
                alpha = result.alpha
                raw = np.divide(
                    h, d[:, None], out=np.zeros_like(h), where=d[:, None] > 0
                )
                realized = z + (s * raw.reshape(s.shape[1:])).sum((1, 2, 3))
                conf = np.prod(expit(realized)) ** (0.5 if kind == "depthwise" else 1.0)
                dual = np.einsum("i,icp->cp", alpha, scores)
                derivative = h @ precision
                mu = derivative - dual
                # The dual objective at the stationary point is a'alpha minus half energy.
                gap = float(np.abs((derivative * h).sum() - threshold @ alpha))
                residual = {
                    "target_shortfall": max(0.0, float(target - conf)),
                    "negative_feature": max(0.0, float(-raw.min())),
                    "primal": max(0.0, float(np.max(logit(target) - realized))),
                    "dual": max(0.0, float(-mu.min()), float(-alpha.min())),
                    "score_complementarity": float(
                        np.max(np.abs((realized - logit(target)) * alpha))
                    ),
                    "feature_complementarity": float(np.max(np.abs(mu * h))),
                    "duality_gap": gap,
                }
                if max(residual.values()) > 1.0e-7:
                    raise ValueError(residual)
                for name, value in residual.items():
                    stats["max_residual"][name] = max(
                        value, stats["max_residual"].get(name, 0.0)
                    )


def audit():
    from experiments.l4.registry import FILES

    files = {**FILES, "yolo12l": ROOT / "data/adapt/yolo12l-face.onnx"}
    result = {}
    original = c._proposal
    for k, file in files.items():
        m = onnx.load(file, load_external_data=False)
        stats = {"anchor_status": [], "impossible": {}, "max_residual": {}}

        def wrapper(kind, b, w, z, s, record, stats=stats):
            _status(kind, b, w, z, s, stats)
            return original(kind, b, w, z, s, record)

        with patch.object(c, "_proposal", wrapper):
            t = c.estimate(k, m)
        previous = ref.estimate(k, m)
        if stats["anchor_status"]:
            mode = "nonnegative"
            expected = 3 if k == "yunet" else 6
            if len(stats["anchor_status"]) != expected:
                raise ValueError(k)
        else:
            mode = (
                "separate_head_abstention"
                if k.startswith(("yolo1", "yolo8"))
                else "unchanged_baseline"
            )
            np.testing.assert_array_equal(t, previous)
        if (
            not np.isfinite(t).all()
            or t.shape != (3, 5)
            or np.any(t[:, 2:] != 0)
            or np.max(np.abs(t)) > 0.018
        ):
            raise ValueError("Invalid rule")
        if m.SerializeToString() != file.read_bytes():
            raise ValueError("Source was modified in memory")
        op = transformed(k, m)
        onnx.checker.check_model(m)
        other = c.estimate(k, m)
        err = float(np.max(np.abs(other - t)))
        if err > 1.0e-6 or np.any((other == 0) != (t == 0)):
            raise ValueError((k, err))
        stats.update(
            mode=mode,
            synthetic_change=op,
            max_abs_rule_delta=err,
            active_axes=int(np.count_nonzero(t)),
            previous_active_axes=int(np.count_nonzero(previous)),
            theta=t.tolist(),
        )
        result[k] = stats
    OUT.mkdir(exist_ok=True, parents=True)
    sha = lambda module: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    receipt = {
        "sha256": {"cone": sha(c), "conditional": sha(ref), "prior": sha(c.prior)},
        "rows": result,
    }
    (OUT / "audit.json").write_text(
        json.dumps(receipt, allow_nan=False, indent=2) + "\n"
    )
    print(
        "models",
        len(result),
        "relu",
        sum(bool(r["anchor_status"]) for r in result.values()),
    )
    print("max estimate error", max(r["max_abs_rule_delta"] for r in result.values()))
    for field in ("optimal", "infeasible", "inactive", "uncertified"):
        print(field, sum(a[field] for m in result.values() for a in m["anchor_status"]))
    for k in {name for r in result.values() for name in r["max_residual"]}:
        print(k, max(m["max_residual"].get(k, 0.0) for m in result.values()))
    print({k: v["impossible"] for k, v in result.items() if v["impossible"]})


class ConeChecks(unittest.TestCase):
    def test_clipping_is_not_projection(self):
        # For an anti-aligned second coefficient and correlated features,
        # clipping the unconstrained solution gives zero instead of h=(1,0).
        scores = np.array([[[1.0, -2.0]]])
        a = np.array([1.0])
        cov = np.array([[1.0, 0.5], [0.5, 1.0]])
        s = scores.ravel()
        clipped = (cov @ s) / (s @ cov @ s)
        self.assertLess(s @ clipped.clip(0), 1)
        result = c.solve(scores, a, 0.5)
        self.assertEqual(result.status, "optimal")
        np.testing.assert_allclose(result.h, [[1.0, 0.0]], atol=1.0e-12)
        np.testing.assert_allclose(result.alpha, [4.0 / 3.0], atol=1.0e-12)

    def test_nonnegative_one_constraint(self):
        result = c.solve(np.array([[[2.0, -1.0, 1.0]]]), np.array([5.0]), 0.0)
        np.testing.assert_allclose(result.h, [[2.0, 0.0, 1.0]])
        self.assertEqual(c.solve(np.zeros((1, 2, 1)), [-1], 0.5).status, "inactive")

    def test_infeasible_both_individually_reachable(self):
        scores = np.array([[[1.0, -1.0]], [[-1.0, 1.0]]])
        a = np.array([1.0, 1.0])
        result = c.solve(scores, a, 0.5)
        self.assertEqual(result.status, "infeasible")
        u = result.witness
        np.testing.assert_array_less(0, u @ a)
        np.testing.assert_allclose(np.einsum("i,icp->cp", u, scores), 0)
        self.assertEqual(c.solve(-np.ones((1, 3, 3)), [1.0], 0.0).status, "infeasible")

    def test_singular_pair(self):
        scores = np.array([[[1.0, -1.0]], [[2.0, -2.0]]])
        result = c.solve(scores, [2.0, 5.0], 0.5)
        self.assertEqual(result.status, "optimal")
        np.testing.assert_allclose(result.h, [[2.5, 0.0]])
        # A partly negative requirement can still be a binding constraint.
        scores = np.array([[[1.0, 1.0]], [[-2.0, 0.0]]])
        result = c.solve(scores, [2.0, -0.5], 0.0)
        np.testing.assert_allclose(result.h, [[0.25, 1.75]])
        self.assertEqual(result.status, "optimal")

    def test_spatial_stationarity(self):
        rng = np.random.default_rng(123)
        y = rng.normal(size=(100, 9))
        for eta in (0.0, 0.25, 0.5, 0.8):
            x = c._response(y, eta)
            g = x @ np.linalg.inv((1.0 - eta) * np.eye(9) + eta * np.ones((9, 9))) - y
            self.assertGreaterEqual(float(x.min()), 0)
            self.assertGreaterEqual(float(g.min()), -1.0e-10)
            np.testing.assert_allclose(x * g, 0, atol=1.0e-10)

    def test_independent_optimizer(self):
        rng = np.random.default_rng(501)
        tested = 0
        for eta in (0.0, 0.5):
            precision = np.kron(
                np.eye(2),
                np.linalg.inv((1.0 - eta) * np.eye(3) + eta * np.ones((3, 3))),
            )
            for _ in range(50):
                s = rng.normal(size=(2, 6))
                a = rng.uniform(-0.6, 1.7, 2)
                result = c.solve(s.reshape(2, 2, 3), a, eta)
                if result.status == "infeasible":
                    cert = result.witness
                    self.assertGreater(float(cert @ a), 0)
                    self.assertLessEqual(float((cert @ s).max()), 1.0e-10)
                    continue
                self.assertIn(result.status, ["optimal", "inactive"])
                alt = minimize(
                    lambda x, p=precision: 0.5 * x @ p @ x,
                    np.zeros(6),
                    jac=lambda x, p=precision: p @ x,
                    method="SLSQP",
                    bounds=[(0, None)] * 6,
                    constraints={
                        "type": "ineq",
                        "fun": lambda x, t=s, b=a: t @ x - b,
                        "jac": lambda x, t=s: t,
                    },
                    options={"ftol": 1.0e-12, "maxiter": 1000},
                )
                self.assertTrue(alt.success)
                np.testing.assert_allclose(
                    result.h.ravel(), alt.x, rtol=1.0e-5, atol=2.0e-6
                )
                tested += 1
        self.assertGreater(tested, 80)

    def test_unknown_relu_abstains(self):
        # Do not read or infer a detector to test the ReLU guard.
        from types import SimpleNamespace as NS

        graph = NS(
            node=[NS(input=["x"], output=["y"], op_type="Sigmoid")] * 277,
            initializer=[],
        )
        np.testing.assert_array_equal(
            c.estimate("yunet", NS(graph=graph)), np.zeros((3, 5))
        )
        np.testing.assert_array_equal(c.estimate("yolo12l", None), np.zeros((3, 5)))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            c.solve(np.ones((1, 1, 1)), [1], 1.0)
        with self.assertRaises(ValueError):
            c.solve(np.ones((3, 1, 1)), [1, 1, 1], 0.5)


if __name__ == "__main__":
    if "--audit" in sys.argv:
        audit()
    else:
        unittest.main()
