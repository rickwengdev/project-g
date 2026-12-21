"""Independent synthetic controls for the geometry and robust step selection."""

import unittest
from copy import deepcopy
from itertools import product

import numpy as np

from .decide import CAP, THRESHOLD, corners, decide_axis, gain, worst, worst_root_check
from .structural import path_moment


def point(mu, channel_slack=0):
    mu = np.array(mu, dtype="d")
    return {
        "status": "ok",
        "center": mu.tolist(),
        "absolute_center": mu.tolist(),
        "channel_min": (mu - channel_slack).tolist(),
        "channel_max": (mu + channel_slack).tolist(),
    }


def hypothetical(score=0.0, local=0.0, box=0.0, origin=0.0, span=160.0):
    """A direct-distance head with a one-axis, analytic physical translation."""
    ref = 320.0 + origin
    return {
        "level": 0,
        "stride": 8,
        "anchor": 0,
        "unit": [8, 8],
        "reference": [ref, ref],
        "raw_box": (
            np.array([span / 2 - box, span / 2, span / 2 + box, span / 2]) / 8
        ).tolist(),
        "influence": [
            point([ref + score, ref]),
            point([ref + local, ref]),
            point([ref, ref]),
        ],
    }


def action(sample, mode="joint"):
    return decide_axis("m6n", [sample], [0], 0, mode, True)


class Risk(unittest.TestCase):
    def test_weight_dual(self):
        rng = np.random.default_rng(624)
        for n in range(1, 9):
            w = np.asarray(list(product((0.5, 2.0), repeat=n)))
            for _ in range(24):
                x = rng.standard_normal(n)
                g, _ = worst(x)
                self.assertAlmostEqual(g, float(((w @ x) / w.sum(1)).min()), places=13)
                self.assertTrue(worst_root_check(x, g))
                self.assertFalse(worst_root_check(x, g + 1e-3))

    def test_numeric_cancellation(self):
        # Direct subtraction of two squares in float64 loses precision here.
        for r in [1, 1e2, 1e5, 1e12]:
            args = ([-r, r], [-0.01, 0.004], [-0.003, 0.01])
            self.assertAlmostEqual(gain(*args) / r, corners(*args) / r, places=13)

    def test_interpolation(self):
        rng = np.random.default_rng(618)
        for _ in range(60):
            endpoints = np.sort(rng.uniform(-0.3, 0.3, (3, 2)), axis=1)
            lower = gain(*endpoints)
            e, d, s = rng.uniform(*endpoints.T, size=(100, 3)).T
            half = rng.uniform(-0.01, 0.01, 100)
            self.assertTrue(
                np.all(
                    e * e + half * half - (e + d) ** 2 - (half + s) ** 2
                    >= lower - 1e-14
                )
            )


class Controls(unittest.TestCase):
    def test_common_coordinate_change(self):
        original = action(hypothetical(score=2, local=2))
        for shift in [-120, -32, 8, 60]:
            self.assertEqual(
                action(hypothetical(score=2, local=2, origin=shift)), original
            )

    def test_response_shifts(self):
        for step in [-4, -2, -1.5, 1.5, 2, 4]:
            act = action(hypothetical(score=step, local=step))
            self.assertAlmostEqual(act["raw"], np.clip(step / 160, -CAP, CAP))
            self.assertGreater(act["step"] * step, 0)
            self.assertGreater(act["bound"], THRESHOLD)
            minus = action(hypothetical(box=-step))
            self.assertAlmostEqual(minus["raw"], act["raw"])
            self.assertAlmostEqual(minus["step"], act["step"])

    def test_channel_ambiguity(self):
        item = hypothetical(score=2, local=2)
        item["influence"][0] = point([322, 320], 4)
        self.assertGreater(action(item)["step"], 0)
        self.assertEqual(action(item, "channels")["step"], 0)

    def test_one_sided_shift(self):
        for step in [-2, 2]:
            s = hypothetical(score=step)
            self.assertAlmostEqual(action(s, "score")["raw"], step / 160)
            self.assertAlmostEqual(action(s)["raw"], step / 320)
            self.assertEqual(action(s)["step"], 0)
            r = hypothetical(local=step)
            self.assertAlmostEqual(action(r, "regression")["raw"], step / 160)
            self.assertEqual(action(r)["step"], 0)

    def test_disagreement_and_origin(self):
        for item in [
            hypothetical(),
            hypothetical(score=4, local=-4),
            hypothetical(score=0.45, local=0.45),
        ]:
            self.assertEqual(action(item)["step"], 0)

    def test_tied_levels(self):
        x = hypothetical(score=3, local=3)
        y = hypothetical(score=-2, local=-2)
        y["level"] = 1
        d = decide_axis("m6n", [x, y], [0, 1], 0)
        self.assertGreater(d["raw"], 0)
        self.assertEqual(d["step"], 0)

    def test_degenerate(self):
        item = hypothetical(score=3, local=3)
        for role in (0, 1):
            q = deepcopy(item)
            q["influence"][role] = {"status": "zero_gradient"}
            self.assertEqual(action(q)["reason"], "incomplete_or_degenerate")
        self.assertEqual(action(hypothetical(span=0))["step"], 0)

    def test_physical_similarity(self):
        values = [
            action(hypothetical(score=s, local=s, span=80 * s))["raw"]
            for s in [1, 2, 3]
        ]
        np.testing.assert_allclose(values, 0.0125, atol=1e-12)


class Moment(unittest.TestCase):
    def test_exact_single_path(self):
        first = np.zeros((1, 1, 3, 3))
        first[0, 0, 1, 2] = 3
        second = np.zeros((1, 1, 3, 3))
        second[0, 0, 0, 1] = -6
        self.assertIsNone(path_moment([(first * 0, 1)]))
        np.testing.assert_allclose(path_moment([(first, 1), (second, 1)]), [1, -1])

    def test_hidden_rescaling(self):
        rng = np.random.default_rng(592)
        x = rng.normal(size=(1, 5, 3, 3))
        y = rng.normal(size=(5, 4, 3, 3))
        original = path_moment([(x, 1), (y, 1)])
        s = rng.uniform(0.1, 10, 5)
        idx = rng.permutation(5)
        shifted = path_moment(
            [
                ((x / s[None, :, None, None])[:, idx], 1),
                ((y * s[:, None, None, None])[idx], 1),
            ]
        )
        np.testing.assert_allclose(shifted, original, atol=1e-13)

    def test_full_input_counterexample(self):
        # Every position belongs to the input. Neither vector is a chosen
        # penultimate feature, and both remain in a bounded intensity range.
        s = np.array([1.0, 2.0, 1.0])
        g = np.array([-1.0, 0.0, 1.0])
        shift = action(hypothetical(score=2, local=2))["step"]
        x = np.array([-0.1, 0, 0.1])
        y = -x
        self.assertEqual(s @ x, s @ y)
        self.assertGreater(shift, 0)
        b = np.array([g @ x, g @ y]) - 2 / 160
        delta = b**2 - (b + shift) ** 2
        self.assertTrue(delta.min() < 0 < delta.max())
        # Both sensitivities have exactly the same center of squared mass.
        self.assertEqual((s * s) @ np.arange(-1, 2), 0)
        self.assertEqual((g * g) @ np.arange(-1, 2), 0)


if __name__ == "__main__":
    unittest.main()
