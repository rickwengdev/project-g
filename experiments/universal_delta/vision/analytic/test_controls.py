import unittest

import numpy as np

from . import controls as c


class TestEquation(unittest.TestCase):
    def test_against_stacked_least_squares(self):
        rng = np.random.default_rng(16)
        for width in (4, 12):
            for ridge in (0.0, 0.001):
                f = rng.normal(size=(16, width))
                scale = rng.uniform(0.5, 5, 16) * rng.choice([-1, 1], 16)
                offset = rng.normal(size=16)
                keep = np.arange(7)
                linear = c.udfc_map(f, scale, offset, keep, ridge=ridge)
                x = f[keep] * scale[keep, None]
                for i in range(7, len(f)):
                    reg = np.sqrt(ridge * np.sum(x * x) / len(x))
                    design = np.vstack(
                        [
                            x.T,
                            0.1 * abs(scale[i]) * offset[keep][None, :],
                            reg * np.eye(len(keep)),
                        ]
                    )
                    y = np.r_[
                        f[i] * scale[i],
                        0.1 * abs(scale[i]) * offset[i],
                        np.zeros(len(keep)),
                    ]
                    ref = np.linalg.lstsq(design, y, rcond=1.0e-10)[0]
                    np.testing.assert_allclose(
                        linear[:, i - 7], ref, rtol=1.0e-7, atol=1.0e-8
                    )

    def test_compensation(self):
        rng = np.random.default_rng(44)
        for kind in ("relu", "gelu", "hardswish", "silu"):
            w, a = c.fit(
                rng.normal(size=(16, 8)),
                rng.normal(size=16),
                rng.normal(size=16),
                kind,
                1,
                rng.normal(size=(16, 12)),
            )
            self.assertEqual(len(w), 9)
            self.assertLessEqual(a["lower"], a["upper"] + 1.0e-8)
            self.assertEqual(w["analytic"][1].shape, (8, 12))
