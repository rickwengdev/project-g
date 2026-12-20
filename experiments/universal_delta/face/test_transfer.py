"""Synthetic preflight. Does not access either held-out cohort."""

import unittest

import numpy as np

from ..common import read
from . import calibrate as cal
from . import external as ext
from . import fewshot, score


class MatchedTest(unittest.TestCase):
    def test_membership(self):
        e = read(cal.LOCK)["models"]
        self.assertEqual(set(e), set(cal.KEYS))
        self.assertNotIn("y5p", e)
        for v in e.values():
            self.assertNotIn(v["family"], [e[s]["family"] for s in v["refs"]])
            self.assertEqual(v["output"]["total_mac"], v["source"]["total_mac"])
            self.assertTrue(
                v["changes"] or v["output"]["sha256"] == v["source"]["sha256"]
            )
            self.assertLess(v["parity"]["max_box_px"], 0.02)
            p = np.array([[3.0, 4.0, 8.0, 7.0, 0.8], [7.0, 10.0, 2.0, 6.0, 0.6]], "f")
            for a in cal.ARMS[:-1]:
                y = cal.apply(v, a, p, (600, 300))
                np.testing.assert_array_equal(y[:, 4], p[:, 4])
                self.assertTrue(np.isfinite(y).all() and (y[:, 2:4] > 0).all())

    def test_known_shift(self):
        x = np.array(
            [[50.0, 10.0, 20.0, 24.0, 0.9], [130.0, 20.0, 20.0, 24.0, 0.8]], "f"
        )
        z = x[:, :4].copy()
        z[:, 0] += 3.0
        y = fewshot.offset(x, (z, np.ones(len(z), bool)))
        np.testing.assert_allclose(y[:, 0], 0.15)
        self.assertIsNone(fewshot.estimate([y]))
        d = fewshot.estimate([y, y])
        np.testing.assert_allclose(fewshot.apply(x, {"delta": d})[:, :4], z)
        self.assertEqual(fewshot.offset(x, (z, np.zeros(2, bool))).shape, (0, 4))

    def test_summary(self):
        keys = list(cal.KEYS)
        e = read(cal.LOCK)["models"]
        items = {
            k: {"base": {"ap": [50.0, 60.0]}, "folded": {"ap": [51.0, 62.0]}}
            for k in keys
        }
        draws = {
            k: {m: np.tile(np.array(v["ap"])[:, None], (1, 4001)) for m, v in d.items()}
            for k, d in items.items()
        }
        p, _ = score.summary(
            items,
            draws,
            {k: v["family"] for k, v in e.items()},
            ("base", "folded"),
            [("folded", "base")],
            "afw",
        )
        self.assertEqual(p["comparisons"]["folded-base"]["AP75"]["wins"], 26)
        self.assertAlmostEqual(p["comparisons"]["folded-base"]["AP75"]["lower8"], 2.0)
        self.assertEqual(set(ext.ORDER) - set(keys), {"high", "tiny"})

    def test_rank_mismatch(self):
        x = {"a": np.array([[0, 0, 4, 4, 0.2], [0, 0, 6, 6, 0.8]])}
        with self.assertRaises(ValueError):
            score.validate_predictions(x, {"a": None})


if __name__ == "__main__":
    unittest.main()
