import unittest

import numpy as np

from . import report


class TestLabels(unittest.TestCase):
    def test_paired(self):
        rng = np.random.default_rng(12)
        scores = rng.random((4, 103, 6, 6))
        arms = (
            "original",
            "white_bound",
            "white_bound_mean",
            "white_radial",
            "ols",
            "plain_bound",
        )
        scores[:, :, 1, 0] = 1
        scores[:, :, 1, 3] = scores[:, :, 5, 3] * 0.8
        tests = report.matched(scores, arms, rng, draws=500)
        raw = [report.values(v, arms) for v in scores]
        for case in tests:
            expected = np.mean(
                [
                    a[case["metric"]][1] - a[case["metric"]][arms.index(case["second"])]
                    for a in raw
                ]
            )
            self.assertAlmostEqual(float(expected * case["sign"]), case["advantage"])
        for case in tests[:4]:
            self.assertTrue(case["passes"])


if __name__ == "__main__":
    unittest.main()
