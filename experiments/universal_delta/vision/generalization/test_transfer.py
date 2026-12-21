import unittest

import numpy as np

from . import transfer


class TestDirections(unittest.TestCase):
    def test_fit(self):
        rng = np.random.default_rng(303)
        names = ["one", "two", "three", "four"]
        train = {m: rng.standard_normal((50, 12)) for m in names}
        query = {m: rng.standard_normal((64, 12)) for m in names}
        y = np.tile(np.arange(5), 10)
        models, audit = transfer.train(train, y, query, 5, networks=names)
        for m, d in models.items():
            self.assertNotIn(m, audit[m]["references"])
            self.assertEqual(set(d), set(transfer.ARMS))
            self.assertLess(audit[m]["max_fp32_difference"], 0.002)
            for t, v in audit[m]["correction"]["coefs"].items():
                self.assertLessEqual(np.linalg.norm(v, 1), 1.0 + 1.0e-9)
                self.assertEqual(d[t][0].shape, (12, 5))

    def test_true_direction(self):
        y = np.tile(np.arange(5), 10)
        goal = transfer.head.centered_targets(y, 5) * 2.5
        # Identical across folds and three clear complementary directions.
        d = np.stack([goal * 0.6, goal, goal * 0.7, goal * 0.4, goal * 0.5], axis=2)
        fit, log = transfer.mix(
            {"base": goal * 0, "steps": d}, y, (np.arange(len(y)) // 5) % 5, 5
        )
        self.assertEqual(log["joint"]["status"], "accepted")
        self.assertLess(
            np.linalg.norm(d @ fit["joint_multi"] - goal), np.linalg.norm(goal)
        )
