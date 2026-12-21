import unittest

import numpy as np

from . import head, study


class Transfer(unittest.TestCase):
    def test_holdout(self):
        rng = np.random.default_rng(43521)
        names = list("ABCD")
        x = {k: rng.normal(size=(60, 10 + i)) for i, k in enumerate(names)}
        y = np.tile(np.arange(6), 10)
        q = {k: rng.normal(size=(142, 10 + i)) for i, k in enumerate(names)}
        model, audit = head.train_all(x, y, q, names, 6)
        for k in names:
            self.assertEqual(set(model[k]), set(study.ARMS))
            self.assertNotIn(k, audit[k]["reference"])
            for name, (w, b) in model[k].items():
                self.assertEqual(w.shape, (x[k].shape[1], 6))
                self.assertEqual(b.shape, (6,))
                self.assertLess(audit[k]["max_error"][name], 1.0e-4)
                np.testing.assert_allclose(w.sum(1), 0, atol=1.0e-6)
                if name.startswith("guard"):
                    self.assertTrue(0 <= audit[k]["proof"][name]["alpha"] <= 1.0)
        self.assertTrue(
            all(
                v["proof"]["status"] in ("accepted", "no_supported_gain", "uncertified")
                for v in audit.values()
            )
        )

    def test_task_gate(self):
        labels = np.tile([0, 1], 10)
        f = np.arange(20) % 5
        target = head.centered_targets(labels, 2) * 2.0
        for sign in (-1, 0, 1):
            a, _ = head.scalars(labels, np.zeros_like(target), target * sign, f, 2)
            self.assertAlmostEqual(a, float(sign == 1), places=8)

    def test_null(self):
        ref = {
            k: {m: np.array([1, 0, 0, 1], bool) for m in study.MEMBERS} for k in "abcd"
        }
        vals = study.intervals(ref, 122)
        self.assertEqual(vals["guard_hull_minus_base"]["lower6"], 0.0)
