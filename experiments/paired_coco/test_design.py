import unittest

import numpy as np

from . import analysis as a
from . import protocol as p
from . import study


class TestDesign(unittest.TestCase):
    def test_reversal(self):
        x = np.array([[0.2, 0.2, 0.1, 0, 0.09], [0.1, -0.2, 0.1, 0.1, 0.12]])
        y = np.array([[-0.2, -0.2, -0.15, 0.4, -0.12], [-0.4, 0.2, 0.1, -0.1, -0.2]])
        f, m, r, g = a.decisions(x, y)
        self.assertEqual(f.sum(), 8)
        np.testing.assert_equal(r, [True, False, False, False, True])
        np.testing.assert_equal(g, [True, False, False, False, False])
        self.assertFalse(m[0, 4])

    def test_stop(self):
        within = p.read(p.PLAN)["within"]
        keys = [(k, "stock", k, "update") for k in within]
        d = np.zeros((2, len(keys), 3, 31))

        def scores():
            return a.compare(d, keys, 3.0)

        zero = scores()
        self.assertEqual(a.decide(zero, zero)["decision"], "stop_flip_methods")
        d[:, :3, 0] = 0.25
        d[:, :3, 1] = -0.37
        self.assertEqual(a.decide(scores(), zero)["decision"], "inconclusive")
        d[:, 5, 0] = -0.14
        d[:, 5, 1] = 0.22
        self.assertEqual(a.decide(scores(), zero)["decision"], "proceed")
        d[:, :, :, 1:] += np.linspace(-1.0, 1.0, 30)
        self.assertEqual(a.decide(scores(), zero)["decision"], "inconclusive")

    def test_schedule(self):
        study.predict.validate()
        self.assertEqual(len(set(p.COCO_IDS)), 80)
        self.assertEqual(len(set(map(p.family, p.read(p.PLAN)["within"]))), 4)
        x, y = study.draw("A", 18), study.draw("B", 18)
        np.testing.assert_array_equal(x, study.draw("A", 18))
        self.assertFalse(np.array_equal(x, y))
        self.assertFalse(x.flags.writeable)
