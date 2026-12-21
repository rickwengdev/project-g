import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.selective.public import catalog, pg_models

from . import layout, worker


class Coordinate(unittest.TestCase):
    def test_shift(self):
        p = np.array([[6.0, 2.0, 20.0, 12.0, 0.7]], "f")
        delta = np.array([1.5, -2.0, np.log(1.2), np.log(0.9)])
        r = layout.shift(p, 0.5, delta)
        np.testing.assert_allclose(r, [[7.0, -1.4, 24.0, 10.8, 0.7]], rtol=1.0e-6)
        np.testing.assert_allclose(p, [[6.0, 2.0, 20.0, 12.0, 0.7]])
        self.assertEqual(
            layout.geometry((0.5, 22, 0, 300, 320), {"offset": [1.5, -2]}),
            (0.5, 20.5, 2, 300, 320),
        )

    def test_assignment(self):
        with TemporaryDirectory() as tmp:
            cpp = Path(tmp) / "nms.cpp"
            cpp.write_bytes(catalog.scoring_files()["nms.cpp"])
            nms = pg_models.Suppression(cpp, Path(tmp))
        rng = np.random.default_rng(423)
        for n in [0, 1, 47, 48, 120, 800, 5102]:
            boxes = rng.uniform(0, 640, size=(n, 5)).astype("f")
            boxes[:, 2:4] *= 0.1
            boxes[:, 4] = rng.choice([0.1, 0.25, 0.76, 0.99], n)
            q = boxes.copy()
            if n > 1:
                q[1, :4] = q[0, :4]
            index, pred = worker.select([q], nms)
            self.assertTrue(np.array_equal(pred[0], q[index[0]]))
            self.assertTrue(np.array_equal(pred[0], nms(q)))
            self.assertLessEqual(len(pred[0]), 750)
