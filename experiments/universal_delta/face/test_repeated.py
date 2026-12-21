import unittest

import numpy as np

from experiments.selective.reserve import statistics as st

from . import fewshot, repeats, score


class TestRepeatScore(unittest.TestCase):
    def test_reference(self):
        rng = np.random.default_rng(8420)
        panel = {}
        predictions = {}
        for n in range(12):
            boxes = rng.uniform(5.0, 100.0, (n, 4))
            mask = rng.random(n) > 0.25
            panel[n] = (boxes, mask)
            p = np.column_stack(
                [boxes + rng.normal(size=boxes.shape), np.ones(n) * 0.77]
            )
            q = np.vstack([p, p, rng.uniform(1.0, 100.0, (4, 5))])
            q[-4:, 4] = [0.65, 0.64, 0.38, 0.11]
            predictions[n] = q.astype("f")
        w = st.weights(len(panel), 592)[: repeats.BOOT + 1].astype("i")
        weights = np.stack([w, w])
        d = rng.uniform(-0.21, 0.21, size=(2, 4, 4))
        d[0, 0] = 0.0
        result = repeats.compute(repeats.kernel(), predictions, panel, weights, d)
        for i in range(2):
            for j in range(4):
                reference = {
                    k: fewshot.apply(p, {"delta": d[i, j]})
                    for k, p in predictions.items()
                }
                expected = score.distributions(reference, panel, w).T
                np.testing.assert_allclose(
                    result[i, j], expected, rtol=0.0, atol=1.0e-10
                )


if __name__ == "__main__":
    unittest.main()
