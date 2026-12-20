import copy
import unittest

import numpy as np
import torch

from .metal import MetalMixer
from .model import classifier
from .packed import Packed
from .verify_panel import contrast


def layer(shape, mode, width):
    m = classifier(shape, 1, 3, mode, width).eval().mixer
    if mode == "anchored":
        with torch.no_grad():
            m.raw.copy_(torch.tensor([-0.9, 0.2, 1.5]))
    return m


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(730)
        torch.set_num_threads(1)

    def test_anchor_and_gradient(self):
        net = classifier((32,), 1, 2, "anchored", 24)
        x = torch.randn(4, 32, 24)
        torch.testing.assert_close(net.mixer(x), net.mixer.source(x))
        net.mixer(x).square().mean().backward()
        self.assertTrue(net.mixer.raw.grad.isfinite().all())
        self.assertGreater(net.mixer.raw.grad.norm(), 0)
        with torch.no_grad():
            net.mixer.raw.fill_(20.0)
            net.mixer.source.mode = "cross"
            torch.testing.assert_close(net.mixer(x), net.mixer.source(x), atol=3.0e-6, rtol=1.0e-5)

    def test_packed(self):
        with torch.inference_mode():
            for shape in ((32,), (500,), (8, 8), (16, 24), (4096,)):
                for width in (12, 24, 48):
                    x = torch.randn(2, *shape, width)
                    for mode in ("equal", "cross", "anchored"):
                        m = layer(shape, mode, width)
                        mask = torch.rand(x.shape[:-1]) > 0.25
                        fused = Packed(m)
                        torch.testing.assert_close(fused(x), m(x), rtol=3e-4, atol=3e-5)
                        torch.testing.assert_close(fused(x, mask), m(x, mask))

    def test_input_rejection(self):
        p = Packed(layer((32,), "equal", 24))
        with self.assertRaises(RuntimeError):
            p(torch.zeros(1, 32, 24))
        with torch.inference_mode(), self.assertRaises(ValueError):
            p(torch.zeros(1, 31, 24))

    def test_statistics(self):
        r = contrast(np.array([1, 1, 1, 1, 1, 1, 0]))
        self.assertEqual(r["ties"], 1)
        self.assertAlmostEqual(r["sign_p"], 0.03125)
        self.assertEqual(contrast([0.0, 0.0])["sign_p"], 1.0)

    @unittest.skipUnless(torch.backends.mps.is_available(), "Metal not available")
    def test_metal(self):
        with torch.inference_mode():
            for shape in ((32,), (500,), (4096,)):
                for width in (12, 24, 48):
                    x = torch.randn(3, *shape, width)
                    for mode in ("equal", "cross", "anchored"):
                        m = layer(shape, mode, width)
                        fused = MetalMixer(copy.deepcopy(m).to("mps"))
                        torch.testing.assert_close(
                            fused(x.to("mps")).cpu(), m(x), rtol=1.0e-3, atol=1.0e-4
                        )


if __name__ == "__main__":
    unittest.main()
