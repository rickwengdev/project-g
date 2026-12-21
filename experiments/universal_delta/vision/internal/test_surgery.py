import gc
import unittest

import torch

from . import surgery


class TestPhysical(unittest.TestCase):
    def test_all(self):
        from torchvision import models

        torch.manual_seed(39)
        torch.set_num_threads(2)
        inputs = torch.randn(2, 3, 224, 224)
        for k in surgery.NETS:
            with self.subTest(model=k), torch.no_grad():
                m = models.get_model(k, weights=None).eval().requires_grad_(False)
                if k == "vit_b_16":
                    m.heads.head.weight.normal_(0, 0.025)
                if k == "convnext_tiny":
                    m.features[-1][-1].layer_scale.fill_(0.06)
                if k == "mobilenet_v3_large":
                    # Untrained deep mobile blocks have vanishing activations.
                    # Make the test exercise an actual loss of features.
                    m.features[-1][1].bias.normal_(0, 0.1)
                w = surgery.weight(m, k)
                h, r = surgery.prefix(m, k, inputs)
                t = surgery.Tail(m, k).eval()
                logits, full = surgery.profile(m, inputs)
                projected = t(h @ w, r)
                torch.testing.assert_close(projected, logits, atol=0.0001, rtol=1.0e-4)
                take = torch.arange(w.size(0) // 2)
                thin = surgery.narrow(m, k, take, w[take])
                logits2, pruned = surgery.profile(thin, inputs)
                wanted = t(h[:, :, take] @ w[take], r)
                torch.testing.assert_close(wanted, logits2, atol=0.0001, rtol=1.0e-4)
                self.assertGreater(float((logits - logits2).abs().max()), 1.0e-6)
                self.assertLess(pruned["parameters"], full["parameters"])
                self.assertLess(pruned["mac"], full["mac"])
                print(
                    k, full, pruned, float((wanted - logits2).abs().max()), flush=True
                )
                if k == "vit_b_16":
                    with self.assertRaises(ValueError):
                        surgery.narrow(m, k, take + 1, w[take])
                del m, t, thin
                gc.collect()
