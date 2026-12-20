import unittest

import torch

from .fused import FusedMixer
from .operator import CrossValidatedMixer, fit_gate, layout, mix, predictions, simplex


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(65)
        torch.set_num_threads(1)

    def test_exact_minimum(self):
        # For a convex objective it suffices to test all three extreme directions.
        v = torch.randn(5000, 2, 2, dtype=torch.double)
        gram = v @ v.mT + 0.001 * torch.eye(2, dtype=torch.double)
        rhs = torch.randn(5000, 2, dtype=torch.double)
        w = simplex(gram[:, 0, 0], gram[:, 0, 1], gram[:, 1, 1], rhs[:, 0], rhs[:, 1])
        grad = torch.einsum("bij,bj->bi", gram, w) - rhs
        vertices = rhs.new_tensor([[0, 0], [1, 0], [0, 1]])
        slack = ((vertices[None] - w[:, None]) * grad[:, None]).sum(-1)
        self.assertGreaterEqual(slack.min().item(), -1e-10)
        self.assertTrue((w >= 0).all() and (w.sum(-1) <= 1 + 1e-12).all())

    def test_heldout_values_excluded(self):
        k = torch.randn(1, 4, 2, 4, 1, 1, dtype=torch.double)
        v = torch.randn(1, 4, 2, 4, 1, 3, dtype=torch.double)
        mask = torch.ones(1, 4, 2, 4, dtype=torch.bool)
        _, adj = layout((32,), 8)
        base, w = mix(k, v, adj, mask)
        v[:, 1, 0] += 20
        changed, b = mix(k, v, adj, mask)
        torch.testing.assert_close(base[:, 1, 0], changed[:, 1, 0], atol=1e-10, rtol=1e-9)
        torch.testing.assert_close(w[:, 1, 0], b[:, 1, 0], atol=1e-10, rtol=1e-9)
        self.assertGreater((base - changed).abs().max().item(), 1e-3)

    def test_affine_fit_vs_explicit_solve(self):
        k = torch.randn(1, 4, 2, 4, 1, 1, dtype=torch.double)
        v = torch.randn(1, 4, 2, 4, 1, 3, dtype=torch.double)
        mask = torch.ones(1, 4, 2, 4, dtype=torch.bool)
        _, adj = layout((32,), 8)
        near, far, _ = predictions(k, v, adj, mask, 0.1)
        for result, blocks in [(near, [0, 2]), (far, [3])]:
            keys = k[0, blocks].reshape(-1, 1)
            design = torch.cat((torch.ones_like(keys), keys), 1)
            target = v[0, blocks].reshape(-1, 3)
            gram = design.T @ design
            gram[1, 1] += 0.1 * len(design)
            weights = torch.linalg.solve(gram, design.T @ target)
            pred = weights[0] + k[0, 1] * weights[1]
            torch.testing.assert_close(result[0, 1], pred)

    def test_constant_missing_and_abstention(self):
        m = CrossValidatedMixer(8, (32,), 8, heads=2)
        x = torch.zeros(2, 32, 8)
        valid = torch.zeros(2, 32, dtype=torch.bool)
        valid[1, :8] = True
        x[~valid] = float("nan")
        x[1, :8] = 1
        self.assertTrue((m(x, valid) == 0).all())
        p = torch.ones(1, 1, 2, 4, 1, 4)
        self.assertEqual(fit_gate(p, p, -p).abs().max().item(), 0)

    def test_witness_bound_is_not_target_bound(self):
        near = torch.ones(1, 1, 2, 1, 1, 1, dtype=torch.double)
        far = torch.zeros_like(near)
        values = near.clone()
        values[:, :, 0] = -1
        weights = fit_gate(near, far, values)
        c = weights[0, 0, 1, 0, 0].item()
        self.assertAlmostEqual(c, 0.98 / (1 + 0.075 * 2.000001))
        self.assertLess((1 - c) ** 2, 1.0)
        self.assertGreater((-1 - c) ** 2, 3.4)

    def test_backward(self):
        m = CrossValidatedMixer(2, (12,), 4, heads=1).double()
        x = torch.randn(2, 12, 2, dtype=torch.double, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(m, x, fast_mode=True))
        m(x).square().sum().backward()
        for p in m.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.norm(), 0)

    def test_native_mask_layout_and_precision(self):
        with torch.inference_mode():
            for shape, side in [((32,), 8), ((8, 8), 4), ((12, 16), 4), ((2048,), 16)]:
                m = CrossValidatedMixer(24, shape, side, heads=3)
                impl = FusedMixer(m)
                x = torch.randn(3, *shape, 24)
                valid = torch.rand(x.shape[:-1]) > 0.25
                valid[0] = False
                x[~valid] = float("nan")
                a, b = impl(x, valid), m(x, valid)
                torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-4)
                self.assertEqual(a[~valid].abs().max().item(), 0)
                torch.testing.assert_close(
                    impl(torch.ones_like(x)), m(torch.ones_like(x)), atol=2e-5, rtol=2e-4
                )

    def test_all_routes_and_weight_equivalence(self):
        with torch.inference_mode():
            for mode in ("cross", "equal", "self"):
                m = CrossValidatedMixer(24, (500,), 10, 3, mode)
                native = FusedMixer(m)
                x = torch.randn(5, 500, 24)
                mask = torch.rand(5, 500) > 0.1
                p = m.kv(x).view(5, 500, 3, 9)
                raw = p.index_select(1, m.order).reshape(5, 50, 2, 5, 3, 9)
                valid = mask.index_select(1, m.order).reshape(5, 50, 2, 5)
                _, gate = mix(raw[..., :1].tanh(), raw[..., 1:], m.adj, valid, mode)
                _, actual = native.compute(p[..., 0].tanh(), p[..., 1:], mask, True)
                torch.testing.assert_close(actual, gate, atol=2e-5, rtol=2e-4)
                torch.testing.assert_close(native(x, mask), m(x, mask), atol=2e-5, rtol=2e-4)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            layout((9,), 4)
        with self.assertRaises(ValueError):
            CrossValidatedMixer(13, (16,), 4)
        with self.assertRaises(RuntimeError):
            FusedMixer(CrossValidatedMixer(4, (16,), 4))(torch.zeros(1, 16, 4))


if __name__ == "__main__":
    unittest.main()
