"""Small deterministic synthetic regressions, runnable from a standalone folder."""

from __future__ import annotations

import argparse
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

if __package__:
    from .network import ConvSiLU, MultiSEAM, Network, native_outputs
    from .training_tools import make_ema, update_ema
else:
    from network import ConvSiLU, MultiSEAM, Network, native_outputs
    from training_tools import make_ema, update_ema

PLAN = Path(__file__).with_name("yv2.structure.gz")
if not PLAN.is_file():
    PLAN = Path("data/selective/retrain/yv2.structure.gz")


class NumericTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8741)
        torch.set_num_threads(1)

    def test_fold_nontrivial_bn(self):
        layer = ConvSiLU(8, 12, 3, 2, True).eval()
        with torch.no_grad():
            layer.bn.running_var.uniform_(0.01, 9)
            layer.bn.running_mean.normal_()
            layer.bn.weight.uniform_(-3, 3)
            layer.bn.bias.normal_()
        x = torch.rand(4, 8, 20, 22)
        w, b = layer.fused()
        got = nn.functional.silu(nn.functional.conv2d(x, w, b, stride=2, padding=1))
        torch.testing.assert_close(got, layer(x), rtol=1e-5, atol=3e-6)
        layer.bn.running_var[0] = -0.1
        with self.assertRaises(ValueError):
            layer.fused()

    def test_multiscale_gradient(self):
        layer = MultiSEAM(64).double().eval()
        with torch.no_grad():
            # Keep the ReLU away from zero at both points of the central difference.
            layer.fc[0].weight.fill_(0.025)
            layer.fc[2].weight.fill_(0.01)
        x = torch.rand(2, 64, 32, 32, dtype=torch.float64, requires_grad=True)
        v = torch.randn_like(x)
        u = torch.randn_like(x)

        def objective(z):
            return (layer(z) * u).mean()

        loss = objective(x)
        loss.backward()
        for branch in (layer.DCovN0, layer.DCovN1, layer.DCovN2):
            self.assertGreater(branch[0].weight.grad.abs().sum().item(), 0)
        exact = torch.sum(x.grad * v)
        h = 1e-5
        with torch.no_grad():
            finite = (objective(x + h * v) - objective(x - h * v)) / (2 * h)
            ratio = layer(x) / x
        torch.testing.assert_close(exact, finite, atol=1e-10, rtol=1e-6)
        self.assertGreaterEqual(ratio.min().item(), 1.0)
        self.assertLessEqual(ratio.max().item(), 2.719)
        self.assertGreater((ratio[0] - ratio[1]).abs().mean().item(), 0)

    def test_native_layout(self):
        values = [torch.zeros(2, 18, n, n, requires_grad=True) for n in (160, 80, 40)]
        decoded, *raw = native_outputs(values)
        self.assertEqual(tuple(decoded.shape), (2, 100800, 6))
        for i, (n, k, stride) in enumerate(
            [(160, 0, 4), (80, 76800, 8), (40, 96000, 16)]
        ):
            self.assertEqual(tuple(raw[i].shape), (2, 3, n, n, 6))
            self.assertEqual(decoded[1, k + n + 2, 0].item(), 2.5 * stride)
            self.assertEqual(decoded[1, k + n + 2, 1].item(), 1.5 * stride)
            self.assertEqual(decoded[1, k, 4].item(), 0.5)
        decoded.sum().backward()
        for v in values:
            self.assertEqual(v.grad.count_nonzero().item(), v.numel())
        with self.assertRaises(ValueError):
            native_outputs(values[:-1])

    def test_strict_shape_and_plan(self):
        with self.assertRaises(ValueError):
            Network(PLAN)
        net = Network(PLAN, clean=True)
        for shape in [(1, 3, 320, 320), (1, 640, 640, 3), (0, 3, 640, 640)]:
            with self.assertRaises(ValueError):
                net(torch.empty(shape))
        with self.assertRaises(ValueError):
            net.export(PLAN)
        with self.assertRaises(TypeError):
            Network(PLAN, clean="false")

    def test_alias_safe_ema(self):
        net = Network(PLAN, clean=True)
        ema = make_ema(net)
        with torch.no_grad():
            for key in set(net._aliases.values()):
                net.get_parameter(key).add_(1)
            net.model[1].bn.num_batches_tracked.add_(4)
        update_ema(ema, net, 0.75)
        for key in set(net._aliases.values()):
            torch.testing.assert_close(
                ema.get_parameter(key), net.get_parameter(key) - 0.75
            )
        self.assertEqual(ema.model[1].bn.num_batches_tracked.item(), 4)
        with self.assertRaises(ValueError):
            update_ema(net, net, 0.5)
        with self.assertRaises(ValueError):
            update_ema(ema, net, 2)

    def test_channels_last_and_alias_break(self):
        net = Network(PLAN, clean=True).eval()
        sample = torch.rand(1, 3, 640, 640)
        with torch.no_grad():
            saved = net(sample)
            net = net.to(memory_format=torch.channels_last)
            new = net(sample.to(memory_format=torch.channels_last))
        for a, b in zip(saved, new, strict=True):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=0.0001)
        net._audit_state()
        alias = next(iter(net._aliases))
        module, name = alias.rsplit(".", 1)
        setattr(
            net.get_submodule(module),
            name,
            nn.Parameter(net.get_parameter(alias).clone()),
        )
        with self.assertRaisesRegex(ValueError, "aliases"):
            net._audit_state()

    def test_reject_bad_export(self):
        net = Network(PLAN, clean=True)
        with torch.no_grad():
            net.model[34].m[0].bias[0] = torch.nan
        with tempfile.TemporaryDirectory(dir=PLAN.parent) as d:
            dest = Path(d) / "invalid.onnx"
            with self.assertRaises(ValueError):
                net.export(dest)
            self.assertFalse(dest.exists())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--plan", type=Path, default=PLAN)
    params, rest = parser.parse_known_args()
    PLAN = params.plan
    unittest.main(argv=[sys.argv[0], *rest])
