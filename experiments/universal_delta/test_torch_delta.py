import json
import unittest
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention

from . import torch_delta as td


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(6, 18, bias=False)
        self.project = nn.Linear(6, 4)

    def forward(self, x, r):
        q, k, v = self.qkv(x).reshape(len(x), -1, 3, 2, 3).permute(2, 0, 3, 1, 4)
        y = scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(x)
        return self.project(y + r), y


class TestDelta(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9017)
        torch.set_num_threads(1)

    def test_against_explicit_jacobian(self):
        m = nn.Linear(4, 2).double()
        x = torch.randn(14, 4, dtype=torch.double)
        y = m(x).detach() + torch.randn(14, 2, dtype=torch.double) * 0.06
        chart = td.Linearization(
            m,
            [td.Scenario((x,), y)],
            ["weight", "bias"],
            rank=10,
            relative=False,
            damping=1.0e-5,
            initial=torch.eye(10, dtype=torch.double),
        )
        J = torch.cat(
            (
                torch.einsum("ij,ab->iajb", x, torch.eye(2)).transpose(2, 3).flatten(2),
                torch.eye(2, dtype=x.dtype).expand(len(x), -1, -1),
            ),
            2,
        ).reshape(-1, 10)
        g = J.T @ (y - m(x)).detach().flatten() / y.numel()
        h = J.T @ J / y.numel()
        h += torch.eye(len(h), dtype=x.dtype) * h.trace() / len(h) * 1.0e-5
        np.testing.assert_allclose(chart.h[0], h.numpy(), atol=1.0e-13)
        np.testing.assert_allclose(chart.g[0], g.numpy(), atol=1.0e-13)
        out = chart.solve()
        d = torch.linalg.solve(h, g)
        self.assertTrue(out.accepted)
        torch.testing.assert_close(
            out.model.weight, m.weight + d[:8].reshape_as(m.weight)
        )
        torch.testing.assert_close(out.model.bias, m.bias + d[8:])

    def test_veto_and_source(self):
        m = nn.Linear(2, 1, bias=False)
        old = m.weight.detach().clone()
        x = torch.eye(2)
        case = td.Scenario((x,), m(x).detach() + 0.025)
        flip = td.Scenario((x,), m(x).detach() - 0.025)
        trial = td.Linearization(m, [case], "weight", rank=4)
        z = trial.solve(witness=[flip])
        self.assertEqual(z.audit["status"], "witness_veto")
        self.assertEqual(z.audit["step"], 0.0)
        self.assertTrue(torch.equal(z.model.weight, old))
        y = trial.solve(max_relative=0.01)
        self.assertTrue(y.accepted)
        self.assertLessEqual(y.audit["applied_l2"], 0.01 * float(old.norm()) + 1.0e-7)
        self.assertTrue(torch.equal(m.weight, old) and m.training)
        self.assertTrue(not z.model.training and m.weight.grad is None)
        self.assertFalse(td.repair(m, [case, flip], "weight").accepted)
        self.assertFalse(
            td.repair(m, [td.Scenario((x,), m(x).detach())], "weight").accepted
        )
        json.dumps(z.audit, allow_nan=False)

    def test_attention(self):
        net = Attention()
        alt = deepcopy(net)
        with torch.no_grad():
            alt.qkv.weight += torch.randn_like(alt.qkv.weight) * 0.015
        cases = []
        for _ in range(4):
            x = torch.randn(15, 6, 6)
            args = (x, x * 0.2)
            cases.append(td.Scenario(args, alt(*args)[0].detach()))
        space = td.Linearization(
            net, cases[:3], "qkv.weight", rank=10, select=lambda out: out[0]
        )
        for arm in ("joint", "mean"):
            out = space.solve(arm, witness=cases[3:])
            self.assertTrue(out.accepted)
            self.assertLess(
                out.audit["witness_candidate"][0], out.audit["witness_before"][0]
            )
            self.assertTrue(torch.equal(net.project.weight, out.model.project.weight))
            self.assertEqual(set(net.state_dict()), set(out.model.state_dict()))

    def test_conv(self):
        net = nn.Sequential(
            nn.Conv2d(2, 5, 3, padding=1), nn.GELU(), nn.Conv2d(5, 3, 1)
        ).eval()

        def case():
            a = torch.randn(8, 2, 8, 8)
            return td.Scenario((a,), net(a).detach() * 1.03)

        out = td.repair(
            net, [case(), case()], ["0.weight", "2.weight", "2.bias"], witness=[case()]
        )
        self.assertTrue(out.accepted)
        self.assertEqual(set(net.state_dict()), set(out.model.state_dict()))
        self.assertTrue(torch.equal(out.model[0].bias, net[0].bias))

    def test_validation(self):
        m = nn.Linear(3, 1)
        x = torch.eye(3)
        for target in [torch.zeros(3), torch.full((3, 1), float("nan"))]:
            with self.assertRaises(ValueError):
                td.repair(m, [td.Scenario((x,), target)], "weight")
        with self.assertRaises(ValueError):
            td.repair(m, [td.Scenario((x,), m(x))], ["weight", "weight"])
        with self.assertRaises(ValueError):
            td.repair(m, [], "weight")
