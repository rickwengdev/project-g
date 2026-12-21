"""Restore a deliberately altered nonlinear block using three reference responses."""

from copy import deepcopy

import torch
from torch import nn

if __package__:
    from .torch_delta import Linearization, Scenario
else:
    from torch_delta import Linearization, Scenario


def main():
    torch.set_num_threads(1)
    torch.manual_seed(831)
    teacher = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1), nn.GELU(), nn.Conv2d(8, 3, 1)
    ).eval()
    student = deepcopy(teacher)
    with torch.no_grad():
        student[0].weight.mul_(0.94)
        student[2].weight.add_(0.007)

    def pair(scale):
        x = torch.randn(12, 3, 12, 12) * scale
        return Scenario((x,), teacher(x).detach())

    fit = [pair(0.7), pair(1.0), pair(1.25)]
    witness = [pair(0.85), pair(1.1)]
    chart = Linearization(student, fit, ["0.weight", "2.weight"], rank=10)
    test = pair(1.05)

    @torch.no_grad()
    def error(net):
        return float((net(*test.args) - test.target).square().mean())

    before = error(student)
    print("Base", before)
    for method in ("mean", "joint"):
        result = chart.solve(method, witness=witness, max_relative=0.2)
        print(method, result.audit["status"], error(result.model))
        assert result.accepted and error(result.model) < before
        assert list(result.model.state_dict()) == list(student.state_dict())
    veto = chart.solve(witness=[Scenario(test.args, student(*test.args).detach())])
    assert not veto.accepted and error(veto.model) == before
    print("Deliberately conflicting check", veto.audit["status"])


if __name__ == "__main__":
    main()
