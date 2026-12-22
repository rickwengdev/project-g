"""Unit checks: probe agreement, statistics pooling, device agreement, curvature noise, KL, estimator identities."""

import numpy as np
import torch

from experiments.operator_routes.common import gpt2

from . import arms, report, wide
from . import forecast as fc


def gap(a, b):
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()
    return float((a - b).norm() / b.norm())


def main():
    ref = np.load(fc.REPORT / "reference_probe.npz")
    net = gpt2.load()
    ids, test = torch.tensor(ref["cal"]), torch.tensor(ref["test"])
    push = torch.tensor(ref["d"])
    prop = fc.Forecast(net)
    stats, inside = fc.sequence_statistics(net, ids), fc.sequence_statistics(net, test[:1])
    for name, s in (("prop", stats), ("prop_one", inside)):
        for i, dose in enumerate(ref["doses"]):
            g = gap(prop(fc.pool(s), dose * push, 6), ref[name][i])
            print(name, dose, "relative gap to the probe", g)
            assert g < 1e-3
    x = fc.entry(net, test, 6)
    doses = torch.tensor([0.05, 0.6])
    cpu = torch.stack([fc.steer(net, x, a * push[:2], 6) for a in doses])
    print("steered means against the probe", gap(cpu.mean(2), ref["shift"]))
    assert gap(cpu.mean(2), ref["shift"]) < 1e-3

    twin = fc.sequence_statistics(net, ids[[0, 1, 0, 1]])
    pair = fc.pool(fc.sequence_statistics(net, ids[:2]))
    assert gap(fc.pool(twin)["kappa"], pair["kappa"]) < 1e-6
    hook = fc.embed(net, ids[:4])
    pattern, z = fc.attention(net.h[0], hook)
    full = z.transpose(1, 2).flatten(2) @ net.h[0].attn_c_proj_w + net.h[0].attn_c_proj_b
    assert gap(full, net.h[0].attention(net.h[0].ln_1(hook))) < 1e-5
    acts = (net.h[0].ln_2(hook + full) @ net.h[0].mlp_c_fc_w + net.h[0].mlp_c_fc_b)[:, 1:].flatten(0, 1).double()
    assert gap(fc.pool(stats, slice(0, 4))["sd"][0], acts.std(0)) < 1e-5
    print("pooling and attention identities hold")

    zero = prop(fc.pool(stats), torch.zeros(1, 768), 3)
    assert float(zero.abs().max()) < 1e-9

    mps = gpt2.load().to("mps")
    y = fc.entry(mps, test.to("mps"), 6)
    h = 0.05
    plan = torch.cat([0.6 * push[:2], h * push[:2], -h * push[:2]])
    precise = gpt2.load().double()
    exact = fc.steer(precise, fc.entry(precise, test, 6), plan, 6)
    for name, made in (("cpu32", fc.steer(net, x, plan, 6)), ("mps32", fc.steer(mps, y, plan, 6))):
        made = made.double()
        bend = lambda t: t[2:4] + t[4:6]
        print(name, "against cpu64: dose .6", gap(made[:2], exact[:2]), "dose .05", gap(made[2:4], exact[2:4]),
              "curvature of one sequence", gap(bend(made), bend(exact)), "of the mean", gap(bend(made).mean(1), bend(exact).mean(1)))
        assert gap(made[:4], exact[:4]) < 1e-3
    last = fc.finish(net, x, 6)
    rows = last[torch.arange(8), 10 + torch.arange(8)]
    a, b = exact[0].mean(0).float(), exact[1].mean(0).float()
    judge = fc.NextToken(mps, rows)
    law = lambda v: (net.ln_f(rows + v) @ net.wte.T).double().log_softmax(-1)
    want = (law(a).exp() * (law(a) - law(b))).sum(-1).mean()
    print("KL direct", float(want), "fast", judge(a, torch.stack([b, a])).tolist())
    assert abs(float(judge(a, b[None])[0]) / float(want) - 1) < 1e-3

    cells = arms.Cells("dev", 6, net)
    made = cells.estimates(1, 4, 2, dict(forecast=1, linear=1, second=1, gain=1))
    named = dict(zip([a.split()[0] for a in arms.ARMS], made))
    for same, arm in (("S10", "S3"), ("S11", "S4"), ("X1", "S6"), ("X2", "S7")):
        assert gap(named[same], named[arm]) < 1e-12
    outside = [i for i in range(128) if not 16 <= i < 20]
    assert gap(cells.truth(1, 4, 2), cells.shift[:, 1, outside].mean(1)) < 1e-12
    outside = [i for i in range(128) if not 16 <= i < 24]
    assert gap(cells.truth(1, 4, 2, double=True), cells.shift[:, 1, outside].mean(1)) < 1e-12
    used = {k: [i for g in range(arms.GROUPS) for i in range(128)[cells.rows(k, g)]] for k in arms.SIZES}
    assert all(len(set(v)) == 8 * k for k, v in used.items())
    line, curve = cells.curves(*(torch.tensor(3 * h + 5 * h * h, dtype=torch.float64) for h in (0.05, -0.05)), 1)
    assert abs(float(line) - 3 * 0.6) < 1e-9 and abs(float(curve) - 5 * 0.36) < 1e-9
    assert report.verdict([0.8, 0.7, 0.9], 0.85) == "met" and report.verdict([0.9, 0.8, 0.95], 0.85) == "not_met"
    assert report.verdict([0.8, 0.6, 1.1], 0.85) == "undecided"
    a, b = 3.0, 5.0
    sides = [torch.tensor(a * h + b * h * h, dtype=torch.float64) for h in (wide.STEP, -wide.STEP)]
    for dose in (0.3, 0.6, 1.0):
        want = (a * dose + b * dose * wide.STEP, a * dose, a * dose + b * dose**2)
        assert np.allclose([float(v) for v in wide.expand(*sides, dose)], want)
    extra = wide.Wide("dev", 6, cells)
    one_sided, _, _, few, more = extra.estimates(0, 4, 2)
    assert gap(one_sided, extra.population[:, 0].mean(1)) < 1e-12, "at dose .3 the one-sided arm is the population mean"
    assert gap(few, extra.population[:, 0, :43].mean(1)) < 1e-12 and gap(more, extra.population[:, 0, :87].mean(1)) < 1e-12
    slope = (extra.population[:, 0] - extra.population[:, 3]).mean(1) / 0.6
    print("slope at step .3 against step .05", gap(slope, (cells.small[:, 0] - cells.small[:, 1]) / 0.1))
    noise = np.random.default_rng(1).normal(np.log(0.8), 0.1, (24, 8))
    middle, low, high = report.interval(noise)
    assert abs(middle / np.exp(noise.mean()) - 1) < 1e-12 and low < middle < high
    assert np.allclose(report.interval(np.full((24, 8), np.log(0.8))), 0.8)
    print("estimator identities, verdicts, intervals, disjoint groups and held-out truths hold")
    print("all checks passed")


if __name__ == "__main__":
    main()
