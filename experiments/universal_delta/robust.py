"""An independently frozen comparison for subset-constrained operator recovery."""

from __future__ import annotations

import gc
import sys
from time import perf_counter

import numpy as np
import torch

from . import bench, recover, solver, subsets, trust, unseen
from . import projection as proj
from .common import DATA, HERE, OUT, digest, read, save

STORE = DATA / "subset_recovery"
LOCK = OUT / "subset_lock.json"
PLAN = HERE / "robust_plan.json"
BUDGET = 0.05
KEEP = 0.85
ARMS = (
    "original",
    "naive",
    "ols",
    "mean",
    "joint",
    "radial",
    "bounded_mean",
    "bounded",
    "buffer",
    "subset_radial",
    "subset_mean",
    "subset_joint",
)
PRIMARY = (
    ("subset_joint", "ols", "accuracy", 1),
    ("subset_joint", "bounded", "violation", -1),
    ("subset_joint", "subset_radial", "logit", -1),
    ("subset_joint", "subset_mean", "worst_logit", -1),
)


def files():
    parts = [
        PLAN,
        unseen.MANIFEST,
        *[
            HERE / (x + ".py")
            for x in (
                "robust",
                "subsets",
                "trust",
                "solver",
                "unseen",
                "fetch_series",
                "projection",
                "recover",
                "bench",
                "compress",
                "robust_report",
            )
        ],
        HERE.parent / "cvrm/train.py",
        HERE.parent / "cvrm/operator.py",
    ]
    return {str(x.relative_to(HERE.parents[1])): digest(x) for x in parts}


def seal():
    if (
        LOCK.exists()
        or STORE.exists()
        or set(read(unseen.MANIFEST)) != set(unseen.NAMES)
    ):
        raise FileExistsError("Unexpected trial files, sources or prior lock")
    save(
        LOCK,
        {
            "files": files(),
            "arms": ARMS,
            "primary": PRIMARY,
            "networks": bench.NETWORKS,
            "layers": bench.LAYERS,
            "seeds": read(PLAN)["seeds"],
            "budget": BUDGET,
            "keep": KEEP,
            "torch": str(torch.__version__),
            "numpy": str(np.__version__),
        },
        once=True,
    )


@torch.no_grad()
def weights(net, layer, inputs, seed):
    w = bench.matrix(bench.projection(net, layer)).astype("d")
    data = [proj.prefix(net, layer, x) for x in inputs]
    idx = bench.compress.choose(
        data[0][1].flatten(0, 1).numpy(),
        w,
        12 if layer == "ff" else 8,
        8 if layer == "mixer" and net.kind == "attention" else 1,
    )
    dropped = np.setdiff1d(np.arange(len(w)), idx)
    feats = [x.double().numpy() for _, x in data]
    xs = [a[:, :, idx] for a in feats]
    lost = [a[:, :, dropped] @ w[dropped] for a in feats]
    Z = np.concatenate(xs).reshape(-1, len(idx))
    R = np.concatenate(lost).reshape(-1, w.shape[1])
    base = w[idx] + np.linalg.lstsq(Z, R, rcond=1.0e-8)[0]
    cast = base.astype("f").astype("d")
    basis = np.linalg.eigh(Z.T @ Z)[1][:, -4:].copy()
    u = torch.from_numpy(basis.astype("f"))
    residuals = [r - a @ (cast - w[idx]) for a, r in zip(xs, lost, strict=True)]
    n = len(inputs[0])
    order = np.random.default_rng(seed + 1926).permutation(n)
    fit, check = np.split(order, [n * 2 // 3])
    J, targets, witness = [], [], []
    for skip, x in data:
        target = proj.center(
            proj.suffix(
                net,
                layer,
                proj.middle(net, layer, skip, x, torch.from_numpy(w.astype("f"))),
            )
        )
        thin = x[:, :, idx]
        point = proj.middle(net, layer, skip, thin, torch.from_numpy(base.astype("f")))
        J.append(proj.jacobian(net, layer, point[fit], thin[fit] @ u))
        targets.append(
            (target - proj.center(proj.suffix(net, layer, point)))[fit]
            .flatten()
            .double()
            .numpy()
        )
        witness.append((skip[check], thin[check], target[check]))
    h, g = solver.moments(J, targets, damping=0.01, relative=True)
    avg_h, avg_g = h.mean(0, keepdims=True), g.mean(0, keepdims=True)
    groups = [
        subsets.Domain.data(x @ basis, r, keep=KEEP, budget=BUDGET)
        for x, r in zip(xs, residuals, strict=True)
    ]
    exact = [
        subsets.Domain.data(x, r, keep=KEEP, budget=BUDGET)
        for x, r in zip(xs, residuals, strict=True)
    ]
    L, A, _ = map(
        np.asarray, zip(*(d.constraint(slice(None)) for d in groups), strict=True)
    )
    raw = solver.solve(h, g)
    cap = trust.radius(raw.delta, L, A, np.full(len(A), BUDGET))
    cap_all = min(d.radius(raw.delta) for d in groups)
    mean = trust.solve(avg_h, avg_g, L, A, BUDGET)
    bounded = trust.solve(h, g, L, A, BUDGET)
    buffer = trust.solve(h, g, L, A, 0.03)
    robust, report = subsets.solve(h, g, groups)
    pooled, report2 = subsets.solve(avg_h, avg_g, groups)
    proposals = {
        "mean": solver.reference(h, g),
        "joint": raw.delta,
        "radial": raw.delta * cap,
        "bounded_mean": mean.delta,
        "bounded": bounded.delta,
        "buffer": buffer.delta,
        "subset_radial": raw.delta * cap_all,
        "subset_mean": pooled,
        "subset_joint": robust,
    }
    audit = {
        "keep": idx.tolist(),
        "size": n,
        "protected": groups[0].size,
        "subset_joint": report,
        "subset_mean": report2,
        "bounded": bounded.audit(),
        "bounded_mean": mean.audit(),
        "arms": {},
    }
    out = {"naive": w[idx], "ols": base}

    def costs(d):
        return [float(a.increments(d).sum() / a.error.sum()) for a in exact]

    for name, d in proposals.items():
        direction = proj.clip(basis @ d.reshape(4, -1), base) * 0.9999
        limit = 0.03 if name == "buffer" else BUDGET
        subset = name.startswith("subset")

        def feasible(weight, limit=limit, subset=subset):
            change = weight.astype("f").astype("d") - cast
            if subset:
                return max(c.surplus(change) for c in exact) <= 1.0e-12
            return max(costs(change)) <= limit + 1.0e-10

        constrained = name not in ("mean", "joint")
        value, receipt = recover.gate(
            net, layer, witness, base, direction, feasible if constrained else None
        )
        change = value.astype("f").astype("d") - cast
        if constrained and not feasible(value):
            raise ArithmeticError("Invalid deployed update")
        audit["arms"][name] = dict(
            **receipt,
            layer_cost=costs(change),
            worst_surplus=max(c.surplus(change) for c in exact),
        )
        out[name] = value
    return idx, {k: torch.from_numpy(v.astype("f")) for k, v in out.items()}, audit


@torch.no_grad()
def measure(net, layer, xt, y, keep, mats, seed):
    small = bench.narrow(net, layer, keep)
    original = torch.from_numpy(bench.matrix(bench.projection(net, layer)))
    report = {}
    peak = 0.0
    stress = (
        1.25 * xt
        - 0.15
        + 0.3
        * torch.randn(xt.shape, generator=torch.Generator().manual_seed(seed + 7129))
    )
    cases = (*bench.scenarios(xt, seed + 909), stress)
    for condition, x in zip((*bench.MODES, "stress"), cases, strict=True):
        stats = {k: np.zeros(4) for k in ARMS}
        for i, part in enumerate(x.split(64)):
            skip, features = proj.prefix(net, layer, part)
            full = proj.middle(net, layer, skip, features, original)
            out = proj.suffix(net, layer, full)
            source = out.argmax(1)
            truth = y[i * 64 : i * 64 + len(part)]
            stats["original"][:2] += np.array([int((source == truth).sum()), len(part)])
            if not i:
                torch.testing.assert_close(out, net(part), rtol=1.0e-4, atol=3.0e-4)
            thin = features[:, :, keep]
            for a, w in mats.items():
                z = proj.middle(net, layer, skip, thin, w)
                logits = proj.suffix(net, layer, z)
                if not i:
                    bench.put(small, layer, w.numpy())
                    physical = small(part)
                    peak = max(peak, float((physical - logits).abs().max()))
                    torch.testing.assert_close(
                        physical, logits, rtol=1.0e-4, atol=3.0e-4
                    )
                labels = logits.argmax(1)
                stats[a] += np.array(
                    [
                        int((labels == truth).sum()),
                        int((labels == source).sum()),
                        float((z - full).double().square().sum()),
                        float(proj.center(logits - out).double().square().sum()),
                    ]
                )
        report[condition] = {
            k: {
                "accuracy": 100 * t[0] / len(x),
                "agreement": 100 * t[1] / len(x),
                "layer_sse": t[2],
                "logit_sse": t[3],
            }
            for k, t in stats.items()
        }
    return {
        "views": report,
        "mac": [bench.mac(m, xt.shape[1:-1]) for m in (net, small)],
        "params": [bench.parameter_count(m) for m in (net, small)],
        "peak": peak,
    }


def trial(k, b, s):
    file = STORE / f"{k}_{b}_{s}.json"
    if file.exists():
        if read(file)["lock"] != digest(LOCK):
            raise ValueError("Cache mismatch")
        return
    t = perf_counter()
    src = unseen.ROOT / (k + ".npz")
    if digest(src) != read(unseen.MANIFEST)[k]["data"]:
        raise ValueError("Changed archive")
    with np.load(src, allow_pickle=False) as z:
        x, y = (torch.from_numpy(z[m]) for m in ("x", "y"))
        net = bench.train(k, s, b, x, y).requires_grad_(False)
        chosen = torch.randperm(
            len(x), generator=torch.Generator().manual_seed(s + 313)
        )[:128]
        inputs = bench.scenarios(x[chosen], s + 381)
        fixed = {layer: weights(net, layer, inputs, s) for layer in bench.LAYERS}
        xt, yt = (torch.from_numpy(z[m]) for m in ("xt", "yt"))
    records = {}
    for layer, (ids, params, log) in fixed.items():
        records[layer] = dict(**measure(net, layer, xt, yt, ids, params, s), fit=log)
    save(
        file,
        {"lock": digest(LOCK), "task": k, "network": b, "seed": s, "layers": records},
        once=True,
    )
    print(k, b, s, round(perf_counter() - t, 2), flush=True)
    gc.collect()


def smoke():
    for b in bench.NETWORKS:
        torch.manual_seed(713)
        x = torch.randn(31, 56, 5)
        y = torch.arange(len(x)) % 4
        model = bench.Backbone((56,), 5, 4, b, dim=24).eval().requires_grad_(False)
        for layer in bench.LAYERS:
            idx, m, e = weights(model, layer, bench.scenarios(x, 55), 23)
            v = measure(model, layer, x, y, idx, m, 23)
            assert set(v["views"]["clean"]) == set(ARMS)
            print(
                b,
                layer,
                v["peak"],
                e["subset_joint"]["gap"],
                e["arms"]["subset_joint"]["worst_surplus"],
            )


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal()
    elif sys.argv[1] == "smoke":
        smoke()
    else:
        config = read(LOCK)
        if config["files"] != files() or config["torch"] != str(torch.__version__):
            raise ValueError("Trial drift")
        part, parts = map(int, sys.argv[1:])
        for i, (k, s, b) in enumerate(
            (k, s, b)
            for k in unseen.NAMES
            for s in config["seeds"]
            for b in config["networks"]
        ):
            if (i + i // 2) % parts == part:
                trial(k, b, s)
