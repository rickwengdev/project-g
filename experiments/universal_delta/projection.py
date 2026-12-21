"""Task-aware correction restricted to a small subspace of existing weights.

Different inputs create distinct Jacobians. The operator shape and test
execution path are the same for ordinary least squares and all corrections.
"""

from __future__ import annotations

import gc
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import bench, solver
from .common import DATA, HERE, OUT, digest, read, save

STORE = DATA / "projection"
PLAN = HERE / "projection.json"
LOCK = OUT / "projection_lock.json"
INVENTORY = OUT / "new_series.json"
SCENARIOS = bench.MODES
METHODS = (
    "original",
    "naive",
    "ols",
    "mean",
    "joint",
    "mean_light",
    "joint_light",
    "task_mean",
    "task_joint",
    "gated",
)
COST_LIMIT = 0.20


def source():
    return {
        k.name: digest(k)
        for k in [
            PLAN,
            INVENTORY,
            HERE / "projection.py",
            HERE / "bench.py",
            HERE / "solver.py",
            HERE / "compress.py",
            HERE / "projection_report.py",
            HERE.parent / "cvrm/train.py",
            HERE.parent / "cvrm/operator.py",
        ]
    }


def seal():
    inv = read(INVENTORY)
    if len(inv) != 20 or set(inv) & set(bench.UCR):
        raise ValueError("Unexpected tasks")
    assert not STORE.exists()
    for k, v in inv.items():
        if digest(DATA / "new_series" / (k + ".npz")) != v["sha256"]:
            raise ValueError(k)
    save(
        LOCK,
        {
            "files": source(),
            "conditions": SCENARIOS,
            "arms": METHODS,
            "keys": list(inv),
            "networks": bench.NETWORKS,
            "seeds": read(PLAN)["seeds"],
            "layers": bench.LAYERS,
            "torch": str(torch.__version__),
            "numpy": np.__version__,
        },
        once=True,
    )


def row(batch):
    return batch.reshape(len(batch), -1, batch.shape[-1])


@torch.no_grad()
def prefix(net, layer, x):
    y = net.stem(x.movedim(-1, 1)).movedim(1, -1)
    u = net.norm(y)
    if net.kind == "attention":
        q, k, v = (
            net.qkv(u)
            .reshape(len(y), -1, 3, net.heads, y.size(-1) // net.heads)
            .permute(2, 0, 3, 1, 4)
        )
        t = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(y)
    else:
        t = net.local[0](u.movedim(-1, 1)).movedim(1, -1)
    if layer == "mixer":
        return y, t
    a = (
        net.proj(t)
        if net.kind == "attention"
        else net.local[1](t.movedim(-1, 1)).movedim(1, -1)
    )
    y = y + a
    return y, net.ff[:3](y)


def suffix(net, layer, values):
    if layer == "mixer":
        values = values + net.ff(values)
    pool = F.adaptive_avg_pool1d(values.transpose(1, 2), 4)
    return net.readout(torch.cat((pool.flatten(1), values.amax(1)), 1))


def middle(net, layer, skip, x, w):
    b = bench.projection(net, layer).bias
    result = x @ w
    return skip + result if b is None else skip + (result + b)


def center(x):
    return x - x.mean(1, keepdim=True)


def jacobian(net, layer, point, projected):
    # For each example b, J[b,c,i,j] = sum_l Ux[b,l,i] * grad_z[b,l,j].
    # Suffix layers never mix samples. Freeze the exact active max-pool index.
    with torch.enable_grad():
        z = point.detach().requires_grad_()
        q = center(suffix(net, layer, z))
        rows = []
        for i in range(q.shape[1]):
            adj = torch.autograd.grad(
                q[:, i].sum(), z, retain_graph=i + 1 < q.shape[1]
            )[0]
            rows.append((projected.transpose(1, 2) @ adj).flatten(1))
        j = torch.stack(rows, dim=1).detach()
    return j.flatten(0, 1).double().numpy()


def clip(d, base):
    return d * min(
        1.0, COST_LIMIT * np.linalg.norm(base) / max(np.linalg.norm(d), 1.0e-16)
    )


def cfg_weights(net, layer, inputs, seed):
    frozen = bench.matrix(bench.projection(net, layer)).astype("d")
    layer_data = [prefix(net, layer, x) for x in inputs]
    keep = bench.compress.choose(
        row(layer_data[0][1]).flatten(0, 1).numpy(),
        frozen,
        24 if layer == "ff" else 16,
        8 if layer == "mixer" and net.kind == "attention" else 1,
    )
    erased = np.setdiff1d(np.arange(len(frozen)), keep)
    xall = [row(x).flatten(0, 1).numpy().astype("d") for _, x in layer_data]
    design = [x[:, keep] for x in xall]
    resid = [x[:, erased] @ frozen[erased] for x in xall]
    naive = frozen[keep]
    d0 = np.linalg.lstsq(np.concatenate(design), np.concatenate(resid), rcond=1.0e-8)[0]
    mats = {"naive": naive, "ols": naive + d0}
    evidence = {}
    for key, damping in [("", 1.0e-3), ("_light", 1.0e-8)]:
        h, g = solver.moments(design, resid, damping=damping, relative=True)
        mats["mean" + key] = naive + solver.reference(h, g)
        result = solver.solve(h, g)
        mats["joint" + key] = naive + result.delta
        evidence["joint" + key] = result.audit()
    base = mats["ols"]
    at = torch.from_numpy(base.astype("f"))
    w0 = torch.from_numpy(frozen.astype("f"))
    energy = sum(d.T @ d for d in design)
    basis = np.linalg.eigh(energy)[1][:, -4:].copy()
    u = torch.from_numpy(basis.astype("f"))
    rng = np.random.default_rng(seed + 1926)
    n = len(inputs[0])
    fit, check = np.split(rng.permutation(n), [2 * n // 3])
    jac = []
    errors = []
    witnesses = []
    for skip, x in layer_data:
        gold = center(suffix(net, layer, middle(net, layer, skip, x, w0))).detach()
        z = x[:, :, keep]
        point = middle(net, layer, skip, z, at)
        jac.append(jacobian(net, layer, point[fit], z[fit] @ u))
        residual = gold - center(suffix(net, layer, point))
        errors.append(residual[fit].flatten().double().numpy())
        witnesses.append((skip[check], z[check], gold[check]))
    h, g = solver.moments(jac, errors, damping=0.01, relative=True)
    sol = solver.solve(h, g)
    evidence["task_joint"] = sol.audit()
    for key, d in [("task_joint", sol.delta), ("task_mean", solver.reference(h, g))]:
        mats[key] = base + clip(basis @ d.reshape(4, -1), base)

    def costs(w):
        vals = []
        for skip, x, target in witnesses:
            current = center(
                suffix(
                    net,
                    layer,
                    middle(net, layer, skip, x, torch.from_numpy(w.astype("f"))),
                )
            )
            vals.append(float((current - target).square().sum()))
        return np.asarray(vals)

    initial = costs(base)
    scores = [(1.0, 0.0, np.ones(len(initial)).tolist())]
    for a in (1.0, 0.5, 0.25, 0.125):
        err = costs(base + a * (mats["task_joint"] - base))
        ratio = (err + 1.0e-12) / (initial + 1.0e-12)
        scores.append((float(ratio.max()), a, ratio.tolist()))
    choice = min(scores, key=lambda x: x[0])
    step = choice[1] if choice[0] < 1.0 - 1.0e-7 else 0.0
    mats["gated"] = base + step * (mats["task_joint"] - base)
    evidence.update(
        step=step, fit_n=len(fit), check_n=len(check), trials=scores, keep=keep.tolist()
    )
    return keep, {k: torch.from_numpy(v.astype("f")) for k, v in mats.items()}, evidence


@torch.no_grad()
def test(net, layer, inputs, targets, keep, mats):
    full = torch.from_numpy(bench.matrix(bench.projection(net, layer)))
    small = bench.narrow(net, layer, keep)
    outputs = {}
    check = 0.0
    for mode, z in zip(SCENARIOS, inputs, strict=True):
        counts = {k: np.zeros(3) for k in METHODS}
        for i, b in enumerate(z.split(64)):
            skip, x = prefix(net, layer, b)
            ref = middle(net, layer, skip, x, full)
            gold = suffix(net, layer, ref)
            thin = x[:, :, keep]
            truth = targets[64 * i : 64 * i + len(b)]
            counts["original"][0] += int((gold.argmax(1) == truth).sum())
            if i == 0:
                torch.testing.assert_close(gold, net(b), rtol=0.0001, atol=0.0003)
            for m, w in mats.items():
                val = middle(net, layer, skip, thin, w)
                y = suffix(net, layer, val)
                if i == 0:
                    bench.put(small, layer, w.numpy())
                    physical = small(b)
                    check = max(check, float(abs(y - physical).max()))
                    torch.testing.assert_close(y, physical, rtol=0.0001, atol=0.0003)
                counts[m][0] += int((y.argmax(1) == truth).sum())
                counts[m][1] += float((val - ref).double().square().sum())
                counts[m][2] += float(center(y - gold).double().square().sum())

        def show(t, z=z, counts=counts):
            return {
                "accuracy_pct": float(100 * t[0] / len(z)),
                "layer_ratio": float(t[1] / max(1.0e-16, counts["naive"][1])),
                "logit_fraction": float(t[2] / max(1.0e-16, counts["ols"][2])),
                "logit_sse": float(t[2]),
            }

        outputs[mode] = {k: show(v) for k, v in counts.items()}
    return {
        "max_physical_gap": check,
        "measurements": outputs,
        "params": [bench.parameter_count(net), bench.parameter_count(small)],
        "mac": [
            bench.mac(net, inputs[0].shape[1:-1]),
            bench.mac(small, inputs[0].shape[1:-1]),
        ],
    }


def source_data(k):
    p = DATA / "new_series" / (k + ".npz")
    if digest(p) != read(INVENTORY)[k]["sha256"]:
        raise ValueError("Changed data")
    with np.load(p, allow_pickle=False) as z:
        return tuple(torch.from_numpy(z[i]) for i in ("x", "y", "xt", "yt"))


def trial(k, kind, seed):
    file = STORE / f"{k}_{kind}_{seed}.json"
    if file.exists():
        if read(file)["lock"] != digest(LOCK):
            raise ValueError("Wrong provenance")
        return
    start = time.perf_counter()
    x, y, xt, yt = source_data(k)
    net = bench.train(k, seed, kind, x, y).requires_grad_(False)
    chosen = torch.randperm(
        len(x), generator=torch.Generator().manual_seed(seed + 313)
    )[:128]
    arms = {}
    for layer in bench.LAYERS:
        keep, mats, log = cfg_weights(
            net, layer, bench.scenarios(x[chosen], seed + 381), seed
        )
        result = test(net, layer, bench.scenarios(xt, seed + 909), yt, keep, mats)
        arms[layer] = {**result, "calibration": log}
    save(
        file,
        {
            "lock": digest(LOCK),
            "dataset": k,
            "network": kind,
            "seed": seed,
            "layers": arms,
        },
        once=True,
    )
    print("verified", k, kind, seed, round(time.perf_counter() - start, 2), flush=True)
    gc.collect()


def run(i, n):
    cfg = read(LOCK)
    if source() != cfg["files"] or not 0 <= i < n:
        raise ValueError("Lock mismatch or invalid shard")
    # Spread attention and convolution across both workers.
    for j, (k, seed, kind) in enumerate(
        (k, s, a) for k in cfg["keys"] for s in cfg["seeds"] for a in cfg["networks"]
    ):
        if (j + j // 2) % n == i:
            trial(k, kind, seed)


def smoke():
    for mode in bench.NETWORKS:
        torch.manual_seed(113)
        x = torch.randn(32, 88, 1)
        y = torch.arange(len(x)) % 3
        net = (
            bench.Backbone(x.shape[1:-1], 1, 3, mode, dim=24)
            .eval()
            .requires_grad_(False)
        )
        for layer in bench.LAYERS:
            keep, d, e = cfg_weights(net, layer, bench.scenarios(x, 112), 128)
            r = test(net, layer, bench.scenarios(x, 114), y, keep, d)
            assert np.isfinite(r["max_physical_gap"])
            skip, q = prefix(net, layer, x[:3])
            base = middle(
                net,
                layer,
                skip,
                q,
                torch.from_numpy(bench.matrix(bench.projection(net, layer))),
            )
            random = torch.randn(len(base), base.shape[1], 4)
            deriv = jacobian(net, layer, base, random)
            tangent = torch.randn(4, 24) * 0.02

            def f(
                delta, net=net, layer=layer, base=base, random=random, tangent=tangent
            ):
                return (
                    center(suffix(net, layer, base + delta * (random @ tangent)))
                    .flatten()
                    .numpy()
                )

            approx = (f(0.003) - f(-0.003)) / 0.006
            if not np.allclose(
                approx, deriv @ tangent.flatten().numpy(), rtol=0.03, atol=0.001
            ):
                raise AssertionError("Finite difference")
            print(mode, layer, r["max_physical_gap"], e["step"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        smoke()
    elif sys.argv[1] == "seal":
        seal()
    else:
        run(int(sys.argv[1]), int(sys.argv[2]))
