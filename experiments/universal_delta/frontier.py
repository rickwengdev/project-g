"""Longitudinal controls for the 24 already observed archive tasks."""

from __future__ import annotations

import gc
import sys
from time import perf_counter

import numpy as np
import torch

from . import bench, recover, robust, solver, subsets, trust, unseen
from . import projection as proj
from .common import DATA, HERE, OUT, digest, read, save
from .robust_report import metrics

GRID = (100, 200, 250, 300, 325, 350, 375, 400, 450, 500)
FOLDER = DATA / "frontier"
LOCK = OUT / "frontier_lock.json"
PLAN = HERE / "frontier_plan.json"


def seal():
    if LOCK.exists() or FOLDER.exists():
        raise ValueError("Prior fits")
    if read(robust.LOCK)["files"] != robust.files():
        raise ValueError("Prior trial changed")
    save(
        LOCK,
        {
            "lock": digest(robust.LOCK),
            "observed": digest(OUT / "subset.json"),
            "code": digest(__file__),
            "study": digest(PLAN),
            "grid": GRID,
        },
        once=True,
    )


@torch.no_grad()
def fit(model, layer, inputs, s, kept):
    w = bench.matrix(bench.projection(model, layer)).astype("d")
    states = [proj.prefix(model, layer, x) for x in inputs]
    ix = np.array(kept)
    excluded = np.setdiff1d(np.arange(len(w)), ix)
    all_features = [u.double().numpy() for _, u in states]
    xs = [u[:, :, ix] for u in all_features]
    lost = [u[:, :, excluded] @ w[excluded] for u in all_features]
    z = np.concatenate(xs).reshape(-1, len(ix))
    e = np.concatenate(lost).reshape(-1, w.shape[1])
    start = w[ix] + np.linalg.lstsq(z, e, rcond=1.0e-8)[0]
    cast = start.astype("f").astype("d")
    V = np.linalg.eigh(z.T @ z)[1][:, -4:].copy()
    v = torch.from_numpy(V.astype("f"))
    residuals = [y - x @ (cast - w[ix]) for x, y in zip(xs, lost, strict=True)]
    n = len(inputs[0])
    first, last = np.split(np.random.default_rng(s + 1926).permutation(n), [n * 2 // 3])
    jacobians, desired, held = [], [], []
    for skip, x in states:
        target = proj.center(
            proj.suffix(
                model,
                layer,
                proj.middle(model, layer, skip, x, torch.from_numpy(w.astype("f"))),
            )
        )
        thin = x[:, :, ix]
        y = proj.middle(model, layer, skip, thin, torch.from_numpy(start.astype("f")))
        jacobians.append(proj.jacobian(model, layer, y[first], thin[first] @ v))
        desired.append(
            (target - proj.center(proj.suffix(model, layer, y)))[first]
            .flatten()
            .double()
            .numpy()
        )
        held.append((skip[last], thin[last], target[last]))
    h, g = solver.moments(jacobians, desired, damping=0.01, relative=True)
    domains = [
        subsets.Domain.data(x @ V, r) for x, r in zip(xs, residuals, strict=True)
    ]
    exact = [subsets.Domain.data(x, r) for x, r in zip(xs, residuals, strict=True)]
    L, A, _ = map(
        np.asarray, zip(*(t.constraint(slice(None)) for t in domains), strict=True)
    )

    def cost(d):
        return max(float(t.increments(d).sum() / t.error.sum()) for t in exact)

    def excess(d):
        return max(t.surplus(d) for t in exact)

    theta = {"ols": start}
    records = {
        "ols": {"step": 0.0, "cost": 0.0, "surplus": excess(np.zeros_like(start))}
    }

    def accept(k, d, *, level=None):
        def valid(w):
            x = w.astype("f").astype("d") - cast
            return (
                cost(x) <= level + 1.0e-10
                if level is not None
                else excess(x) <= 1.0e-12
            )

        change = proj.clip(V @ d.reshape(4, -1), start) * 0.9999
        t, log = recover.gate(model, layer, held, start, change, valid)
        delta = t.astype("f").astype("d") - cast
        if not valid(t):
            raise ValueError(k)
        theta[k] = t
        records[k] = {**log, "cost": cost(delta), "surplus": excess(delta)}

    d, audit = subsets.solve(h, g, domains)
    accept("subset", d)
    budget = records["subset"]["cost"]
    bounded = trust.solve(h, g, L, A, 0.05)
    accept("project", bounded.delta * min(t.radius(bounded.delta) for t in domains))
    accept(
        "subset_mean",
        subsets.solve(h.mean(0, keepdims=True), g.mean(0, keepdims=True), domains)[0],
    )
    for point in GRID:
        limit = point / 10000.0
        res = bounded if point == 500 else trust.solve(h, g, L, A, limit)
        accept(f"budget_{point}", res.delta, level=limit)
    if budget < 1.0e-8:
        for k in ("equal_cap", "equal_mean"):
            accept(k, np.zeros_like(g[0]), level=0.0)
    else:
        for k, hh, gg in [
            ("equal_cap", h, g),
            ("equal_mean", h.mean(0, keepdims=True), g.mean(0, keepdims=True)),
        ]:
            # Same allowance before deploying, with no test access.
            accept(k, trust.solve(hh, gg, L, A, budget).delta, level=budget)
    return (
        ix,
        {k: torch.from_numpy(a.astype("f")) for k, a in theta.items()},
        records,
        audit["gap"],
    )


@torch.no_grad()
def evaluate(net, layer, xt, y, idx, mats, s):
    w = torch.from_numpy(bench.matrix(bench.projection(net, layer)))
    small = bench.narrow(net, layer, idx)
    views = {}
    stress = (
        xt * 1.25
        - 0.15
        + 0.3 * torch.randn(xt.shape, generator=torch.Generator().manual_seed(s + 7129))
    )
    for name, x in zip(
        (*bench.MODES, "stress"), (*bench.scenarios(xt, s + 909), stress), strict=True
    ):
        values = {key: np.zeros(4) for key in mats}
        for i, part in enumerate(x.split(64)):
            skip, u = proj.prefix(net, layer, part)
            complete = proj.middle(net, layer, skip, u, w)
            pred = proj.suffix(net, layer, complete)
            cls = pred.argmax(1)
            ref = y[i * 64 : i * 64 + len(part)]
            kept = u[:, :, idx]
            for key, v in mats.items():
                z = proj.middle(net, layer, skip, kept, v)
                out = proj.suffix(net, layer, z)
                if i == 0:
                    bench.put(small, layer, v.numpy())
                    torch.testing.assert_close(
                        small(part), out, rtol=1.0e-4, atol=3.0e-4
                    )
                p = out.argmax(1)
                values[key] += np.array(
                    [
                        int((p == ref).sum()),
                        int((p == cls).sum()),
                        float((z - complete).double().square().sum()),
                        float(proj.center(out - pred).double().square().sum()),
                    ]
                )
        views[name] = {
            a: {
                "accuracy": 100 * v[0] / len(x),
                "agreement": 100 * v[1] / len(x),
                "layer_sse": v[2],
                "logit_sse": v[3],
            }
            for a, v in values.items()
        }
    return views


def trial(k, b, s):
    out = FOLDER / f"{k}_{b}_{s}.json"
    if out.exists():
        assert read(out)["lock"] == digest(LOCK)
        return
    start = perf_counter()
    old = read(robust.STORE / out.name)
    assert old["lock"] == digest(robust.LOCK)
    path = unseen.ROOT / (k + ".npz")
    assert digest(path) == read(unseen.MANIFEST)[k]["data"]
    with np.load(path, allow_pickle=False) as z:
        x, y, xt, yt = [torch.from_numpy(z[a]) for a in ("x", "y", "xt", "yt")]
    model = bench.train(k, s, b, x, y).requires_grad_(False)
    chosen = torch.randperm(len(x), generator=torch.Generator().manual_seed(s + 313))[
        :128
    ]
    inputs = bench.scenarios(x[chosen], s + 381)
    items = {}
    for layer in bench.LAYERS:
        ref = old["layers"][layer]
        idx, mats, record, gap = fit(model, layer, inputs, s, ref["fit"]["keep"])
        views = evaluate(model, layer, xt, yt, idx, mats, s)
        r = {a: {**metrics(views, a), **record[a]} for a in mats}
        for a, o in [
            ("ols", "ols"),
            ("subset", "subset_joint"),
            ("subset_mean", "subset_mean"),
            ("budget_300", "buffer"),
            ("budget_500", "bounded"),
        ]:
            original = metrics(ref["views"], o)
            for m, val in original.items():
                np.testing.assert_allclose(r[a][m], val, rtol=5.0e-6, atol=1.0e-7)
        items[layer] = {"stats": r, "gap": gap}
    save(
        out,
        {"task": k, "network": b, "seed": s, "lock": digest(LOCK), "items": items},
        once=True,
    )
    print(k, b, s, round(perf_counter() - start, 2), flush=True)
    gc.collect()


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal()
    else:
        cfg = read(LOCK)
        if (
            cfg["code"] != digest(__file__)
            or cfg["lock"] != digest(robust.LOCK)
            or robust.files() != read(robust.LOCK)["files"]
        ):
            raise ValueError("Changed inputs")
        i, n = map(int, sys.argv[1:])
        for j, (key, seed, network) in enumerate(
            (k, s, b)
            for k in unseen.NAMES
            for s in read(robust.LOCK)["seeds"]
            for b in bench.NETWORKS
        ):
            if (j + j // 2) % n == i:
                trial(key, network, seed)
