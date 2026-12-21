"""Constrained task repair and exact controls in the same low-rank coordinates."""

from __future__ import annotations

import gc
import sys
from time import perf_counter

import numpy as np
import torch

from . import bench, solver, trust
from . import projection as proj
from .common import DATA, HERE, OUT, digest, read, save

CUTS = ("standard", "severe")
ARMS = ("original", "naive", "ols", "mean_gate", "joint_gate", "radial", "bounded")
BUDGET = 0.05
LOCK = OUT / "recovery_lock.json"
STORE = DATA / "recovery"


def pins():
    return {
        k: digest(HERE / k)
        for k in (
            "recover.py",
            "trust.py",
            "recovery_plan.json",
            "projection.py",
            "solver.py",
            "bench.py",
            "compress.py",
        )
    }


def gate(net, layer, witnesses, w0, direction, cap=None):
    def errors(w):
        weight = torch.from_numpy(w.astype("f"))
        values = []
        for skip, x, target in witnesses:
            actual = proj.center(
                proj.suffix(net, layer, proj.middle(net, layer, skip, x, weight))
            )
            values.append(float((actual - target).square().sum()))
        return np.asarray(values)

    initial = errors(w0)
    best, step, matrix = 1.0, 0.0, w0
    for level in (1.0, 0.5, 0.25, 0.125):
        w = w0 + level * direction
        ratio = (errors(w) + 1.0e-12) / (initial + 1.0e-12)
        if ratio.max() < best - 1.0e-7 and (cap is None or cap(w)):
            best, step, matrix = float(ratio.max()), level, w
    return matrix, {"step": step, "worst": best}


@torch.no_grad()
def weights(net, layer, inputs, seed, cut):
    w = bench.matrix(bench.projection(net, layer)).astype("d")
    data = [proj.prefix(net, layer, a) for a in inputs]
    chosen = 24 if layer == "ff" else 16
    if cut == "severe":
        chosen //= 2
    idx = bench.compress.choose(
        data[0][1].flatten(0, 1).numpy(),
        w,
        chosen,
        8 if layer == "mixer" and net.kind == "attention" else 1,
    )
    dropped = np.setdiff1d(np.arange(len(w)), idx)
    all_x = [x.flatten(0, 1).double().numpy() for _, x in data]
    features = [x[:, idx] for x in all_x]
    labels = [x[:, dropped] @ w[dropped] for x in all_x]
    delta = np.linalg.lstsq(
        np.concatenate(features), np.concatenate(labels), rcond=1.0e-8
    )[0]
    base = w[idx] + delta
    cast = base.astype("f").astype("d")
    basis = np.linalg.eigh(sum(q.T @ q for q in features))[1][:, -4:].copy()
    u = torch.from_numpy(basis.astype("f"))
    order = np.random.default_rng(seed + 1926).permutation(len(inputs[0]))
    fit, check = np.split(order, [len(order) * 2 // 3])
    jac = []
    r = []
    witness = []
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
        jac.append(proj.jacobian(net, layer, point[fit], thin[fit] @ u))
        r.append(
            (target - proj.center(proj.suffix(net, layer, point)))[fit]
            .flatten()
            .double()
            .numpy()
        )
        witness.append((skip[check], thin[check], target[check]))
    h, g = solver.moments(jac, r, damping=0.01, relative=True)
    raw = solver.solve(h, g)
    residual = [q - x @ (cast - w[idx]) for q, x in zip(labels, features, strict=True)]
    correction = [x @ basis for x in features]
    limit, linear = trust.constraints(correction, residual, w.shape[1])
    bounded = trust.solve(h, g, limit, linear, BUDGET)
    cap_r = trust.radius(raw.delta, limit, linear, np.full(len(limit), BUDGET))
    start = np.array([np.sum(z**2) for z in residual])

    def ratio(w1):
        d = w1.astype("f").astype("d") - cast
        value = [
            np.sum((z - x @ d) ** 2) for x, z in zip(features, residual, strict=True)
        ]
        return (np.asarray(value) + 1.0e-16) / (start + 1.0e-16)

    def cap(w1):
        return ratio(w1).max() <= 1.0 + BUDGET + 1.0e-7

    log = {
        "keep": idx.tolist(),
        "bounded": bounded.audit(),
        "cap_r": float(cap_r),
        "arms": {},
    }
    out = {"naive": w[idx], "ols": base}
    for key, d in (
        ("mean_gate", solver.reference(h, g)),
        ("joint_gate", raw.delta),
        ("radial", raw.delta * cap_r),
        ("bounded", bounded.delta),
    ):
        direction = proj.clip(basis @ d.reshape(4, -1), base)
        # Round towards the interior so FP32 does not defeat a tight bound.
        limited = key in ("radial", "bounded")
        if limited:
            direction *= 0.9999
        new, detail = gate(
            net, layer, witness, base, direction, cap if limited else None
        )
        log["arms"][key] = {**detail, "calibration_layer_ratios": ratio(new).tolist()}
        out[key] = new
        if limited and not cap(new):
            raise ArithmeticError("Deployment violates budget")
    return idx, {a: torch.from_numpy(v.astype("f")) for a, v in out.items()}, log


@torch.no_grad()
def measure(net, layer, xt, y, keep, mats, seed):
    small = bench.narrow(net, layer, keep)
    counts = len(xt)
    report = {}
    peak = 0.0
    for scenario, x in zip(
        proj.SCENARIOS, bench.scenarios(xt, seed + 909), strict=True
    ):
        stats = {key: np.zeros(4) for key in ARMS}
        for i, part in enumerate(x.split(64)):
            skip, values = proj.prefix(net, layer, part)
            full = proj.middle(
                net,
                layer,
                skip,
                values,
                torch.from_numpy(bench.matrix(bench.projection(net, layer))),
            )
            baseline = proj.suffix(net, layer, full)
            prediction = baseline.argmax(1)
            truth = y[i * 64 : i * 64 + len(part)]
            stats["original"][0] += int((prediction == truth).sum())
            stats["original"][1] += len(part)
            for name, w in mats.items():
                z = proj.middle(net, layer, skip, values[:, :, keep], w)
                output = proj.suffix(net, layer, z)
                if i == 0:
                    bench.put(small, layer, w.numpy())
                    physical = small(part)
                    peak = max(peak, float(abs(physical - output).max()))
                    torch.testing.assert_close(
                        physical, output, rtol=1.0e-4, atol=0.0003
                    )
                label = output.argmax(1)
                stats[name] += np.array(
                    [
                        int((label == truth).sum()),
                        int((label == prediction).sum()),
                        float((z - full).double().square().sum()),
                        float(proj.center(output - baseline).double().square().sum()),
                    ]
                )
        report[scenario] = {
            a: {
                "accuracy": 100 * z[0] / counts,
                "agreement": 100 * z[1] / counts,
                "layer_sse": z[2],
                "logit_sse": z[3],
            }
            for a, z in stats.items()
        }
    return {
        "stats": report,
        "max_physical_error": peak,
        "mac": [bench.mac(net, xt.shape[1:-1]), bench.mac(small, xt.shape[1:-1])],
    }


def trial(k, b, s):
    key = f"{k}_{b}_{s}.json"
    dest = STORE / key
    if dest.exists():
        if read(dest)["lock"] != digest(LOCK):
            raise ValueError("Stale trial")
        return
    t = perf_counter()
    ref = read(proj.STORE / key)
    x, y, xt, yt = proj.source_data(k)
    net = bench.train(k, s, b, x, y).requires_grad_(False)
    chosen = torch.randperm(len(x), generator=torch.Generator().manual_seed(s + 313))[
        :128
    ]
    cases = bench.scenarios(x[chosen], s + 381)
    result = {}
    for layer in bench.LAYERS:
        for cut in CUTS:
            idx, mats, e = weights(net, layer, cases, s, cut)
            val = measure(net, layer, xt, yt, idx, mats, s)
            if cut == "standard":
                old = ref["layers"][layer]
                assert list(idx) == old["calibration"]["keep"]
                for sc in proj.SCENARIOS:
                    for arm in ("original", "naive", "ols", "joint_gate"):
                        oldarm = "gated" if arm == "joint_gate" else arm
                        oldrow = old["measurements"][sc][oldarm]
                        new = val["stats"][sc][arm]
                        np.testing.assert_allclose(
                            oldrow["accuracy_pct"], new["accuracy"], rtol=0, atol=1.0e-8
                        )
                        np.testing.assert_allclose(
                            oldrow["logit_sse"],
                            new["logit_sse"],
                            rtol=0.0002,
                            atol=1.0e-8,
                        )
            result[layer + "_" + cut] = {**val, "fit": e}
    save(
        dest,
        {"lock": digest(LOCK), "task": k, "kind": b, "seed": s, "trials": result},
        once=True,
    )
    print(k, b, s, round(perf_counter() - t, 1), flush=True)
    gc.collect()


def run(i, n):
    p = read(LOCK)
    if p["files"] != pins() or p["old"] != digest(proj.LOCK):
        raise ValueError("Code drift")
    cfg = read(proj.LOCK)
    for j, (k, s, b) in enumerate(
        (k, s, b) for k in cfg["keys"] for s in cfg["seeds"] for b in cfg["networks"]
    ):
        if (j + j // 2) % n == i:
            trial(k, b, s)


def smoke():
    for b in bench.NETWORKS:
        torch.manual_seed(42)
        x = torch.randn((24, 96, 1))
        y = torch.arange(24) % 4
        net = (
            bench.Backbone(x.shape[1:-1], 1, 4, b, dim=24).eval().requires_grad_(False)
        )
        for layer in bench.LAYERS:
            for cut in CUTS:
                idx, mats, a = weights(net, layer, bench.scenarios(x, 15), 13, cut)
                v = measure(net, layer, x, y, idx, mats, 13)
                print(b, layer, cut, a["bounded"]["status"], v["max_physical_error"])


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        save(
            LOCK,
            {
                "files": pins(),
                "old": digest(proj.LOCK),
                "cuts": CUTS,
                "budget": BUDGET,
                "methods": ARMS,
            },
            once=True,
        )
    elif sys.argv[1] == "smoke":
        smoke()
    else:
        run(int(sys.argv[1]), int(sys.argv[2]))
