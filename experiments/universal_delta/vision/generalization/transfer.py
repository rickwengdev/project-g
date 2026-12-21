"""Cross-fitted corrections of existing class readouts using multiple teachers."""

from __future__ import annotations

import sys

import numpy as np

from ... import solver
from ...common import digest, read, save
from .. import head
from . import launch

ARMS = (
    "base",
    "mean",
    "guard_mean",
    "guard_hull",
    "best_guard",
    "pooled_multi",
    "joint_multi",
)
NETWORKS = tuple(launch.first.WEIGHTS)


def basis_steps(q, student, teachers, basis):
    """A small bank of candidate corrections. New inference cost is zero."""
    z = head.design(q, basis)
    h = z.T @ z / len(z)
    h.flat[:: len(h) + 1] += 0.001 * np.trace(h) / len(h)
    g = np.stack([z.T @ (t - student[2]) / len(q) for t in teachers])
    directions = [np.linalg.solve(h, a) for a in g]
    nominal = solver.reference(h, g)
    robust = solver.solve(h, g)
    np.testing.assert_allclose(
        np.mean(directions, axis=0), nominal, rtol=1.0e-7, atol=1.0e-7
    )

    def coefficient(a):
        w, b = basis
        return w @ a[:-1], b @ a[:-1] + a[-1]

    return [
        coefficient(a) for a in [*directions, nominal, robust.delta]
    ], robust.audit()


def mix(points, y, fold, classes):
    target = head.centered_targets(y, classes) * classes / np.sqrt(classes - 1.0)
    z = points["base"]
    residual = target - z
    # Direction coordinates span three teacher-specific weight updates.
    # Estimate them on held-out labelled source predictions; never on test.
    bank = points["steps"][:, :, :3]
    x = [bank[fold == i].reshape(-1, 3) for i in range(5)]
    r = [residual[fold == i].flatten() for i in range(5)]
    h, g = solver.moments(x, r, damping=0.01)
    joint = solver.solve(h, g)
    avg = solver.reference(h, g)
    coef = {"base": np.zeros(5), "mean": np.eye(5)[3]}
    singles = []
    logs = {}
    for j, a in enumerate(
        ["candidate0", "candidate1", "candidate2", "guard_mean", "guard_hull"]
    ):
        v = points["steps"][:, :, j]
        u, proof = head.scalars(y, z, z + v, fold, classes)
        logs[a] = {"alpha": u, "proof": proof}
        if j < 3:
            singles.append((float(np.mean((residual - u * v) ** 2)), j, u))
        else:
            coef[a] = u * np.eye(5)[j]
    _, best, a = min(singles)
    coef["best_guard"] = a * np.eye(5)[best]
    for name, d in [("pooled_multi", avg), ("joint_multi", joint.delta)]:
        coef[name] = np.r_[d / max(1.0, sum(abs(d))), 0.0, 0.0]
    if set(coef) != set(ARMS):
        raise ValueError("Arm drift")
    return coef, {
        "individual": logs,
        "selected": best,
        "joint": joint.audit(),
        "coefs": {a: u.tolist() for a, u in coef.items()},
    }


def train(x, y, q, classes, networks=NETWORKS, bases=None):
    fold = (np.arange(len(y)) // classes) % 5
    if not np.array_equal(y, np.tile(np.arange(classes), 10)) or len(networks) != 4:
        raise ValueError("Need ten examples per class and four distinct source models")
    if bases is None:
        bases = {k: head.basis(q[k]) for k in networks}
    predictions = {
        k: {
            "base": np.zeros((len(y), classes)),
            "steps": np.zeros((len(y), classes, 5)),
        }
        for k in networks
    }
    report = {}
    params = {}
    for i in range(6):
        fit = fold != i
        models = {k: head.source(x[k][fit], y[fit], q[k], classes) for k in networks}
        for k in networks:
            sources = [b for b in networks if b != k]
            moves, log = basis_steps(
                q[k], models[k], [models[v][2] for v in sources], bases[k]
            )
            w, b, _ = models[k]
            if i < 5:
                pred = predictions[k]
                subset = x[k][~fit]
                pred["base"][~fit] = subset @ w + b
                for j, (u, c) in enumerate(moves):
                    pred["steps"][~fit, :, j] = subset @ u + c
                continue
            alpha, audit = mix(predictions[k], y, fold, classes)
            params[k] = {}
            errors = []
            for name, weights in alpha.items():
                nw = w + sum(t * u for t, (u, c) in zip(weights, moves, strict=True))
                nb = b + sum(t * c for t, (u, c) in zip(weights, moves, strict=True))
                params[k][name] = (nw.astype("f"), nb.astype("f"))
                z = q[k][:128]
                wanted = (
                    z @ w
                    + b
                    + sum(
                        t * (z @ u + c)
                        for t, (u, c) in zip(weights, moves, strict=True)
                    )
                )
                err = float(
                    np.max(
                        abs(wanted - (z.astype("f") @ nw.astype("f") + nb.astype("f")))
                    )
                )
                if (
                    err > 0.002
                    or not np.isfinite(err)
                    or nb.shape != b.shape
                    or nw.shape != w.shape
                ):
                    raise ArithmeticError("Wrong compiled operator")
                errors.append(err)
            report[k] = {
                "references": sources,
                "correction": audit,
                "inner": log,
                "max_fp32_difference": max(errors),
            }
    return params, report


def run(dataset):
    launch.validate()
    classes = launch.DATASETS[dataset]
    root = launch.ROOT
    p = root / (dataset + ".npz")
    if not p.is_file():
        raise FileNotFoundError(dataset)
    labelled = 30 * classes
    with np.load(p, allow_pickle=False) as z:
        # No test labels or test feature statistics enter the fit.
        y = z["train"]
        if len(y) != labelled:
            raise ValueError("Unexpected labelled size")
        n = int(z["counts"][1])
        x, q = {}, {}
        for key in NETWORKS:
            full = z[key]
            x[key] = full[:labelled].astype(float)
            q[key] = full[labelled : labelled + n].astype(float)
    bases = {k: head.basis(q[k]) for k in NETWORKS}
    for repeat in range(3):
        receipt = launch.REPORT / f"{dataset}_{repeat}.json"
        if receipt.exists():
            prior = read(receipt)
            if prior["lock"] != digest(launch.LOCK) or prior["input"] != digest(p):
                raise ValueError("Inconsistent training cache")
            continue
        use = slice(repeat * 10 * classes, (repeat + 1) * 10 * classes)
        params, meta = train(
            {k: x[k][use] for k in NETWORKS}, y[use], q, classes, bases=bases
        )
        output = root / f"{dataset}_{repeat}_maps.npz"
        arrays = {
            f"{m}_{a}_{t}": b
            for m, v in params.items()
            for a, items in v.items()
            for t, b in zip(("W", "b"), items, strict=True)
        }
        np.savez_compressed(output, **arrays)
        save(
            receipt,
            {
                "lock": digest(launch.LOCK),
                "input": digest(p),
                "maps": digest(output),
                "query": n,
                "classes": classes,
                "repeat": repeat,
                "audit": meta,
            },
            once=True,
        )
        print(
            "materialized",
            dataset,
            repeat,
            max(r["max_fp32_difference"] for r in meta.values()),
            flush=True,
        )


if __name__ == "__main__":
    for d in sys.argv[1:]:
        run(d)
