"""Transfer the same finite-scenario head recipe to previously excluded DFL17 weights."""

from __future__ import annotations

import gc
import sys
from itertools import islice

import numpy as np
import onnx
from scipy.special import softmax

from experiments.l4.build import audit
from experiments.l4.common import finish
from experiments.selective import responses
from experiments.selective.heavy import calibration, models, peers

from .. import solver
from ..common import digest, read, save
from . import calibrate as cal
from . import native

STORE = cal.WORK / "larger"
REPORT = cal.REPORT / "larger"
LOCK = REPORT / "lock.json"


def contrasts(n, axis):
    a = np.arange(n, dtype="d")
    x = 2 * a / (n - 1) - 1
    phi = np.stack([x, x * x - np.mean(x * x)]) / n
    return np.kron(np.eye(4), phi)[[2 * axis, 2 * axis + 1, 2 * axis + 4, 2 * axis + 5]]


def quantities(s, axis, n):
    z = s["z"][:, 7:].astype("d")
    features = np.column_stack((z @ contrasts(n, axis).T, np.ones(len(z))))
    K = np.arange(n, dtype="d")
    raw = z.reshape(-1, 4, n)
    prob = softmax(raw, axis=2)
    stride = (8 << s["p"][:, 5].astype(int)).astype("d")
    scale = 0.5 * stride / s["p"][:, 2 + axis]
    return features, K, raw, prob, scale


def jacobian(s, axis, n):
    x, K, _, prob, scale = quantities(s, axis, n)
    var = prob @ (K * K) - (prob @ K) ** 2
    a, b = (x * (var[:, j] * scale)[:, None] for j in (axis, axis + 2))
    return np.stack([np.column_stack([-a, b]), np.column_stack([a, b])], axis=1)


def moved(s, axis, d, n):
    x, K, raw, p, scale = quantities(s, axis, n)
    shifts = []
    for j, q in zip((axis, axis + 2), d.reshape(2, -1), strict=True):
        z = raw[:, j] + (x @ q)[:, None] * (K - K.mean())
        shifts.append((softmax(z, axis=1) - p[:, j]) @ K)
    a, b = shifts
    return scale[:, None] * np.column_stack((b - a, a + b))


def readout(step, n):
    A = np.eye(n * 4)
    b = np.zeros(4 * n)
    index = np.arange(n) - (n - 1) * 0.5
    for j in range(2):
        for side, row in zip((j, j + 2), step[j].reshape(2, -1), strict=True):
            sel = slice(side * n, (side + 1) * n)
            A[sel] += np.outer(index, row[:4] @ contrasts(n, j))
            b[sel] = row[4] * index
    return A, b


def verify_extension():
    rng = np.random.default_rng(4531)
    worst = 0.0
    for n in (16, 17):
        p = rng.uniform(4.0, 140.0, size=(90, 6))
        p[:, 5] = np.arange(len(p)) % 3
        z = rng.normal(size=(len(p), 7 + 4 * n))
        s = {"p": p, "z": z}
        step = rng.normal(size=(2, 10)) * 0.012
        A, b = readout(step, n)
        full = (z[:, 7:] @ A.T + b).reshape(-1, 4, n)
        diff = (
            softmax(full, axis=2) - softmax(z[:, 7:].reshape(-1, 4, n), axis=2)
        ) @ np.arange(n)
        for j in range(2):
            x = jacobian(s, j, n)
            y = moved(s, j, step[j], n)
            if n == 16:
                np.testing.assert_allclose(
                    x, native.basis("yolo11n", s, j), atol=1.0e-10
                )
                np.testing.assert_allclose(
                    y, native.realized("yolo11n", s, j, step[j]), atol=1.0e-10
                )
            scale = 0.5 * (8 << p[:, 5].astype(int)) / p[:, 2 + j]
            actual = scale[:, None] * np.column_stack(
                [diff[:, j + 2] - diff[:, j], diff[:, j + 2] + diff[:, j]]
            )
            np.testing.assert_allclose(actual, y, atol=1.0e-11)
            basis = np.eye(10) * 0.000001
            approx = np.stack(
                [(moved(s, j, d, n) - moved(s, j, -d, n)) / 2.0e-6 for d in basis],
                axis=-1,
            )
            np.testing.assert_allclose(approx, x, atol=1.0e-7, rtol=1.0e-5)
            worst = max(worst, float(abs(approx - x).max()))
    return worst


def inputs(k):
    common = cal.evidence()[0]
    refs = peers.peers(k)
    if any(peers.family(m) == models.family(k) for m in refs) or len(
        {peers.family(m) for m in refs}
    ) != len(refs):
        raise ValueError("Reference leakage")
    evidence = calibration.load(k, "real")
    names = list(cal.ratios())
    if list(evidence)[160:] != names:
        raise ValueError("Unexpected calibration inputs")
    batches = []
    prior = []
    ordinary = {}
    for i, (name, r) in enumerate(cal.ratios().items()):
        rows = evidence[name]
        selected, _ids = peers.decoded(k, rows)
        if len(selected):
            f = np.full((len(selected), len(refs), 4), np.nan)
            for j, m in enumerate(refs):
                t = cal.transfer.detections(m)[name]
                a, b = peers.mutual(selected, t)
                f[a, j] = (
                    cal.old.displacement(selected[a], t[b]) + common["teachers"][m]
                )
            use = np.isfinite(f[:, :, 0]).sum(1) >= peers.QUORUM
            if use.any():
                shift = f[use]
                prior.append(shift)
                scaled = shift.copy()
                scaled[:, :, :2] *= r
                ordinary[i] = scaled
        raw = rows[rows[:, 4] > 0.05]
        p = raw[:, :6].copy()
        p[:, 5] = np.arange(len(p))
        kept = finish(p)
        kept = kept[(kept[:, 4] >= 0.12) & (kept[:, 2:4] >= 1.0).all(1), 5].astype(int)
        if len(kept):
            x = raw[kept, :6].astype("d")
            x[:, :4] *= r
            batches.append((x, raw[kept], np.full(len(kept), i)))
    source = dict(
        zip(
            ("p", "z", "id"),
            (np.concatenate(c) for c in zip(*batches, strict=True)),
            strict=True,
        )
    )

    def aggregate(bank):
        variants = [bank] + [np.delete(bank, j, axis=1) for j in range(len(refs))]
        return np.stack([np.median(np.nanmedian(v, axis=1), axis=0) for v in variants])

    canvas = aggregate(np.concatenate(list(ordinary.values())))
    anchor = aggregate(np.concatenate(prior))
    return (
        source,
        canvas,
        {
            "refs": refs,
            "frames": len(ordinary),
            "matched": sum(map(len, prior)),
            "source": digest(calibration.result(k, "real")),
            "constant4": anchor[0].tolist(),
            "worst4": [
                float(solver.solve([[1.0]], column[:, None]).delta[0])
                for column in anchor.T
            ],
        },
    )


def block(s, scenarios, level, axis):
    a, b = (
        native.subset(s, (s["p"][:, 5] == level) & (s["id"] % 2 == i)) for i in (0, 1)
    )
    counts = [len(t["z"]) for t in (a, b)]
    frames = [len(np.unique(t["id"])) for t in (a, b)]
    base = {"rows": counts, "images": frames, "level": level, "axis": axis}
    if min(counts) < 16 or min(frames) < 5:
        return {
            **base,
            "accepted": False,
            "reason": "support",
            "step": np.zeros(10).tolist(),
        }
    x = jacobian(a, axis, 17)
    scale = np.sqrt(np.mean(x * x, axis=(0, 1))).clip(0.005)
    x = (x / scale).reshape(2 * len(x), -1)
    y = native.target(a["p"], axis, scenarios).reshape(len(scenarios), -1)
    h = x.T @ x / len(a["z"]) + 0.002 * np.eye(x.shape[1])
    g = y @ x / len(a["z"])
    fit = solver.solve(h, g)
    target = native.target(b["p"], axis, scenarios)
    trials = []
    best = 0.0
    step = np.zeros(len(scale))
    for t in native.STEPS:
        d = t * fit.delta / scale
        v = moved(b, axis, d, 17)
        gain = (2 * target * v - v**2).sum(2).mean(1)
        maximum = float(abs(v).max())
        trials.append({"step": t, "gain": gain.tolist(), "maximum": maximum})
        if (
            maximum <= 0.2
            and min(gain) > max(1.0e-9, best)
            and fit.status == "accepted"
        ):
            best = float(min(gain))
            step = d
    return {
        **base,
        "accepted": best > 0,
        "step": step.tolist(),
        "solver": fit.audit(),
        "trials": trials,
    }


def artifact(k):
    return STORE / (k + "_folded.onnx")


def produce(k, blocks):
    m = models._pinned_graph(k, models.source(k))
    params = {t.name: t for t in m.graph.initializer}
    step = np.array([v["step"] for v in blocks]).reshape(3, 2, 10)
    for level, s in enumerate(step):
        if np.any(s):
            models.fold(params, f"detect.reg_preds.{level}", *readout(s, 17))
    onnx.checker.check_model(m)
    path = artifact(k)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != m.SerializeToString():
            raise ValueError("Unreproducible weight transform")
    else:
        onnx.save(m, path)
    return path


def check(k, blocks):
    step = np.array([v["step"] for v in blocks]).reshape(3, 2, 10)
    model = models.capture(k, coreml=False)
    folded = models.capture(k, path=artifact(k), coreml=False)
    peak = 0.0
    n = 0
    for _, im in islice(responses.images("real"), 6):
        raw = model(im)
        expected = models.replay(k, raw)
        rows = raw[raw[:, 4] > 0.05]
        for level, s in enumerate(step):
            A, b = readout(s, 17)
            ix = np.flatnonzero(rows[:, 5] == level)
            z = rows[ix, 7:].astype("d")
            source = softmax(z.reshape(-1, 4, 17), axis=2)
            result = softmax((z @ A.T + b).reshape(-1, 4, 17), axis=2)
            dif = ((result - source) @ models.K) * rows[ix, 6:7]
            expected[ix, :2] -= dif[:, :2]
            expected[ix, 2:4] += dif[:, :2] + dif[:, 2:]
        actual = models.replay(k, folded(im))
        np.testing.assert_array_equal(actual[:, 4:], expected[:, 4:])
        np.testing.assert_allclose(actual[:, :4], expected[:, :4], atol=0.02, rtol=0.0)
        peak = max(peak, float(abs(actual[:, :4] - expected[:, :4]).max(initial=0.0)))
        n += len(actual)
    if n == 0:
        raise ValueError("No probes")
    return {"candidates": n, "maximum_box_px": peak, "score_gap": 0.0}


def prepare():
    score = verify_extension()
    report = {}
    for k in models.KEYS:
        src = models.source(k)
        source, obs, e = inputs(k)
        blocks = [block(source, obs, i, j) for i in range(3) for j in range(2)]
        dst = produce(k, blocks)
        before, after = models.inspect(k), models.inspect(k, dst)
        for metric in ("total_mac", "conv_mac", "matmul_mac", "nodes"):
            if before[metric] != after[metric]:
                raise ValueError("Changed graph cost")
        changed = audit(src, dst) if digest(src) != digest(dst) else []
        if any(not key.startswith("detect.reg_preds.") for key in changed):
            raise ValueError("Unexpected changes")
        evidence = check(k, blocks)
        report[k] = {
            **e,
            "canvas": obs.tolist(),
            "blocks": blocks,
            "parity": evidence,
            "base": before,
            "output": after,
            "changes": changed,
            "abstain": not changed,
        }
        print(k, len(changed), evidence, flush=True)
        gc.collect()
    save(
        LOCK,
        {
            "code": digest(__file__),
            "parent": digest(cal.LOCK),
            "models": report,
            "jacobian": score,
            "scope": "Exploratory 17-bin extension on two official larger releases, separate from the 26-model panel. Identical same-family exclusions, 160 source-calibrated frames followed by 160 unlabelled frames, full-precision 640 graph. Test accuracy not used for selection.",
        },
        once=True,
    )


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "check":
        print(verify_extension())
    else:
        print(read(LOCK)["jacobian"])
