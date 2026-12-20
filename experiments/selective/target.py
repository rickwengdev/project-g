"""Additional predeclared engineering targets. Never included in the primary sample."""

import sys
from time import perf_counter

import numpy as np
import onnx
from scipy.special import expit

from experiments.frontier.runtime import Session
from experiments.l4 import anchors
from experiments.l4.anchors import _pack, prepare
from experiments.l4.common import ZERO, finish

from . import peers, responses
from .common import OUT, ROOT, digest, save
from .frontier import yv2
from .models import family

WORK = ROOT / "additional"
REPORT = OUT / "additional"
KEYS = ("yv2", "slim1")


def src(k):
    if k == "yv2":
        return yv2.source(k)
    return ROOT / "compact" / f"{k}.onnx"


def replay(k, x, t=ZERO):
    if k == "yv2":
        return yv2.replay(k, x, t)
    return anchors.replay("y7", x, t)


def capture(k, file=None, coreml=True):
    if k == "yv2":
        return yv2.capture(k, coreml, path=file)
    net = Session("y7", 640, coreml, file=src(k) if file is None else file)

    def predict(im):
        blob, scale = prepare(im)
        return _pack(scale, net.run(blob))

    return predict


def compile_graph(k, theta, dest):
    if not theta.any():
        return src(k)
    if k == "yv2":
        return yv2.compile_model(k, theta, dest)
    from onnx import numpy_helper as nh

    from experiments.adapt import project

    m = onnx.load(src(k))
    params = {x.name: x for x in m.graph.initializer}
    gain, bias, cross = project._anchor_map("y7", np.asarray(theta, "d").tobytes())
    for i in range(3):
        for suffix in ("weight", "bias"):
            param = params[f"head{i}.{suffix}"]
            old = nh.to_array(param)
            v = old.astype("d").reshape(3, 6, -1)
            for a in range(3):
                mat = np.diag(gain[i, a])
                mat[0, 2], mat[1, 3] = cross[i, a]
                v[a, :5] = mat @ v[a, :5]
                if suffix == "bias":
                    v[a, :5, 0] += bias[i, a]
            param.CopyFrom(nh.from_array(v.reshape(old.shape).astype("f"), param.name))
    onnx.checker.check_model(m)
    onnx.save(m, dest)
    return dest


def build_probes(k):
    net = capture(k)
    for d in responses.COUNT:
        folder = WORK / k
        folder.mkdir(parents=True, exist_ok=True)
        f = folder / f"probe_{d}.npz"
        if f.exists():
            if f.with_suffix(".ok").read_text() != digest(src(k)) + " " + digest(f):
                raise ValueError(f)
            continue
        t = perf_counter()
        names = []
        arrays = []
        for name, im in responses.images(d):
            a = net(im)
            if k == "yv2":
                a = a[a[:, 4] > 0.05]
            names.append(name)
            arrays.append(a)
        np.savez(
            f, names=names, raw=np.concatenate(arrays), counts=list(map(len, arrays))
        )
        f.with_suffix(".ok").write_text(digest(src(k)) + " " + digest(f))
        print(k, d, len(names), round(perf_counter() - t, 2), flush=True)


def record(k, d):
    f = WORK / k / f"probe_{d}.npz"
    if f.with_suffix(".ok").read_text() != digest(src(k)) + " " + digest(f):
        raise ValueError("Invalid probes")
    with np.load(f) as z:
        return dict(
            zip(
                z["names"].tolist(),
                np.split(z["raw"], z["counts"][:-1].cumsum()),
                strict=True,
            )
        )


def samples(k, s):
    held = "YOLOv5" if k == "yv2" else "YOLOv7"
    pool = [j for j in peers.REFERENCES if family(j) != held]
    data = record(k, s)
    references = [peers.reference(j, s) for j in pool]
    rows = []
    for i, (name, x) in enumerate(data.items()):
        a = replay(k, x)
        if not len(a):
            continue
        indices = (
            np.arange(len(a))
            if k == "yv2"
            else np.flatnonzero(expit(x[:, 11]) * expit(x[:, 12]) > 0.05)
        )
        if len(indices) != len(a):
            raise ValueError("Sparse IDs")
        boxes = a.copy()
        boxes[:, 5] = np.arange(len(a))
        b = finish(boxes)
        ids = b[(b[:, 4] >= peers.POINT) & (b[:, 2:4] >= 1).all(1), 5].astype(int)
        p = a[ids]
        r = np.full((len(p), len(pool), 4), np.nan)
        for col, ref in enumerate(references):
            u, v = peers.mutual(p, ref[name])
            r[u, col] = peers.motion(p[u], ref[name][v])
        valid = np.isfinite(r[:, :, 0]).sum(1) >= peers.QUORUM
        if not valid.any():
            continue
        r = r[valid]
        med = np.nanmedian(r, axis=1)
        perturb = np.stack(
            [med]
            + [np.nanmedian(np.delete(r, j, axis=1), axis=1) for j in range(len(pool))]
        )
        rows.append(
            (
                np.full(valid.sum(), i),
                p[valid],
                x[indices[ids[valid]]],
                med,
                perturb.min(0),
                perturb.max(0),
            )
        )
    frame, p, x, ref, lo, hi = (np.concatenate(v) for v in zip(*rows, strict=True))
    np.testing.assert_allclose(replay(k, x), p, atol=1.0e-4, rtol=1.0e-6)
    return (
        frame,
        p,
        x,
        ref,
        lo,
        hi,
        (frame // 6) % 2 == 1 if s == "field" else frame % 2 == 1,
    ), pool


def fit(k, s):
    (ids, p, x, ref, low, high, wit), pool = samples(k, s)
    raw = ZERO.copy()
    t = ZERO.copy()
    receipt = {"held": k, "pool": pool, "method": s, "levels": []}
    for i in range(3):
        a, b = (p[:, 5] == i) & ~wit, (p[:, 5] == i) & wit
        nfit, nwit = len(np.unique(ids[a])), len(np.unique(ids[b]))
        v = {"level": i, "fit": nfit, "witness": nwit, "trials": []}
        receipt["levels"].append(v)
        if nfit:
            raw[i] = peers.proposal(peers.reduce_frame(ref[a], ids[a]))
        if min(nfit, nwit) < peers.MIN_FRAMES:
            continue
        for j in (0, 1):
            dim = [j, 2 + j]
            tol = np.column_stack(
                (
                    peers.CENTER_TOL + 0.08 / p[b, 2 + j],
                    np.full(int(b.sum()), peers.HALF_TOL),
                )
            )
            trials = []
            for active in ([1, 1], [1, 0], [0, 1]):
                for factor in (1.0, 0.5, 0.25):
                    step = ZERO.copy()
                    step[i, dim] = raw[i, dim] * active * factor
                    q = replay(k, x[b], step)
                    np.testing.assert_allclose(q[:, 4:], p[b, 4:], atol=1.0e-7)
                    move = peers.motion(p[b], q)
                    gain = peers.risk(
                        move[:, dim], low[b][:, dim] - tol, high[b][:, dim] + tol
                    )
                    gains = peers.reduce_frame(gain, ids[b])
                    bound, pivot = peers.lower(gains)
                    np.testing.assert_allclose(
                        bound, peers.independent(gains), atol=1.0e-12
                    )
                    trials.append(
                        {
                            "bound": bound,
                            "pivot": pivot,
                            "step": step[i, dim].tolist(),
                            "gains": gains.tolist(),
                        }
                    )
            best = max(trials, key=lambda z: z["bound"])
            if best["bound"] > peers.EPS:
                t[i, dim] = best["step"]
            v["trials"].append(trials)
    receipt["raw"] = raw.tolist()
    receipt["theta"] = t.tolist()
    return receipt


if __name__ == "__main__":
    k = sys.argv[1]
    if (REPORT / k / "lock.json").exists():
        raise FileExistsError(k)
    build_probes(k)
    for domain in responses.COUNT:
        r = fit(k, domain)
        save(REPORT / k / (domain + ".json"), r)
        print(domain, np.array(r["theta"]).round(5), flush=True)
