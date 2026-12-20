"""Confirm center-only correction on three new cohorts; never select by score."""

import json
from time import perf_counter

import numpy as np

from experiments.direction.metrics import bootstrap
from experiments.direction.verify_results import direct
from experiments.robust.data import digest

from .build import audit, verify
from .common import HERE, OUT, ZERO, finish, save
from .confirm_data import PLAN, P, images, table, truth
from .evaluate import diff, measure
from .registry import ADAPTERS, FILES, LOCK, family, variants

SEAL = OUT / "confirm_lock.json"


def chosen(state):
    result = {}
    for k in sorted(FILES):
        g = family(k)
        if g == "YOLOv5":
            continue
        cost = state["models"][k]["before"]["conv_mac"]
        if g not in result or cost < result[g][0]:
            result[g] = (cost, k)
    if len(result) != 7:
        raise ValueError(result)
    return [k for _, k in sorted(result.values())]


def bind():
    state = verify()
    keys = chosen(state)
    t = variants()["shift"]
    files = [
        HERE / k for k in ["confirm.py", "confirm_data.py", "confirm.json", "novel.py"]
    ]
    files += [P / (s + ".json") for s in PLAN["sets"]]
    record = {
        "base": digest(LOCK),
        "files": {f.name: digest(f) for f in files},
        "theta": t.tolist(),
        "models": {},
    }
    for s, n in PLAN["sets"].items():
        if len(table(s)) != n:
            raise ValueError(s)
    for k in keys:
        dest = P / (k + ".onnx")
        if not SEAL.exists():
            ADAPTERS[k].compile_model(k, t, dest)
        if digest(FILES[k]) != state["models"][k]["before"]["sha256"]:
            raise ValueError(k)
        record["models"][k] = {"changed": audit(FILES[k], dest), "sha256": digest(dest)}
    if SEAL.exists():
        if json.loads(SEAL.read_text()) != record:
            raise ValueError("Confirmation lock mismatch")
    else:
        if (OUT / "confirm_results.json").exists():
            raise ValueError("Already scored")
        save(SEAL, record)
    return keys


def collect(k, s, frames):
    f = P / f"{k}_{s}.npz"
    auth = f.with_suffix(".ok")
    if auth.is_file():
        if auth.read_text() != digest(SEAL) + digest(f):
            raise ValueError("Modified cache")
        return
    a = ADAPTERS[k]
    base = a.capture(k, True)
    direct_shift = a.capture(k, True, path=P / (k + ".onnx"))
    z = variants()["zero"]
    store = {label: [] for label in ["base", "shift", "full_replay"]}
    for im in frames.values():
        raw = base(im)
        store["base"].append(finish(a.replay(k, raw, ZERO))[:, :5])
        store["shift"].append(finish(a.replay(k, direct_shift(im), ZERO))[:, :5])
        store["full_replay"].append(finish(a.replay(k, raw, z))[:, :5])
    np.savez(
        f,
        names=list(frames),
        **{label: np.concatenate(v) for label, v in store.items()},
        **{label + "_n": list(map(len, v)) for label, v in store.items()},
    )
    auth.write_text(digest(SEAL) + digest(f))


def score(k, s, gt, draw):
    ap = {}
    result = {}
    with np.load(P / f"{k}_{s}.npz") as f:
        for label in ("base", "shift", "full_replay"):
            rows = dict(
                zip(
                    f["names"].tolist(),
                    np.split(f[label], f[label + "_n"][:-1].cumsum()),
                    strict=True,
                )
            )
            r = direct(rows, gt)
            ap[label] = measure(rows, gt, draw)
            np.testing.assert_allclose(ap[label][0], r["ap50"], atol=1.0e-9, rtol=0)
            r["ap75"] = float(measure(rows, gt, cut=0.75)[0])
            result[label] = r
    delta = 100 * (ap["shift"] - ap["base"])
    gap = 100 * (ap["shift"] - ap["full_replay"])
    result["vs_base"] = diff(delta)
    result["vs_full_replay"] = diff(gap)
    return result, delta, gap


def summarize(rows):
    x = np.mean(rows, axis=0)
    return {
        "pp": float(x[0]),
        "ci95": np.quantile(x[1:], [0.025, 0.975]).tolist(),
        "lower3": float(np.quantile(x[1:], 0.05 / 3)),
    }


def run():
    keys = bind()
    start = perf_counter()
    for s in PLAN["sets"]:
        frames = dict(images(s))
        for k in keys:
            collect(k, s, frames)
            print(s, k, round(perf_counter() - start, 1), flush=True)
        del frames
    panels = {}
    for s in PLAN["sets"]:
        gt = truth(s)
        draws = bootstrap(len(gt))
        arms = {}
        vs_base = []
        gap = []
        for k in keys:
            arms[k], d, g = score(k, s, gt, draws)
            vs_base.append(d)
            gap.append(g)
        panels[s] = {
            "models": arms,
            "shift_vs_base": summarize(vs_base),
            "shift_vs_full_replay": summarize(gap),
            "count": len(gt),
            "empty": sum(len(b) == 0 for b, _ in gt.values()),
            "faces": int(sum(m.sum() for _, m in gt.values())),
        }
        print(s, panels[s]["shift_vs_base"], flush=True)
    save(
        OUT / "confirm_results.json",
        {
            "lock": digest(SEAL),
            "panels": panels,
            "passed": all(v["shift_vs_base"]["lower3"] > 0 for v in panels.values()),
        },
    )


if __name__ == "__main__":
    run()
