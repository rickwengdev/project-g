"""Descriptive WIDER validation, with direct inference for the headline comparisons."""

import json

import numpy as np

from experiments.frontier.wider_ap import cached, evaluate
from experiments.single.audit import verify_graph
from experiments.single.dataset import names
from experiments.single.head import decode, explicit, fold, layout, load_graph

from .base import KEY, OUT, ROOT
from .metrics import wider


def read(name):
    with np.load(ROOT / f"{name}.npz") as f:
        return dict(f)


def replays():
    with np.load(ROOT / "maps.npz") as f:
        arms = dict(f)
    src = load_graph(KEY)
    _, scales = layout(src)
    aliases = {}
    unique = []
    for k, op in arms.items():
        verify_graph(src, fold(KEY, op))
        alias = next((other for other in unique if np.array_equal(arms[other], op)), None)
        aliases[k] = alias or k
        if not alias:
            unique.append(k)
    data = {k: {} for k in unique}
    for i, name in enumerate(names("val")):
        with np.load(ROOT / "val" / f"{i:04}.npz") as f:
            idx = f["idx"]
            x = np.pad(f["raw"], ((0, 0), (0, 20)))
            params = f["params"]
        for arm in unique:
            adjusted = explicit(x, idx, scales, arms[arm])
            data[arm][name] = decode(adjusted, idx, params)
    for k, rows in data.items():
        np.savez(ROOT / f"replay_{k}.npz", **rows)
    (ROOT / "aliases.json").write_text(json.dumps(aliases, indent=2))


def report():
    aliases = json.loads((ROOT / "aliases.json").read_text())
    headline = {
        "stock": KEY + "_640",
        "start": None,
        "selected": None,
        "yolo5m": None,
        "yolo11m": None,
        "scrfd34": "scrfd34_640",
        "scrfd10": "scrfd10_640",
        "retina50": "retina50_640",
    }
    error = {}

    def stream():
        for k, source in headline.items():
            pred = cached(source) if source else read(k + "_val")
            if k in ("stock", "start", "selected"):
                actual = evaluate(pred)
                approx = evaluate(read("replay_" + aliases[k]))
                error[k] = {level: 100 * (actual[level] - approx[level]) for level in actual}
                if max(map(abs, error[k].values())) > 0.003:
                    raise ValueError("Endpoint mismatch")
            yield k, pred
        for k in dict.fromkeys(aliases.values()):
            if k not in headline:
                yield k, read("replay_" + k)

    summary = wider(stream(), tuple(k for k in headline if k != "selected"))
    for k, v in aliases.items():
        summary["results"][k] = summary["results"][v]
    summary.update(aliases=aliases, direct_minus_replay_pp=error, direct=list(headline))
    (OUT / "wider.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    if "--report" in sys.argv:
        report()
    else:
        replays()
