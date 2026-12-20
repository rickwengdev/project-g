"""Immutable head choices and replayable refusal records."""

import json
import sys
from time import sleep

import numpy as np
import onnx

from experiments.l4.common import ZERO

from . import cert, peers, responses
from .common import BASE, HERE, OUT, digest, save
from .models import FILES

PLAN = json.loads((HERE / "protocol.json").read_text())
METHODS = ("cert", "field", "real")
LOCK = OUT / "freeze.json"


def materialize(key, kind):
    if kind == "cert":
        graph = onnx.load(FILES[key], load_external_data=False)
        t, r = cert.propose(key, graph)
        if not cert.verify(key, graph, t, r):
            raise ValueError((key, kind, "proof"))
        return r
    return peers.fit(key, kind)[2]


def proof(key, kind):
    return OUT / "decisions" / f"{key}_{kind}.json"


def run(wait):
    if LOCK.exists():
        raise FileExistsError(LOCK)
    pending = {(k, kind) for k in FILES for kind in METHODS}
    while pending:
        ready = [
            (k, a)
            for k, a in sorted(pending)
            if a == "cert"
            or all(
                responses.result(z, a).with_suffix(".ok").exists()
                for z in [k, *peers.peers(k)]
            )
        ]
        if not ready:
            if not wait:
                raise FileNotFoundError(pending)
            sleep(4)
            continue
        for k, a in ready:
            p = proof(k, a)
            r = materialize(k, a)
            if p.exists() and json.loads(p.read_text()) != r:
                raise ValueError(f"Prior record changed: {p.name}")
            save(p, r)
            pending.remove((k, a))
            print(k, a, int(np.count_nonzero(r["theta"])), len(pending), flush=True)


def variants(k):
    rules = {"base": ZERO.copy()}
    previous = json.loads((BASE / "reports/adapt/freeze.json").read_text())[
        "models"
    ].get(k)
    if previous:
        if previous["before"]["sha256"] != digest(FILES[k]):
            raise ValueError("Prior baseline mismatch")
        rules.update(
            prev_pure=np.asarray(previous["parameters"]["pure"]),
            prev_transfer=np.asarray(previous["parameters"]["adapt"]),
        )

    def axis(t, j):
        x = ZERO.copy()
        x[:, [j, 2 + j]] = t[:, [j, 2 + j]]
        return x

    for kind in METHODS:
        r = json.loads(proof(k, kind).read_text())
        t = np.asarray(r["theta"], "d")
        rules["raw_cert" if kind == "cert" else kind + "_raw"] = np.asarray(
            r["raw"], "d"
        )
        rules[kind + "_x"] = axis(t, 0)
        rules[kind + "_y"] = axis(t, 1)
        if kind != "cert":
            rules[kind + "_center"] = t * [1, 1, 0, 0, 0]
            rules[kind + "_scale"] = t * [0, 0, 1, 1, 0]
        rules[kind] = t
    u, v = rules["field"], rules["real"]
    rules["both_agree"] = np.where(
        u * v > 0, np.sign(u) * np.minimum(abs(u), abs(v)), 0.0
    )
    rules["flipped_field"] = -u
    if set(rules) - set(PLAN["arms"]) or any(
        (t.shape != (3, 5) or not np.isfinite(t).all()) for t in rules.values()
    ):
        raise ValueError("Unexpected rule")
    return {name: rules[name] for name in PLAN["arms"] if name in rules}


def validate(k, kind, deep=False):
    r = json.loads(proof(k, kind).read_text())
    t = np.asarray(r["theta"])
    if kind == "cert":
        return cert.verify(k, onnx.load(FILES[k]), t, r)
    if not peers.verify(k, kind, t, r):
        return False
    return not deep or r == materialize(k, kind)


if __name__ == "__main__":
    run("--wait" in sys.argv)
