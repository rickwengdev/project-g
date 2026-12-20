"""Register and seal the separate M/L extension before any public scoring."""

from __future__ import annotations

import argparse
import gc
import json
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx

from experiments.selective import responses
from experiments.selective.common import digest, save
from experiments.selective.public import catalog
from experiments.selective.public.pg_models import METHODS, active, physical, sha

from . import calibration, cert17, peers
from . import models as m
from . import verify as checks

PLAN = m.OUT / "design.json"
FREEZE = m.OUT / "freeze.json"
PATCHES = m.DATA / "deltas"


def design():
    peers.assert_same_method()
    definitions = {
        f.name: digest(f)
        for f in [
            m.HERE / (filename + ".py")
            for filename in (
                "models",
                "calibration",
                "cert17",
                "peers",
                "study",
                "verify",
            )
        ]
    }
    return {
        "version": "heavy-extension-v1",
        "parent_sha256": calibration.PARENT,
        "scope": "Separate 17-bin DFL extension. No post-score parameter selection.",
        "models": {k: m.origin(k) for k in m.KEYS},
        "files": definitions,
        "A": "Pure graph weights. response-envelope-2 with native 17-bin DFL and the actual common classification/regression cut. Only center translation, per-axis abstention.",
        "B": "384 analytic fields. Same frozen peer procedure.",
        "C": "320 WIDER train fit photos, first fixed entries, no annotations. Same peer procedure.",
        "projection": "Existing deterministic paired-edge basis with 17 instead of 16 bins. XYWH motion only. Score and landmark heads fixed.",
        "methods": list(METHODS),
        "reference": {k: peers.peers(k) for k in m.KEYS},
        "calibration": {
            s: {"count": n, "order": calibration.token(m.KEYS[0], s)["order_sha256"]}
            for s, n in calibration.COUNT.items()
        },
        "deployment": "Original native 640 square, one call, score>0.05, top 5000, greedy IoU 0.4 NMS, at most 750. Exact release reuse only for a complete abstention.",
        "evaluation": "WIDER public validation is development. No independent or blind images, no claim that certificates imply AP.",
    }


def establish():
    record = design()
    if not PLAN.exists():
        if FREEZE.exists() or (m.OUT / "decisions").exists():
            raise ValueError("Late registration")
        save(PLAN, record)
    if record != json.loads(PLAN.read_text()):
        raise ValueError("Changed protocol")
    print("design", digest(PLAN), flush=True)


def proof(k, a):
    if k not in m.KEYS or a not in METHODS:
        raise KeyError((k, a))
    return m.OUT / "decisions" / f"{k}_{a}.json"


def materialize(k, a):
    if a == "cert":
        model = onnx.load(m.source(k), load_external_data=False)
        t, r = cert17.propose(k, model)
        if not cert17.verify(k, model, t, r):
            raise ValueError("Invalid response-envelope certificate")
    else:
        if not calibration.verify(k, a):
            raise ValueError("Missing unlabelled responses")
        for key in peers.peers(k):
            if not responses.verify(key, a):
                raise ValueError("Missing fixed peer response " + key)
        _, t, r = peers.fit(k, a)
        if not peers.verify(k, a, t, r):
            raise ValueError("Unverified peer certificate")
    if t.shape != (3, 5) or t[:, 4].any() or not np.isfinite(t).all():
        raise ValueError("Scoring must stay frozen")
    return r


def decide(keys):
    establish()
    if FREEZE.exists():
        raise ValueError("Frozen")
    for k in keys:
        for a in METHODS:
            p = proof(k, a)
            r = materialize(k, a)
            if p.exists() and json.loads(p.read_text()) != r:
                raise ValueError("Changed decision")
            save(p, r)
            print(
                "decision", k, a, "axes", int(np.count_nonzero(r["theta"])), flush=True
            )
            gc.collect()


def variants(k):
    v = {"base": m.ZERO.copy()}
    for a in METHODS:
        r = json.loads(proof(k, a).read_text())
        t = np.asarray(r["theta"], "d")
        v["raw_cert" if a == "cert" else a + "_raw"] = np.asarray(r["raw"], "d")
        v[a + "_x"] = t * [1, 0, 1, 0, 0]
        v[a + "_y"] = t * [0, 1, 0, 1, 0]
        if a != "cert":
            v[a + "_center"] = t * [1, 1, 0, 0, 0]
            v[a + "_scale"] = t * [0, 0, 1, 1, 0]
        v[a] = t
    u, b = v["field"], v["real"]
    v["both_agree"] = np.where(u * b > 0, np.sign(u) * np.minimum(abs(u), abs(b)), 0.0)
    v["flipped_field"] = -u
    return v


def _validate_bound(k, r, a):
    if materialize(k, a) != r:
        raise ValueError("Decision cannot be independently regenerated")
    return np.asarray(r["theta"], "d")


def _check_deployed(k, theta, path, batch, raw):
    net = m.capture(k, path, coreml=True)
    errors = np.zeros(2)
    count = 0
    mismatches = 0
    for x, (_, image) in zip(raw, batch, strict=True):
        a = m.replay(k, x, theta)
        b = m.replay(k, net(image))
        if len(a) != len(b):
            mismatches += 1
            continue
        count += len(b)
        errors = np.maximum(errors, checks.compare(a, b))
    if mismatches > 1 or count == 0 or errors[0] > 0.05 or errors[1] > 0.0002:
        raise ValueError(
            ("Parity against actual deployment failed", k, mismatches, count, errors)
        )
    return {
        "images": len(batch),
        "admitted": count,
        "different_counts": mismatches,
        "max_xywh_score": errors.tolist(),
        "runtime": net.metadata,
    }


def _prepare(k):
    rules = {}
    provenance = {}
    for a in METHODS:
        p = proof(k, a)
        r = json.loads(p.read_text())
        rules[a] = _validate_bound(k, r, a)
        provenance[a] = digest(p)
    source = m.source(k)
    original = m.inspect(k, source)
    batch = list(islice(responses.images("real"), 6))
    cache = calibration.load(k, "real")
    raw = [cache[name].copy() for name, _ in batch]
    del cache
    entry = {
        "key": k,
        "family": "YOLOv6",
        "decoder": "meituan",
        "mode": "rgb",
        "source": m.origin(k),
        "before": original,
        "base": {"sha256": m.SHA[k]},
        "proofs": provenance,
        "theta": {a: t.tolist() for a, t in variants(k).items()},
        "conv_mac": original["conv_mac"],
        "total_mac": original["total_mac"],
        "baseline_parity": _check_deployed(k, m.ZERO, source, batch, raw),
        "responses": {s: digest(calibration.result(k, s)) for s in calibration.COUNT},
    }
    PATCHES.mkdir(exist_ok=True, parents=True)
    for a, t in rules.items():
        if not t.any():
            entry[a] = {"sha256": m.SHA[k], "abstain": True, "changes": []}
            continue
        if calibration.usage() + m.BYTES[k] + 8_000_000 > calibration.BUDGET:
            raise ValueError(
                "Insufficient heavy disk allocation for a temporary deployment graph"
            )
        with TemporaryDirectory(dir=m.DATA) as tmp:
            path = m.compiled(k, t, Path(tmp) / "output.onnx")
            after = m.inspect(k, path)
            if any(
                original[s] != after[s]
                for s in (
                    "nodes",
                    "conv",
                    "convtranspose",
                    "all_shape_digest",
                    "conv_mac",
                    "matmul_mac",
                    "total_mac",
                    "file_bytes",
                )
            ):
                raise ValueError("Budget or topology changed")
            before = onnx.load(source, load_external_data=False)
            edited = onnx.load(path, load_external_data=False)
            names = []
            for x, y in zip(
                before.graph.initializer, edited.graph.initializer, strict=True
            ):
                if x == y:
                    continue
                if not x.name.startswith("detect.reg_preds."):
                    raise ValueError("Score or other layer changed")
                np.testing.assert_array_equal(
                    onnx.numpy_helper.to_array(x)[m.NREG :],
                    onnx.numpy_helper.to_array(y)[m.NREG :],
                )
                names.append(x.name)
            del before, edited
            change = {
                "abstain": False,
                "sha256": after["sha256"],
                "changes": names,
                "cost": after,
                "patch": f"{k}_{a}.xor",
            }
            delta = catalog._changes(change, source.read_bytes(), path.read_bytes())
            change["patch_sha256"] = sha(delta)
            (PATCHES / change["patch"]).write_bytes(delta)
            change["parity"] = _check_deployed(k, t, path, batch, raw)
            entry[a] = change
        gc.collect()
    for a in active(entry):
        physical(
            entry, a, source.read_bytes(), lambda name: (PATCHES / name).read_bytes()
        )
    return entry


def seal():
    establish()
    if FREEZE.exists():
        raise ValueError("Already sealed")
    entries = {}
    for key in m.KEYS:
        rec = _prepare(key)
        save(m.OUT / "prep" / (key + ".json"), rec)
        entries[key] = rec
        print("prepared", key, active(rec), flush=True)
    save(
        FREEZE,
        {
            "design_sha256": digest(PLAN),
            "parent": calibration.PARENT,
            "models": entries,
        },
    )
    print("sealed", digest(FREEZE), flush=True)


def verify():
    if (
        not FREEZE.exists()
        or not PLAN.exists()
        or json.loads(PLAN.read_text()) != design()
    ):
        raise ValueError("Unsealed heavy models")
    record = json.loads(FREEZE.read_text())
    if (
        record["design_sha256"] != digest(PLAN)
        or record["parent"] != calibration.PARENT
        or set(record["models"]) != set(m.KEYS)
    ):
        raise ValueError("Registration mismatch")
    for key, entry in record["models"].items():
        if entry["base"]["sha256"] != digest(m.source(key)):
            raise ValueError("Base changed")
        for a in METHODS:
            if entry["proofs"][a] != digest(proof(key, a)):
                raise ValueError("Certificate changed")
            if entry[a]["abstain"]:
                if entry[a]["sha256"] != entry["base"]["sha256"] or entry[a]["changes"]:
                    raise ValueError("Incorrect refusal")
            elif entry[a]["patch_sha256"] != digest(PATCHES / entry[a]["patch"]):
                raise ValueError("Delta changed")
        for s in calibration.COUNT:
            if entry["responses"][s] != digest(calibration.result(key, s)):
                raise ValueError("Calibration changed")
    return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=("design", "decide", "seal", "verify"))
    cli.add_argument("--keys", nargs="+", choices=m.KEYS, default=m.KEYS)
    args = cli.parse_args()
    if args.command == "decide":
        decide(args.keys)
    else:
        {"design": establish, "seal": seal, "verify": verify}[args.command]()
