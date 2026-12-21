"""Paired measurement for two independent, heavier DFL17 ONNX releases."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from experiments.frontier.wider_ap import annotations
from experiments.selective.heavy import job, models
from experiments.selective.public import catalog, pg_metrics, pg_models, results
from experiments.selective.public.pg_models import sha

from .. import cloud
from ..common import digest, read, save
from . import calibrate as cal
from . import heavier
from . import public_report as pub

METHODS = (*pg_models.METHODS, "folded")


def files():
    new = read(heavier.LOCK)
    if new["parent"] != digest(cal.LOCK) or new["code"] != digest(heavier.__file__):
        raise ValueError("Different projector")
    bundle, meta = job.packet(boxes=True)
    del bundle["public.json"]
    source = bundle["pg_models.py"]
    original = b'METHODS = ("cert", "field", "real")'
    if source.count(original) != 1:
        raise ValueError("Physical executor changed")
    bundle["pg_models.py"] = source.replace(
        original, b'METHODS = ("cert", "field", "real", "folded")'
    )
    meta["protocol"].update(
        method_order=list(METHODS),
        lock=digest(heavier.LOCK),
        parent=job.LOCK,
        artifacts={n: sha(b) for n, b in catalog.scoring_files().items()},
    )
    meta["protocol"]["artifacts"]["pg_models.py"] = sha(bundle["pg_models.py"])
    meta["protocol_sha256"] = sha(catalog.canonical(meta["protocol"]))
    for k, r in new["models"].items():
        current = meta["models"][k]
        original = models.source(k).read_bytes()
        output = heavier.artifact(k).read_bytes()
        if (
            sha(original) != current["base"]["sha256"]
            or sha(output) != r["output"]["sha256"]
            or r["abstain"]
        ):
            raise ValueError("Unexpected head state")
        item = {"abstain": False, "changes": r["changes"], "sha256": sha(output)}
        delta = catalog._changes(item, original, output)
        name = k + "_delta17.xor"
        item.update(patch=name, patch_sha256=sha(delta))
        bundle[name] = delta
        current["folded"] = item
        # Local recovery on the unmodified library, using an active arm slot.
        mock = {**current, "cert": item}
        if pg_models.physical(mock, "cert", original, bundle.__getitem__) != output:
            raise ValueError("Remote projection would not be identical")
    bundle["public.json"] = catalog.canonical(meta)
    return bundle


def report(folder):
    folder = Path(folder).resolve()
    if not folder.is_relative_to(cloud.DATA.resolve()):
        raise ValueError("Unknown job")
    bundle = files()
    with ZipFile(folder / "job.zip") as z:
        if set(z.namelist()) != bundle.keys() or not all(
            z.read(n) == x for n, x in bundle.items()
        ):
            raise ValueError("Modified inputs")
    spec = json.loads(bundle["public.json"])
    names, count = results.references()
    sampler = pg_metrics.Sampler(names, count, "event", pub.DRAWS, pub.SEED)
    gt = annotations()
    if list(gt) != names:
        raise ValueError("Frame order")
    with ZipFile(folder / "results.zip") as z:
        meta = json.loads(z.read("receipt.json"))
        if (
            meta["manifest_sha256"] != sha(bundle["public.json"])
            or meta["protocol_sha256"] != spec["protocol_sha256"]
            or meta["status"] != "complete"
            or set(meta["completed"]) != set(models.KEYS)
            or not meta["boxes"]
            or meta["order_sha256"] != pg_metrics.key_hash(names)
        ):
            raise ValueError("Job not complete or incorrect")
        results.check_env(meta["backend"])
        profile = {}
        keys = set()
        for k, r in meta["completed"].items():
            e = spec["models"][k]
            legacy = {
                **r,
                "arms": {a: t for a, t in r["arms"].items() if a != "folded"},
            }
            results.validate_pair(e, legacy, z.read, names, count, True)
            keys.add(r["input_sha256"])
            if set(r["arms"]) != {"base", *METHODS}:
                raise ValueError("Unexpected output")
            estimates = {}
            for a, s in r["arms"].items():
                if not s["physical"]:
                    continue
                if a == "folded":
                    exec_cfg = s["execution"]
                    if (
                        s["sha256"] != e[a]["sha256"]
                        or s["inferences"] != len(names)
                        or s["input_sha256"] != r["input_sha256"]
                        or exec_cfg["batch"] != 1
                        or exec_cfg["tf32"]
                        or not exec_cfg["deterministic_compute"]
                        or exec_cfg["provider"] != "CUDAExecutionProvider"
                        or exec_cfg["input_dtype"] != "float32"
                        or s["evidence"] != k + "_" + a + ".npz"
                    ):
                        raise ValueError("Invalid deployment")
                raw = z.read(s["evidence"])
                if sha(raw) != s["evidence_sha256"]:
                    raise ValueError("Wrong payload")
                data = pg_metrics.unpack(raw, True)
                if a == "folded":
                    results.check_full(data, names, s)
                    results._scores(pg_metrics.summarize(data, count), s["summary"])
                estimates[a] = data
            model = read(heavier.LOCK)["models"][k]
            for a in ("constant4", "worst4"):
                p = pub.recover(estimates["base"], names)
                table = np.tile(model[a], (4, 1))
                corrected = {i: cal.old.apply(q, table) for i, q in p.items()}
                estimates[a] = pub.candidates(corrected, list(gt.values()))
            samples = {
                a: 100 * np.stack([sampler.sample(t, v) for v in (50, 75)], axis=1)
                for a, t in estimates.items()
            }
            points = {a: t[0].tolist() for a, t in samples.items()}
            pairs = [("folded", a) for a in samples if a != "folded"] + [
                ("constant4", "base")
            ]
            profile[k] = pub.summarize(
                {k: points}, {k: samples}, {k: e["family"]}, tuple(samples), pairs
            )
            print("verified", k, points, flush=True)
        if len(keys) != 1:
            raise ValueError("Preprocessing mismatch")
    save(
        heavier.REPORT / "measurement.json",
        {
            "lock": digest(heavier.LOCK),
            "job": folder.name,
            "receipt": meta,
            "packet": digest(folder / "job.zip"),
            "archive": digest(folder / "results.zip"),
            "data": profile,
            "scope": "Additional two releases using 17 distance bins; not pooled with the previous 26. Paired resampling by 61 events; descriptive only.",
        },
        once=True,
    )


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        bundle = files()
        print("ready", len(bundle), sum(map(len, bundle.values())))
    elif sys.argv[1] == "run":
        folder = cloud.launch(
            "larger",
            files(),
            ["pg_worker.py", "--seconds", "1450"],
            ["results.zip"],
            1650,
            catalog.PACKAGES,
        )
        report(folder)
    elif sys.argv[1] == "ingest":
        report(sys.argv[2])
    else:
        raise ValueError("Unknown command")
