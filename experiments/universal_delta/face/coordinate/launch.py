"""Run a byte-matched mediation study, separating four counterfactuals."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from experiments.frontier.wider_ap import LEVELS
from experiments.selective.public import catalog, pg_metrics, pg_models, results

from ... import cloud
from ...common import digest, read, save
from .. import calibrate as cal
from .. import public_report as pub
from .. import wider
from . import layout, prepare, worker

HERE = Path(__file__).parent
STORE = prepare.WORK / "study"
REPORT = prepare.REPORT
ARMS = worker.ARMS


def spec_for(keys):
    lock = read(prepare.LOCK)
    if (
        lock["parent"] != digest(cal.LOCK)
        or lock["layout"] != digest(layout.__file__)
        or lock["prepare"] != digest(prepare.__file__)
    ):
        raise ValueError("Different compiler")
    files = wider.make(keys)
    spec = json.loads(files.pop("public.json"))
    for k in keys:
        e = spec["models"][k]
        new = lock["models"][k]
        r = read(wider.WORK / k / "record.json")["result"]
        if new["source"] != e["base"]["sha256"]:
            raise ValueError("Not the same original")
        e["coordinate"] = new
        e["traces"] = {a: t["prediction_sha256"] for a, t in r["arms"].items()}
        e["expected"] = {
            "base": new["source"],
            "folded": e["folded"]["sha256"],
            "average": new["mean"]["output"],
            "relocated": new["output"],
        }
    for dest, source in [("layout.py", "layout.py"), ("intervention.py", "worker.py")]:
        files[dest] = (HERE / source).read_bytes()
        spec["protocol"]["artifacts"][dest] = pg_models.sha(files[dest])
    spec["protocol"].update(intervention=digest(prepare.LOCK), arm_order=list(ARMS))
    spec["protocol_sha256"] = pg_models.sha(catalog.canonical(spec["protocol"]))
    files["public.json"] = catalog.canonical(spec)
    return files


def validate(folder):
    job = Path(folder).resolve()
    if not job.is_relative_to(cloud.DATA.resolve()):
        raise ValueError("Invalid folder")
    with ZipFile(job / "job.zip") as z:
        packet = z.read("public.json")
        cfg = json.loads(packet)
        rebuilt = spec_for(cfg["order"])
        if set(z.namelist()) != set(rebuilt) or any(
            z.read(n) != blob for n, blob in rebuilt.items()
        ):
            raise ValueError("Local packet drift")
    names, counts = results.references()
    with ZipFile(job / "results.zip") as z:
        meta = json.loads(z.read("receipt.json"))
        if (
            meta["manifest_sha256"] != pg_models.sha(packet)
            or meta["protocol_sha256"] != cfg["protocol_sha256"]
            or meta["order_sha256"] != pg_metrics.key_hash(names)
            or meta["requested"] != cfg["order"]
            or not set(meta["completed"]) <= set(cfg["order"])
        ):
            raise ValueError("Changed execution")
        results.check_env(meta["backend"])
        for k, item in meta["completed"].items():
            spec = cfg["models"][k]
            old = read(wider.WORK / k / "record.json")["result"]
            if (
                item["fingerprint"] != old["input_sha256"]
                or set(item["arms"]) != set(ARMS)
                or set(item["weights"]) != set(spec["expected"])
            ):
                raise ValueError("Incomplete or different images")
            for a, v in item["weights"].items():
                b = v["execution"]
                if (
                    spec["expected"][a] != v["sha"]
                    or v["images"] != len(names)
                    or not b["deterministic_compute"]
                    or b["provider"] != "CUDAExecutionProvider"
                    or b["batch"] != 1
                    or b["tf32"]
                    or b["input_dtype"] != "float32"
                ):
                    raise ValueError("Invalid inference")
            folder = STORE / k
            folder.mkdir(parents=True, exist_ok=True)
            for a, evidence in item["arms"].items():
                raw = z.read(f"{k}_{a}.npz")
                if pg_models.sha(raw) != evidence["sha"]:
                    raise ValueError("Prediction drift")
                if (
                    a in ("base", "folded")
                    and evidence["trace"] != old["arms"][a]["prediction_sha256"]
                ):
                    raise ValueError("Earlier output does not match")
                data = pg_metrics.unpack(raw, True)
                results._scores(pg_metrics.summarize(data, counts), evidence["scores"])
                results.check_full(
                    data,
                    names,
                    {
                        "prediction_sha256": evidence["trace"],
                        "summary": evidence["scores"],
                    },
                )
                path = folder / (a + ".npz")
                if path.exists() and digest(path) != evidence["sha"]:
                    raise ValueError("Refuse to replace")
                path.write_bytes(raw)
            save(
                folder / "record.json",
                {
                    "job": job.name,
                    "item": item,
                    "lock": digest(prepare.LOCK),
                    "worker": digest(worker.__file__),
                },
                once=True,
            )
            print(
                "verified",
                k,
                "max px",
                item["fixed_error"]["max"],
                "displaced",
                item["fixed_vs_ideal"]["images"],
                flush=True,
            )
    save(
        REPORT / (job.name + ".json"),
        {
            "receipt": meta,
            "packet": digest(job / "job.zip"),
            "archive": digest(job / "results.zip"),
        },
        once=True,
    )
    if meta["failed"]:
        raise RuntimeError(str(meta["failed"]))


def summarize():
    keys = read(prepare.LOCK)["models"]
    names, counts = results.references()
    sampler = pg_metrics.Sampler(names, counts, "event", pub.DRAWS, pub.SEED)
    control = read(pub.REPORT / "post.json")
    families = {k: v["family"] for k, v in read(cal.LOCK)["models"].items()}
    draws = {}
    points = {}
    engineering = {}
    for k in keys:
        folder = STORE / k
        record = read(folder / "record.json")
        if record["lock"] != digest(prepare.LOCK) or record["worker"] != digest(
            worker.__file__
        ):
            raise ValueError("Outdated evidence")
        evidence = record["item"]
        engineering[k] = {
            a: b
            for a, b in evidence.items()
            if a not in ("weights", "arms", "fingerprint")
        }
        scores = {}
        for arm in ARMS:
            d = (folder / (arm + ".npz")).read_bytes()
            if pg_models.sha(d) != evidence["arms"][arm]["sha"]:
                raise ValueError("Results changed")
            data = pg_metrics.unpack(d, True)
            scores[arm] = 100 * np.stack(
                [sampler.sample(data, i) for i in (50, 75)], axis=1
            )
        with np.load(pub.WORK / (k + ".npz"), allow_pickle=False) as cache:
            for a, b in [("canonical", "canvas4"), ("base", "base")]:
                np.testing.assert_allclose(scores[a], cache[b], atol=1.0e-8, rtol=0)
                np.testing.assert_allclose(
                    scores[a][0], control["models"][k][b], atol=1.0e-8, rtol=0.0
                )
            scores["constant4"] = cache["constant4"]
        draws[k] = scores
        points[k] = {a: v[0].tolist() for a, v in scores.items()}
        print("agreed", k, flush=True)
    pairs = [
        ("folded", "base"),
        ("canonical", "base"),
        ("average", "base"),
        ("relocated", "base"),
        ("folded", "average"),
        ("canonical", "constant4"),
        ("frozen_members", "canonical"),
        ("folded", "frozen_members"),
        ("ideal_before", "canonical"),
        ("relocated", "ideal_before"),
        ("relocated", "folded"),
        ("relocated", "constant4"),
        ("relocated", "average"),
    ]
    output = pub.summarize(points, draws, families, (*ARMS, "constant4"), pairs)
    t = output["paired"]
    for a, b in [("folded", "base"), ("canonical", "base")]:
        np.testing.assert_allclose(
            t[f"{a}-{b}"]["delta_pp"],
            np.array(output["mean"][a]) - output["mean"][b],
            atol=1.0e-8,
        )
    save(
        REPORT / "results.json",
        {
            "compiler": digest(prepare.LOCK),
            "worker": digest(worker.__file__),
            "scope": "Post-hoc family-equal WIDER. Same candidate scores before NMS, exact source and old folded prediction hashes. All cases are counted. Local and remote AP agree on all boxes. Relocation includes changes to decoder constants and offsets; static DFL size tables use extra storage. Not a pure learned-weight edit.",
            "levels": LEVELS,
            "engineering": engineering,
            **output,
        },
        once=True,
    )


def run(shard, prepare_only=False):
    candidates = read(prepare.LOCK)["models"]
    order = catalog.selection(catalog.freeze(), None, shard)
    keys = [
        k for k in order if k in candidates and not (STORE / k / "record.json").exists()
    ]
    if not keys:
        print("Queue empty")
        return
    files = spec_for(keys)
    print("packet", keys, sum(map(len, files.values())), flush=True)
    if not prepare_only:
        folder = cloud.launch(
            "coords" + shard.replace("/", "of"),
            files,
            ["intervention.py", "--seconds", "3450"],
            ["results.zip"],
            3600,
            catalog.PACKAGES,
        )
        validate(folder)


if __name__ == "__main__":
    if sys.argv[1] == "ingest":
        validate(sys.argv[2])
    elif sys.argv[1] == "summary":
        summarize()
    elif sys.argv[1] in ("run", "prepare"):
        run(sys.argv[2], sys.argv[1] == "prepare")
    else:
        raise ValueError("Unexpected command")
