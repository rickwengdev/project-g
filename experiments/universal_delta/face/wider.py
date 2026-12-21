"""Physical paired WIDER evaluation of the new head updates on Colab.

The validated 640 public worker is used unchanged except for the set of
arm names. Model recovery restores only the pinned model and the physical
update from XOR differences of the already verified FP32 initializers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from zipfile import ZipFile

from experiments.selective import models
from experiments.selective.public import catalog, pg_metrics, results
from experiments.selective.public.pg_models import sha

from .. import cloud
from ..common import digest, read, save
from . import build
from . import calibrate as cal

WORK = cal.WORK / "wider"
REPORT = cal.REPORT / "wider"


def assets():
    files = catalog.scoring_files()
    k = "pg_models.py"
    src = files[k]
    pat = b'METHODS = ("cert", "field", "real")'
    if src.count(pat) != 1:
        raise ValueError("Unexpected scoring script")
    files[k] = src.replace(pat, b'METHODS = ("folded",)')
    protocol = catalog.definition()
    protocol.update(
        method_order=["folded"],
        lock=digest(cal.LOCK),
        artifacts={k: sha(v) for k, v in files.items()},
    )
    return files, protocol


def make(keys):
    files, protocol = assets()
    state = read(cal.LOCK)["models"]
    prior = catalog.freeze()
    spec = {}
    for k in keys:
        e = state[k]
        item = catalog.describe(prior, k)
        for label in ("cert", "field", "real"):
            del item[label]
        arm = {
            "sha256": e["output"]["sha256"],
            "changes": e["changes"],
            "abstain": e["refused"],
        }
        if (
            digest(models.FILES[k]) != item["base"]["sha256"]
            or digest(build.physical(k, e)) != arm["sha256"]
        ):
            raise ValueError("Unverified input")
        if not e["refused"]:
            patch = catalog._changes(
                arm, models.FILES[k].read_bytes(), build.physical(k, e).read_bytes()
            )
            file = k + "-folded.xor"
            arm.update(patch=file, patch_sha256=sha(patch))
            files[file] = patch
        item["folded"] = arm
        spec[k] = item
    raw = catalog.canonical(
        {
            "protocol": protocol,
            "protocol_sha256": sha(catalog.canonical(protocol)),
            "models": spec,
            "order": list(keys),
            "boxes": True,
        }
    )
    files["public.json"] = raw
    return files


def load(k, a):
    meta = read(WORK / k / "record.json")
    item = meta["result"]["arms"][a]
    file = WORK / k / item["evidence"]
    if meta["head"] != digest(cal.LOCK) or digest(file) != item["evidence_sha256"]:
        raise ValueError("Stale physical evaluation")
    return pg_metrics.unpack(file.read_bytes(), True)


def ingest(folder):
    folder = Path(folder).resolve()
    if not folder.is_relative_to(cloud.DATA.resolve()):
        raise ValueError("Not a study job")
    with ZipFile(folder / "job.zip") as packet:
        raw = packet.read("public.json")
        spec = json.loads(raw)
        if make(spec["order"])["public.json"] != raw:
            raise ValueError("Stale protocol")
    names, counts = results.references()
    with ZipFile(folder / "results.zip") as archive:
        meta = json.loads(archive.read("receipt.json"))
        if (
            meta["manifest_sha256"] != sha(raw)
            or meta["protocol_sha256"] != spec["protocol_sha256"]
            or meta["requested"] != spec["order"]
        ):
            raise ValueError("Invalid archive")
        results.check_env(meta["backend"])
        if (
            pg_metrics.key_hash(names) != meta["order_sha256"]
            or sha(archive.read("reference.npz")) != meta["reference_sha256"]
        ):
            raise ValueError("Changed frame order")
        for k, t in meta["completed"].items():
            if (
                k not in spec["models"]
                or set(t["arms"]) != {"base", "folded"}
                or k != t["key"]
            ):
                raise ValueError("Extra model")
            d = WORK / k
            d.mkdir(parents=True, exist_ok=True)
            for a, s in t["arms"].items():
                if (
                    s["sha256"] != spec["models"][k][a]["sha256"]
                    or not s["physical"]
                    or s["inferences"] != len(names)
                    or s["input_sha256"] != t["input_sha256"]
                ):
                    raise ValueError("Unmatched graph")
                config = s["execution"]
                if (
                    config["provider"] != "CUDAExecutionProvider"
                    or config["tf32"]
                    or config["batch"] != 1
                    or not config["deterministic_compute"]
                    or config["input_dtype"] != "float32"
                ):
                    raise ValueError("Incorrect execution precision")
                name = s["evidence"]
                if name != k + "_" + a + ".npz":
                    raise ValueError(name)
                b = archive.read(name)
                if sha(b) != s["evidence_sha256"]:
                    raise ValueError("Prediction archive changed")
                data = pg_metrics.unpack(b, True)
                results._scores(pg_metrics.summarize(data, counts), s["summary"])
                results.check_full(data, names, s)
                if (d / name).exists() and digest(d / name) != sha(b):
                    raise ValueError("Conflict")
                (d / name).write_bytes(b)
            save(
                d / "record.json",
                {"head": digest(cal.LOCK), "job": folder.name, "result": t},
                once=True,
            )
            print("verified", k, "input", t["input_sha256"][:12], flush=True)
    save(
        REPORT / (folder.name + ".json"),
        {
            "report": meta,
            "worker": digest(__file__),
            "packet": digest(folder / "job.zip"),
            "archive": digest(folder / "results.zip"),
        },
        once=True,
    )
    print(
        "complete", len(meta["completed"]), "errors", list(meta["failed"]), flush=True
    )


def todo(shard):
    ordered = catalog.selection(catalog.freeze(), None, shard)
    return [
        k for k in ordered if k in cal.KEYS and not (WORK / k / "record.json").is_file()
    ]


def main(shard, trial):
    keys = todo(shard)
    if not keys:
        print("Nothing missing")
        return
    files = make(keys)
    print(shard, keys, "bytes", sum(map(len, files.values())), flush=True)
    if trial:
        return
    location = cloud.launch(
        "heads" + shard.replace("/", "of"),
        files,
        ["pg_worker.py", "--seconds", "2660"],
        ["results.zip"],
        2800,
        catalog.PACKAGES,
    )
    ingest(location)


if __name__ == "__main__":
    if sys.argv[1] == "ingest":
        ingest(sys.argv[2])
    else:
        main(sys.argv[2], sys.argv[1] == "prepare")
