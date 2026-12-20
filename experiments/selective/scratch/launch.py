"""Package and validate a bounded scratch-control segment on the allotted GPU."""

import hashlib
import json
import sys

from experiments.single import dataset as ds

from ..common import HERE, ROOT, digest, save
from ..runtime import job
from .prepare import REPORT, TARGET, WORK

RECIPE = {
    "seed": 721006,
    "batch": 32,
    "epochs": 112,
    "peak_lr": 0.00125,
    "url": ds.PLAN["train_url"],
    "sha256": ds.PLAN["train_sha256"],
}


def pack(stop, previous="", seconds=4200):
    conf = {**RECIPE, "labels_sha256": digest(TARGET)}
    if (
        conf["labels_sha256"]
        != json.loads((REPORT / "source.json").read_text())["label_payload_sha256"]
    ):
        raise ValueError("Target list changed")
    inputs = {
        f: HERE / "retrain" / f
        for f in ("network.py", "training_tools.py", "yv2_schema.py")
    }
    inputs.update(
        {f: HERE / "scratch" / f for f in ("train.py", "images.py", "targets.py")}
    )
    inputs.update(
        {
            "labels.json": TARGET,
            "yv2.structure.gz": ROOT / "retrain" / "yv2.structure.gz",
        }
    )
    conf["assets"] = {k: digest(p) for k, p in inputs.items()}
    conf["run"] = hashlib.sha256(json.dumps(conf, sort_keys=True).encode()).hexdigest()
    conf.update(previous="", time_limit=int(seconds), stop=int(stop))
    if previous:
        prev = json.loads((REPORT / f"{previous}.json").read_text())
        source = ROOT / "jobs" / prev["job"] / "save.pt"
        conf["previous"] = digest(source)
        if (
            conf["previous"] != prev["state_sha256"]
            or prev["run"] != conf["run"]
            or prev["epoch"] >= int(stop)
        ):
            raise ValueError("Bad restart")
        inputs["resume.pt"] = source
    inputs["spec.json"] = json.dumps(conf)
    return conf, inputs


def main(tag, stop, previous="", seconds=4200):
    config, inputs = pack(stop, previous, int(seconds))
    if (REPORT / (tag + ".json")).exists() or (WORK / (tag + ".onnx")).exists():
        raise FileExistsError("Avoid replacing an earlier experiment")
    save(REPORT / (tag + "_plan.json"), config)
    folder = job(
        tag,
        inputs,
        ["train.py"],
        ["result.json", "source.onnx", "save.pt"],
        devices=("H100", "A100", "L4"),
        limit=int(seconds) + 600,
    )
    finish(tag, folder)


def finish(tag, folder):
    config = json.loads((REPORT / (tag + "_plan.json")).read_text())
    result = json.loads((folder / "result.json").read_text())
    if (
        result["source_sha256"] != digest(folder / "source.onnx")
        or result["state_sha256"] != digest(folder / "save.pt")
        or result["run"] != config["run"]
        or result["epoch"] > config["stop"]
    ):
        raise ValueError("Invalid training artifact")
    result.update(
        job=folder.name,
        packet=digest(folder / "job.zip"),
        plan_sha256=digest(REPORT / (tag + "_plan.json")),
    )
    (WORK / (tag + ".onnx")).hardlink_to(folder / "source.onnx")
    save(REPORT / (tag + ".json"), result)
    print("trained", tag, result["epoch"], result["trace"][-1], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
