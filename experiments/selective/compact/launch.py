"""Start a matched compact training job from the two pinned public archives."""

import json
import sys

from experiments.l4.anchors import FILES, source_url
from experiments.single.dataset import names

from ..common import HERE, OUT, ROOT, digest, save
from ..runtime import job

BASE = ROOT / "compact"
REPORT = OUT / "compact"


def spec(steps):
    source = json.loads((HERE.parent / "single/protocol.json").read_text())
    # No dev or WIDER public evaluation images are used to update parameters.
    cfg = {
        "teacher.onnx": [source_url("y7"), FILES["y7"][1]],
        "wider.zip": [source["train_url"], source["train_sha256"]],
        "seed": 492711,
        "steps": steps,
        "time_limit": 3600,
        "goal": 24_000_000_000,
        "fit": names("fit"),
        "monitor": names("dev")[:64],
    }
    return cfg


def main(steps, tag):
    if (REPORT / (tag + ".json")).exists():
        raise ValueError("Refuse to replace a receipt")
    cfg = spec(steps)
    files = {
        name: HERE / "compact" / name for name in ["student.py", "graph.py", "train.py"]
    }
    files["spec.json"] = json.dumps(cfg)
    folder = job(
        tag,
        files,
        ["train.py"],
        ["result.json", "student.onnx"],
        devices=("A100", "L4", "T4"),
        limit=3930,
    )
    r = json.loads((folder / "result.json").read_text())
    if (
        r["sha256"] != digest(folder / "student.onnx")
        or r["teacher_sha256"] != FILES["y7"][1]
        or r["conv_mac"] > cfg["goal"]
    ):
        raise ValueError("Invalid compact model")
    r["code"] = {k: digest(f) for k, f in files.items() if k.endswith(".py")}
    r["packet"] = digest(folder / "job.zip")
    r["requested_steps"] = steps
    r["job"] = folder.name
    p = BASE / (tag + ".onnx")
    p.hardlink_to(folder / "student.onnx")
    save(REPORT / (tag + ".json"), r)
    print("accepted", r["step"], p, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
