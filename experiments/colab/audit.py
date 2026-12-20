"""Verify the cloud output against the exact pinned deployment template."""

import json

import numpy as np
import onnx
from onnx import numpy_helper

from experiments.direction.base import KEY
from experiments.frontier.collect import Detector
from experiments.robust.data import ROOT as PREVIOUS
from experiments.robust.data import digest
from experiments.single.audit import budget

ROOT = PREVIOUS.parent / "colab"
OUT = ROOT.parents[1] / "reports/colab"
SOURCE = PREVIOUS / "motion.onnx"
STUDENT = ROOT / "gpu.onnx"


def structural(path, spec):
    original = onnx.load(SOURCE)
    candidate = onnx.load(path)
    onnx.checker.check_model(candidate)
    costs = budget(original)
    deployed = budget(candidate)
    if len(spec) != 3 or not set(spec) <= {1, 2}:
        raise ValueError("Unsupported architecture")
    changed = []
    for x, y in zip(original.graph.initializer, candidate.graph.initializer, strict=True):
        if x != y:
            if (
                x.name != y.name
                or x.dims != y.dims
                or x.data_type != onnx.TensorProto.FLOAT
                or x.data_type != y.data_type
            ):
                raise ValueError("Initializer shapes or dtypes changed")
            if not np.isfinite(numpy_helper.to_array(y)).all():
                raise ValueError("Bad tensor")
            changed.append(x.name)
            y.CopyFrom(x)
    slots = 0
    for a, b in zip(original.graph.node, candidate.graph.node, strict=True):
        if a.op_type == "Conv" and a.input[1] == "bbox_head.cls_stride_convs.0.1.conv.weight":
            d = spec[slots]
            for before, after in zip(a.attribute, b.attribute, strict=True):
                if before.name in ("pads", "dilations"):
                    if list(after.ints) != [d] * len(before.ints):
                        raise ValueError("Inconsistent dilation")
                    after.CopyFrom(before)
            slots += 1
    if slots != 3 or original.SerializeToString() != candidate.SerializeToString() or costs != deployed:
        raise ValueError("Unapproved graph difference or budget change")
    return {
        "budget": deployed,
        "dilation": spec,
        "changed_initializers": len(changed),
        "classification_changed": any("stride_cls." in k for k in changed),
        "regression_changed": any("stride_reg." in k for k in changed),
        "backbone_changed": any("bbox_head." not in k for k in changed),
    }


def accept():
    folder = ROOT / (ROOT / "latest").read_text().strip()
    r = json.loads((folder / "result.json").read_text())
    if (
        r["device"] != "cuda"
        or not r["steps"]
        or r["examples"] != 2 * r["steps"] * r["batch_per_domain"]
    ):
        raise ValueError("Incomplete training receipt")
    source = folder / "student.onnx"
    if digest(source) != r["onnx_sha256"]:
        raise ValueError("Cloud export mismatch")
    checks = structural(source, r["dilation"])
    if checks["changed_initializers"] != r["updated"]:
        raise ValueError("Wrong checkpoint")
    OUT.mkdir(exist_ok=True, parents=True)
    STUDENT.write_bytes(source.read_bytes())
    checks["source_sha256"] = digest(SOURCE)
    checks["candidate_sha256"] = digest(STUDENT)
    checks["bundle_sha256"] = digest(ROOT / "job.zip")
    (OUT / "training.json").write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    (OUT / "graph.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(checks, flush=True)


def detector(coreml=True):
    record = json.loads((OUT / "graph.json").read_text())
    if digest(STUDENT) != record["candidate_sha256"]:
        raise ValueError("Changed candidate")
    return Detector(KEY, 640, coreml, file=STUDENT)


if __name__ == "__main__":
    accept()
