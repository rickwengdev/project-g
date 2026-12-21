"""The cohort is selected by layout availability, independently of all scores."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import onnx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "reports/selective/intrinsic"
WORK = ROOT / "data/selective/intrinsic"


def registry():
    return json.loads((HERE / "layouts.json").read_text())


def source(key):
    return ROOT / registry()[key]["path"]


def generate():

    from ..models import FILES, family
    from .heads import needed, outputs

    entries = {}
    attrs = defaultdict(set)
    for k, p in FILES.items():
        if k == "y5p":
            continue
        raw = p.read_bytes()
        m = onnx.load_model_from_string(raw)
        entries[k] = {
            "path": str(p.relative_to(ROOT)),
            "family": family(k),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        names = outputs(k, m)
        nodes = needed(m, names)
        print(k, len(nodes), names[0])
        for n in nodes:
            if n.op_type in {
                "Conv",
                "Constant",
                "Slice",
                "Concat",
                "Transpose",
                "Gather",
                "Cast",
                "Reshape",
                "Unsqueeze",
                "Identity",
                "Relu",
                "Mul",
                "Add",
                "Div",
                "Sub",
                "Sigmoid",
                "Shape",
                "MatMul",
            }:
                continue
            aa = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
            attrs[n.op_type].add(str(aa)[:145])
    print(
        "Count", len(entries), "families", len({c["family"] for c in entries.values()})
    )
    print({k: sorted(x)[:12] for k, x in attrs.items()})
    (HERE / "layouts.json").write_text(json.dumps(entries, indent=2) + "\n")


if __name__ == "__main__":
    generate()
