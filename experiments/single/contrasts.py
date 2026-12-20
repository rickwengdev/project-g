"""Comparisons beyond the original hypotheses, including the second SCRFD-34G graph."""

import hashlib
import json

import numpy as np

from experiments.frontier.wider_ap import cached

from .audit import budget, numerical, paired, verify_graph
from .dataset import LOCAL, OUT
from .deploy import artifact
from .head import fold, load_graph


def check_diagnostic(key):
    src = load_graph(key)
    with np.load(LOCAL / f"{key}_directional_maps.npz") as f:
        for label in f.files:
            verify_graph(src, fold(key, f[label]))
        selected = f["selected"]
        labels = f.files
    if fold(key, selected).SerializeToString() != artifact(key, "directional").read_bytes():
        raise ValueError("Unexpected directional graph")
    return {"arms": labels, "cpu_first_2": numerical(key, "directional", selected, False, 2)}


def run():
    result = {"plain_budget": budget(load_graph("scrfd34plain"))}
    result["diagnostic_graphs"] = {k: check_diagnostic(k) for k in ("scrfd10", "scrfd34")}
    with np.load(LOCAL / "scrfd34_center_val.npz") as f:
        if f["digest"].item() != hashlib.sha256(artifact("scrfd34", "center").read_bytes()).hexdigest():
            raise ValueError("Center predictions do not match local ONNX")
        center = {n: f[n] for n in f.files if n != "digest"}
    result["center_minus_plain"] = paired(cached("scrfd34plain_640"), center)
    (OUT / "contrasts.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["center_minus_plain"])


if __name__ == "__main__":
    run()
