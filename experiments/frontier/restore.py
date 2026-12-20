"""Restore public aggregate thresholds only when the native base is bit-identical."""

import json

import numpy as np

from engine import MODELS, REPORTS
from silicon import SiliconHeads

from .assets import OUT


def restore():
    version = SiliconHeads().version
    archived = json.loads((REPORTS / "silicon_heldout.json").read_text())["head_sha256"]
    if version != archived:
        raise ValueError("Base weights differ. Run the calibration workflow.")
    identity = json.loads((OUT / "identity.json").read_text())["targets"]["0.005"]
    fit = json.loads((OUT / "age_fusion_fit.json").read_text())
    configs = {
        "cascade": {
            "threshold": identity["cascade_single"]["threshold"],
            "branch": "r100_raw",
            "head_version": version,
        },
        "age_fusion": {"version": version, "w": fit["w"], "bias": fit["bias"], "radius": fit["radius"]},
    }
    for name, items in configs.items():
        path = MODELS / (name + ".npz")
        if path.exists():
            with np.load(path, allow_pickle=False) as f:
                if any(k not in f or items[k] != f[k].item() for k in items):
                    raise ValueError("Conflicting local model, refusing to overwrite " + name)
        else:
            with path.open("xb") as f:
                np.savez(f, **items)
        print(name, "verified")


if __name__ == "__main__":
    restore()
