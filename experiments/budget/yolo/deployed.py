"""Measure post-fold outputs and proposal volumes on the full development panels."""

import json

import numpy as np

from experiments.direction.base import digest

from .common import OUT, PANELS, ROOT
from .replay import evaluate, level, predict, read


def collect(name, domain):
    data, gt = read(name, domain, "dev")
    proposed = 0
    count = 0
    accepted = 0
    for k, (scale, rows) in data.items():
        assert k in gt
        for l, item in enumerate(rows):
            det = level(item, l)[0]
            proposed += int((det[:, 4] > 0.05).sum())
        pred = predict(scale, rows)
        count += len(pred)
        accepted += int((pred[:, 4] >= 0.5).sum())
    return evaluate(name, domain) | {"before_nms": proposed, "after_nms": count, "above_050": accepted}


def main():
    meta = json.loads((OUT / "selection.json").read_text())
    assert meta["sha256"] == digest(ROOT / "candidate.onnx")
    panels = {}
    for domain in PANELS:
        scores = {k: collect(k, domain) for k in ("yolo5m", "pruned", "candidate")}
        baseline = read("yolo5m", domain, "dev")[0]
        reduced = read("pruned", domain, "dev")[0]
        for name in baseline:
            for l in (0, 1):
                for a, b in zip(baseline[name][1][l], reduced[name][1][l], strict=True):
                    np.testing.assert_array_equal(a, b)
        panels[domain] = scores
    result = {
        "sha256": meta["sha256"],
        "selected": meta["selected"],
        "runtime": "ONNX Runtime CoreML + CPU fallback",
        "p3_p4_original_pruned_captured_cells_bitwise_equal": True,
        "dev": panels,
    }
    print(json.dumps(result, indent=2))
    (OUT / "deployed.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
