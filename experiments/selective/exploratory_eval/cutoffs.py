"""Compact threshold export for interactive replay of the same score banks."""

import argparse
import hashlib
import json
import re
from pathlib import Path

OUT = Path(__file__).resolve().parents[3] / "reports/selective/exploratory_eval"


def export(source="wider_hard", target="cutoffs"):
    if source == target or not all(
        re.fullmatch(r"[a-zA-Z0-9_-]+", p) for p in (source, target)
    ):
        raise ValueError("Use distinct report basenames")
    path = OUT / (source + ".json")
    raw = path.read_bytes()
    result = json.loads(raw)
    by_method = {
        m: {b: x["exclude_score_le"] for b, x in points.items()}
        for m, points in result["methods"].items()
    }
    payload = {
        "source": path.name,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "scope": "WIDER validation Hard. Apply to this method and its exact archived predictions only.",
        "filter": "score > cut. Exclude ties. A null cutoff accepts all finite predictions.",
        "iou": result["protocol"]["iou"],
        "images": result["images"],
        "faces": result["faces"],
        "cutoffs": by_method,
        "totals": {
            m: {
                b: {k: x[k] for k in ("tp", "fp", "recall", "fppi")}
                for b, x in points.items()
            }
            for m, points in result["methods"].items()
        },
        "inputs": result["development"]["inputs"],
    }
    (OUT / (target + ".json")).write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n"
    )
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="wider_hard")
    parser.add_argument("--target", default="cutoffs")
    print(json.dumps(export(**vars(parser.parse_args()))["cutoffs"], indent=2))
