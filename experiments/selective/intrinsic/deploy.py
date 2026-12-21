"""Apply post-hoc deployment vetoes without modifying the frozen rule or evidence."""

import hashlib
import json

import numpy as np

from .catalog import OUT
from .export import write
from .foldcheck import folded


def export():
    first = json.loads((OUT / "weights.json").read_text())
    evidence = json.loads((OUT / "evidence.json").read_text())
    checks = json.loads((OUT / "projection.json").read_text())
    rows = {}
    extra = 0
    for k, r in first["models"].items():
        original = np.asarray(r["theta"], "d")
        t = np.asarray(r["pixel_safe"], "d")
        inspection = checks["models"][k]["folded"]
        veto = []
        for i, j in zip(*np.nonzero(original != t), strict=True):
            veto.append(
                {
                    "level": int(i),
                    "axis": int(j),
                    "reason": "width_or_height_below_pixel",
                }
            )
        negative = [v for v in inspection.get("axes", []) if not v["passed"]]
        for v in negative:
            for i in v["levels"]:
                t[i, v["axis"]] = 0.0
                veto.append(
                    {
                        "level": i,
                        "axis": v["axis"],
                        "reason": "compiled_response_outside_original_guarantee",
                    }
                )
        if negative:
            inspection = folded(k, evidence[k], t)
            extra += inspection["math_forwards"]
        if any(not v["passed"] for v in inspection.get("axes", [])):
            raise ValueError(f"Unresolved projection {k}")
        rows[k] = {
            "theta": t.tolist(),
            "source_sha256": r["graph_sha256"],
            "veto": veto,
            "abstain": not bool(t.any()),
            "compiled_verification": inspection,
        }
    checksums = {
        name: hashlib.sha256((OUT / name).read_bytes()).hexdigest()
        for name in [
            "weights.json",
            "projection.json",
            "evidence.json",
            "decisions.json",
        ]
    }
    summary = {
        "models": len(rows),
        "active": sum(not v["abstain"] for v in rows.values()),
        "expanded_axes": int(sum(np.count_nonzero(v["theta"]) for v in rows.values())),
        "vetoes": sum(len(v["veto"]) for v in rows.values()),
        "extra_math_forwards": extra,
    }
    write(
        OUT / "deployment.json",
        {
            "scope": "Post-hoc numerical veto only. No deployment accuracy claim.",
            "sha256": checksums,
            "summary": summary,
            "models": rows,
        },
    )
    print(summary)


if __name__ == "__main__":
    export()
