"""Independent synthetic-phase checks with unchanged development matrices."""

import hashlib
import json
from collections import Counter

import numpy as np

from .catalog import OUT, WORK
from .decide import THRESHOLD, assess, check_ledger, residual
from .export import write


def examine(k, ledger, t):
    if not np.any(t):
        return []
    axes = []
    for ids in ledger["tied_levels"]:
        for axis in (0, 1):
            calc = float(t[ids[0]][axis])
            if calc == 0:
                continue
            batches = {i: [] for i in ids}
            invalid = 0
            for r in ledger["records"]:
                if r["level"] not in ids:
                    continue
                e = residual(k, r, axis)
                if e is None:
                    invalid += 1
                else:
                    batches[r["level"]].append((r, e))
            row = {"levels": ids, "axis": axis, "step": calc}
            if invalid:
                row.update(reason="invalid", invalid=invalid)
            else:
                result = assess(k, batches, axis, calc, True)
                row["worst_mixture"] = result["bound"]
                row["worst_row"] = result["minimum"]
                row["worst_uniform_level"] = min(x["mean"] for x in result["levels"])
                row["reason"] = (
                    "pass" if result["bound"] > THRESHOLD else "insufficient"
                )
            axes.append(row)
    return axes


def validate():
    src = OUT / "weights.json"
    rows = json.loads(src.read_text())["models"]
    ledger_hashes = {}
    evidence = {}
    results = {}
    for k, p in rows.items():
        record = json.loads((WORK / "holdout" / (k + ".json")).read_text())
        check_ledger(k, record, "holdout")
        if (
            record["graph_sha256"] != p["graph_sha256"]
            or record["tied_levels"] != p["groups"]
        ):
            raise ValueError("Graph changed")
        evidence[k] = record
        ledger_hashes[k] = hashlib.sha256(
            (WORK / "holdout" / (k + ".json")).read_bytes()
        ).hexdigest()
        arms = {q: p[q] for q in ["raw", "theta", "pixel_safe", "strict"]}
        for name, entry in p["controls"].items():
            if name != "joint":
                arms[name] = entry["filtered"]
        results[k] = {name: examine(k, record, t) for name, t in arms.items()}
    stats = {}
    for name in next(iter(results.values())):
        all_tests = [z for item in results.values() for z in item[name]]
        stats[name] = {
            "active": len(all_tests),
            **dict(Counter(d["reason"] for d in all_tests)),
            "all_rows_positive": sum(
                v.get("worst_row", -1) > THRESHOLD for v in all_tests
            ),
            "all_uniform_levels_positive": sum(
                v.get("worst_uniform_level", -1) > THRESHOLD for v in all_tests
            ),
        }
    report = {
        "scope": "Independent mathematical probes only. Every method is scored against the joint target. No fitting.",
        "weights_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "models": len(results),
        "math_forwards": sum(q["forwards"] for q in evidence.values()),
        "vjp": sum(q["vjp"] for q in evidence.values()),
        "stats": stats,
        "file_hashes": ledger_hashes,
        "checks": results,
    }
    write(OUT / "phase_checks.json", report)
    write(OUT / "phase_evidence.json", evidence, True)
    print(stats)


if __name__ == "__main__":
    validate()
