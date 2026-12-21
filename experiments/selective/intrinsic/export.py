"""Serialize fixed decisions before examining independent mathematical probes."""

import argparse
import hashlib
import json
from collections import Counter

import numpy as np

from .catalog import HERE, OUT, WORK, registry
from .decide import MODES, THRESHOLD, canonical, decide, stamp, verify_evidence


def write(path, obj, compact=False):
    path.parent.mkdir(exist_ok=True, parents=True)
    payload = (
        canonical(obj)
        if compact
        else json.dumps(obj, indent=2, allow_nan=False).encode()
    )
    temp = path.with_suffix(".pending")
    temp.write_bytes(payload + b"\n")
    temp.replace(path)


def axis_sets(rec, proof):
    """Retain the original decision and flag physically unresolved references."""
    t = np.asarray(proof["theta"])
    resolved = t.copy()
    strict = t.copy()
    mask = []
    for group in proof["groups"]:
        ids = group["levels"]
        widths = [x for r in rec["records"] if r["level"] in ids for x in r["size"]]
        small = min(widths) < 1.0
        if small:
            resolved[ids] = 0
        for a, d in enumerate(group["axes"]):
            if d["step"] and (d["minimum"] <= THRESHOLD or small):
                strict[ids, a] = 0
        mask.append(
            {
                "levels": ids,
                "minimum_physical_width_or_height": min(widths),
                "width_or_height_below_pixel": small,
            }
        )
    return resolved, strict, mask


def entry(k, rec):
    matrices = {}
    checks = {}
    for mode in MODES:
        t, p = decide(k, rec, mode)
        if not verify_evidence(k, rec, t, p):
            raise ValueError((k, mode))
        checks[mode] = p
        matrices[mode] = {"unfiltered": p["raw"], "filtered": p["theta"]}
    p = checks["joint"]
    resolved, strict, mask = axis_sets(rec, p)
    rows = rec["records"]
    row = {
        "family": registry()[k]["family"],
        "graph_sha256": rec["graph_sha256"],
        "evidence_sha256": stamp(rec),
        "proof_sha256": stamp(p),
        "raw": p["raw"],
        "theta": p["theta"],
        "pixel_safe": resolved.tolist(),
        "strict": strict.tolist(),
        "groups": rec["tied_levels"],
        "controls": matrices,
        "size_checks": mask,
        "n_references": len(rows),
        "log_p_over_log_005": sum(int(r["log_p"] > np.log(0.05)) for r in rows),
        "valid_axis_references": sum(
            d["valid"] for g in p["groups"] for d in g["axes"]
        ),
    }
    return row, checks


def summarize(rows, proofs):
    keys = list(rows)
    out = {
        "models": len(rows),
        "families": len({r["family"] for r in rows.values()}),
        "references": sum(r["n_references"] for r in rows.values()),
        "above_005": sum(int(r["log_p_over_log_005"]) for r in rows.values()),
        "valid_axis_references": sum(r["valid_axis_references"] for r in rows.values()),
        "forwards": sum(proofs[k]["joint"]["forwards"] for k in keys),
        "vjp": sum(proofs[k]["joint"]["vjp"] for k in keys),
        "unique_axes": sum(2 * len(r["groups"]) for r in rows.values()),
        "reasons": dict(
            Counter(
                d["reason"]
                for k in keys
                for g in proofs[k]["joint"]["groups"]
                for d in g["axes"]
            )
        ),
    }
    counts = {}
    for kind in ["raw", "theta", "pixel_safe", "strict", *MODES]:
        systems, axes, expanded = 0, 0, 0
        for r in rows.values():
            t = np.asarray(
                r[kind] if kind not in MODES else r["controls"][kind]["filtered"]
            )
            systems += int(t.any())
            axes += sum(int(np.count_nonzero(t[g[0]])) for g in r["groups"])
            expanded += int(np.count_nonzero(t))
        counts[kind] = {
            "models": systems,
            "unique_axes": axes,
            "expanded_axes": expanded,
        }
    out["counts"] = counts
    return out


def export(partial=False):
    records = {}
    rows = {}
    proofs = {}
    for k in registry():
        path = WORK / "development" / (k + ".json")
        if not path.exists() and partial:
            continue
        rec = json.loads(path.read_text())
        item, p = entry(k, rec)
        rows[k] = item
        proofs[k] = p
        records[k] = rec
        print(
            k,
            "accepted",
            int(np.count_nonzero(item["theta"])),
            "pixel",
            int(np.count_nonzero(item["pixel_safe"])),
            flush=True,
        )
    summary = summarize(rows, proofs)
    print(summary, flush=True)
    target = WORK / "partial" if partial else OUT
    write(
        target / "weights.json",
        {
            "protocol_sha256": hashlib.sha256(
                (HERE / "protocol.json").read_bytes()
            ).hexdigest(),
            "summary": summary,
            "models": rows,
        },
    )
    write(target / "evidence.json", records, True)
    write(target / "decisions.json", {k: c["joint"] for k, c in proofs.items()}, True)
    write(
        WORK / ("partial_controls.json" if partial else "controls.json"), proofs, True
    )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    export(parser.parse_args().partial)
