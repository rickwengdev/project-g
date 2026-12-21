"""Portable offline deployment for a pinned, previously calibrated ONNX graph."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def update(raw, rule):
    if sha(raw) != rule["source"]:
        raise ValueError("Unknown or already corrected source")
    if not rule["ops"]:
        if rule["source"] != rule["output"]:
            raise ValueError("Invalid abstention")
        return raw
    import onnx
    from onnx import numpy_helper

    model = onnx.load_model_from_string(raw)
    if model.functions or any(x.external_data for x in model.graph.initializer):
        raise ValueError("Only the pinned single-file graph is supported")
    tensors = {p.name: p for p in model.graph.initializer}
    changed = []
    for name, parts in rule["ops"].items():
        t = tensors[name]
        x = numpy_helper.to_array(t)
        if x.dtype != np.float32:
            raise ValueError("Expected FP32")
        y = x.astype("d")
        for spec in parts:
            a = np.array(spec["matrix"], "d")
            b = np.array(spec["add"], "d")
            i = spec["start"]
            if i < 0 or i + len(b) > len(y) or (a.size and a.shape != (len(b), len(b))):
                raise ValueError("Inconsistent operator shape")
            rows = y[i : i + len(b)].reshape(len(b), -1)
            if a.size:
                rows[:] = a @ rows
            rows += b[:, None]
        v = y.astype("f")
        if not np.isfinite(v).all():
            raise ValueError("Invalid updated values")
        if not np.array_equal(x, v):
            t.CopyFrom(numpy_helper.from_array(v, name))
            changed.append(name)
    onnx.checker.check_model(model)
    result = model.SerializeToString()
    if sha(result) != rule["output"] or sorted(changed) != sorted(rule["changed"]):
        raise ValueError("Output does not match the verified deployment")
    return result


def write(raw, file):
    p = Path(file)
    if p.exists() or p.is_symlink():
        raise FileExistsError("Refusing to overwrite an existing file")
    p.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=p.parent) as d:
        t = Path(d) / "model.onnx"
        t.write_bytes(raw)
        p.hardlink_to(t)


def main():
    p = argparse.ArgumentParser(
        description="Reproduce or verify a frozen FP32 detector delta offline."
    )
    p.add_argument("action", choices=["list", "apply", "verify"])
    p.add_argument("source", nargs="?", type=Path)
    p.add_argument("output", nargs="?", type=Path)
    args = p.parse_args()
    catalog = json.loads(Path(__file__).with_name("rules.json").read_text())["models"]
    if args.action == "list":
        for key, r in sorted(catalog.items()):
            print(key, r["source"], r["output"])
        return
    if not args.source or not args.output:
        p.error("Provide the original and the destination")
    raw = args.source.read_bytes()
    source = sha(raw)
    match = [k for k, v in catalog.items() if v["source"] == source]
    if len(match) != 1:
        raise ValueError("Unrecognized source or second application")
    k = match[0]
    out = update(raw, catalog[k])
    if args.action == "apply":
        write(out, args.output)
    elif args.output.read_bytes() != out:
        raise ValueError("Reconstructed model differs")
    print(
        json.dumps(
            {
                "key": k,
                "original": source,
                "output": sha(out),
                "action": args.action,
                "unchanged": raw == out,
            }
        )
    )


if __name__ == "__main__":
    main()
