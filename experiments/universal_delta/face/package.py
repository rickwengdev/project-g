"""Create a compact operator archive without source models or user data."""

from __future__ import annotations

import hashlib
import json
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import onnx

from experiments.selective import models

from ..common import BASE, HERE, digest, read, save
from . import build, native, patch
from . import calibrate as cal

OUTPUT = BASE / "output/universal_delta"


def rules():
    source = read(cal.LOCK)
    build.check(source["models"])
    catalog = {}
    for k, e in source["models"].items():
        raw = models.FILES[k].read_bytes()
        ops = native.recipe(k, onnx.load_model_from_string(raw), e["blocks"])
        rt = {
            "source": e["source"]["sha256"],
            "output": e["output"]["sha256"],
            "ops": ops,
            "changed": e["changes"],
            "family": e["family"],
            "mac": e["source"]["total_mac"],
            "post": {a: e["coeff"][a] for a in ("constant4", "worst4")},
        }
        result = patch.update(raw, json.loads(json.dumps(rt, allow_nan=False)))
        if result != build.physical(k, e).read_bytes():
            raise ArithmeticError("Mismatch with actual inference graph")
        catalog[k] = rt
        print("verified", k, len(ops), flush=True)
    save(OUTPUT / "rules.json", {"lock": digest(cal.LOCK), "models": catalog})
    return catalog


def pack():
    folder = HERE / "face"
    out = OUTPUT / "project-g-delta.zip"
    catalog = rules()
    contents = {
        "rules.json": OUTPUT / "rules.json",
        "patch.py": folder / "patch.py",
        "solver.py": HERE / "solver.py",
        "trust.py": HERE / "trust.py",
        "subsets.py": HERE / "subsets.py",
        "torch_delta.py": HERE / "torch_delta.py",
        "example_torch.py": HERE / "example_torch.py",
        "compress.py": HERE / "compress.py",
        "xywh.py": HERE.parent / "selective/delta/geometry.py",
        "README.md": folder / "KIT.md",
        "example.py": folder / "example.py",
    }
    blob = {k: p.read_bytes() for k, p in contents.items()}
    # Keep all historical analysis code sealed. The portable archive also
    # supports top-level imports from within the extracted directory.
    old = b"from .solver import validate"
    if blob["trust.py"].count(old) != 1:
        raise ValueError("Unexpected source for the portable subset solver")
    blob["trust.py"] = blob["trust.py"].replace(
        old,
        b"if __package__:\n    from .solver import validate\nelse:\n    from solver import validate",
    )
    files = {k: hashlib.sha256(data).hexdigest() for k, data in blob.items()}
    with ZipFile(out, "w", ZIP_DEFLATED) as z:
        for name, data in blob.items():
            entry = ZipInfo(name, (2026, 12, 20, 0, 0, 0))
            entry.compress_type = ZIP_DEFLATED
            z.writestr(entry, data)
    with ZipFile(out) as z:
        if z.testzip() or set(z.namelist()) != set(contents):
            raise ValueError("Archive integrity")
    save(
        cal.REPORT / "kit.json",
        {
            "files": files,
            "bundle": digest(out),
            "bytes": out.stat().st_size,
            "head_lock": digest(cal.LOCK),
            "verified_models": len(catalog),
            "scope": "Reconstructed from exact FP32 source, all 26 byte-identical to the evaluated compiled models. No model weights in ZIP.",
        },
    )


if __name__ == "__main__":
    pack()
