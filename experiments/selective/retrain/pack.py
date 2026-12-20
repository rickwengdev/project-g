"""Package implementation and the weight-free execution plan, never a full detector."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

if __package__:
    from . import yv2_schema as schema
else:
    import yv2_schema as schema

HERE = Path(__file__).resolve().parent
FILES = (
    "network.py",
    "yv2_schema.py",
    "diagnostics.py",
    "verify.py",
    "training_tools.py",
    "test_network.py",
    "pack.py",
    "__init__.py",
    "README.md",
)


def bundle(source, destination):
    data = source.read_bytes()
    if len(data) > schema.STRUCT_BYTES or data[:2] != b"\x1f\x8b":
        raise ValueError("Expected the small compressed plan, never a full detector")
    plan, _ = schema.extract(source, clean=True)
    schema.describe(plan)
    entries = {name: (HERE / name).read_bytes() for name in FILES}
    entries["yv2.structure.gz"] = data
    payload = {
        "schema_sha256": schema.SCHEMA_SHA256,
        "contents": {
            k: {"bytes": len(v), "sha256": schema.sha256(v)} for k, v in entries.items()
        },
    }
    entries["MANIFEST.json"] = (json.dumps(payload, indent=2) + "\n").encode()
    mem = io.BytesIO()
    with ZipFile(mem, "w") as z:
        for name, body in sorted(entries.items()):
            rec = ZipInfo(name)
            rec.external_attr = 0o100644 << 16
            z.writestr(rec, body, compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(mem) as z:
        if z.testzip() is not None or set(z.namelist()) != set(entries):
            raise ValueError("Broken archive")
        for name, body in entries.items():
            if z.read(name) != body:
                raise ValueError(name)
    return schema.write_bytes(destination, mem.getvalue(), source)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    out = bundle(a.plan, a.output)
    print(out, out.stat().st_size, schema.sha256(out.read_bytes()))
