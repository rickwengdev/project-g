"""Locations and small immutable manifests for operator transfer."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
DATA = BASE / "data/universal_delta"
OUT = BASE / "reports/universal_delta"


def digest(p):
    with Path(p).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def save(p, record, *, once=False):
    p = Path(p)
    text = json.dumps(record, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    if once and p.exists():
        if text != p.read_text():
            raise ValueError(f"Cannot replace a frozen record: {p.name}")
        return
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(".writing")
    tmp.write_text(text)
    tmp.replace(p)
