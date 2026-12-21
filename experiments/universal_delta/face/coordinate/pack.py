"""Standalone fixed-grid transformation and exact pre-NMS decode functions."""

import ast
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from experiments.selective.public import catalog, pg_models

from ...common import BASE, digest, read, save
from . import prepare

OUTPUT = BASE / "output/universal_delta/coordinate-delta.zip"


def rules():
    ready = read(prepare.LOCK)
    if ready["layout"] != digest(prepare.layout.__file__) or ready["prepare"] != digest(
        prepare.__file__
    ):
        raise ValueError("Unmatched compiler")
    prior = catalog.freeze()
    out = {}
    for k, meta in ready["models"].items():
        entry = catalog.describe(prior, k)
        row = {a: meta[a] for a in ("source", "output", "recipe", "extra_bytes")}
        row.update(
            {k: v for k, v in entry.items() if k in ("anchors", "mode", "decoder")}
        )
        out[k] = row
    return json.dumps(
        {"models": out, "lock": digest(prepare.LOCK)},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def portable_decoder():
    source = ast.parse(Path(pg_models.__file__).read_bytes())
    names = {
        "digest",
        "center",
        "blob",
        "_priors",
        "_anchors",
        "_distance",
        "_exponential",
        "decode",
    }
    constants = {"CUTOFF", "STEPS", "EDGES", "LATTICE", "PRIOR"}
    selected = []
    for item in source.body:
        if isinstance(item, ast.FunctionDef) and item.name in names:
            selected.append(ast.unparse(item))
        if isinstance(item, ast.Assign) and any(
            isinstance(n, ast.Name) and n.id in constants for n in item.targets
        ):
            selected.append(ast.unparse(item))
    if len(selected) != len(names | constants):
        raise ValueError("Unexpected decoder module")
    return (
        "import hashlib\nfrom pathlib import Path\nimport cv2\nimport numpy as np\nfrom scipy.special import expit\n\n"
        + "\n\n".join(selected)
        + "\n"
    ).encode()


def main():
    src = Path(__file__).parent
    data = rules()
    pin = hashlib.sha256(data).hexdigest()
    version = (src / "transfer.py").read_text()
    print(pin)
    if pin not in version:
        raise ValueError("Pin the reviewed rules before packaging")
    contents = {
        "coordinates.json": data,
        "coordinate.py": version.encode(),
        "pg_local.py": portable_decoder(),
        "layout.py": (src / "layout.py").read_bytes(),
        "patch.py": (src.parent / "patch.py").read_bytes(),
        "README.md": (src / "COORDINATE.md").read_bytes(),
    }
    with ZipFile(OUTPUT, "w", ZIP_DEFLATED) as z:
        for k, v in contents.items():
            i = ZipInfo(k, (2026, 12, 21, 0, 0, 0))
            i.compress_type = ZIP_DEFLATED
            z.writestr(i, v)
    save(
        prepare.REPORT / "portable.json",
        {
            "lock": digest(prepare.LOCK),
            "archive": digest(OUTPUT),
            "files": {k: hashlib.sha256(v).hexdigest() for k, v in contents.items()},
            "bytes": OUTPUT.stat().st_size,
        },
    )


if __name__ == "__main__":
    main()
