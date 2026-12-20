"""Pinned local benchmark weights and annotations, never committed to the repository."""

import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCAL = ROOT / "data/frontier"
OUT = ROOT / "reports/frontier"
SPEC = json.loads((HERE / "assets.json").read_text())


def path(name):
    return LOCAL / (name if name.endswith((".mat", ".txt", ".tgz")) else name + ".onnx")


def get(name):
    desc = SPEC[name]
    p = path(name)
    f = p if p.exists() else p.with_suffix(".part")
    if f != p:
        subprocess.run(
            ["curl", "--max-time", "350", "-fsSL", "--retry", "2", "-o", str(f), desc["url"]], check=True
        )
    with f.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    if f.stat().st_size != desc["bytes"] or digest != desc["sha256"]:
        raise ValueError("Asset integrity check failed for " + name)
    if f != p:
        f.replace(p)
    print(name, digest, flush=True)


if __name__ == "__main__":
    import sys

    LOCAL.mkdir(exist_ok=True, mode=0o700, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(get, sys.argv[1:] or SPEC))
