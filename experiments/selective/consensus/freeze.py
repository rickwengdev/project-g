"""Check source and public candidate identities before reading validation outputs."""

import hashlib
import json

import numpy as np

from .dev import SPLIT, reserve
from .improved import DEFAULTS, FILES, HERE
from .public import CACHE, OUT, V1_HASH, warm

FREEZE = OUT / "frozen_v2.json"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def lock():
    with np.load(CACHE, allow_pickle=False) as z:
        keys = z["keys"].tolist()
    heldout = [k for k in keys if reserve(k)]
    names = [*FILES, HERE / "improved.py", HERE / "fusion.py"]
    summary = {
        "scope": "Public development-only. v1 and the archived reference were run on all 3226 cases before the v2 split. No independent blind-test claims.",
        "split": SPLIT,
        "reserve_rule": "uint32_be(sha256((split+key).encode())[:4]) % 5 == 0",
        "tuning": len(keys) - len(heldout),
        "verification": len(heldout),
        "verification_keys_sha256": hashlib.sha256(
            json.dumps(heldout).encode()
        ).hexdigest(),
        "files": {p.name: sha(p) for p in names},
        "settings": DEFAULTS.tolist(),
        "public_views": warm.VIEWS["quartet"],
        "public_input_cache_sha256": sha(CACHE),
    }
    if summary["files"]["fusion.py"] != V1_HASH:
        raise ValueError("v1 frozen")
    if FREEZE.exists():
        saved = json.loads(FREEZE.read_text())
        if saved != summary:
            raise ValueError("Input or implementation differs from v2")
    else:
        with FREEZE.open("x") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")
    print("Locked", sha(FREEZE), flush=True)
    return summary


if __name__ == "__main__":
    lock()
