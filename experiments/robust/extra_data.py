"""An extra Open Images panel, separate from both already frozen cohorts."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

from experiments.direction.blind import unused

from .data import ROOT, UFDD, annotations, oi_download, ordered


def prepare():
    known = json.loads((ROOT / "oi.json").read_text())
    forbidden = set(known)
    _, seen = unused()
    seen.update(bytes.fromhex(h) for h in known.values())
    with ZipFile(UFDD) as z:
        seen.update(
            hashlib.sha256(z.read(n)).digest() for n in z.namelist() if n.lower().endswith(".jpg")
        )
    has = set()
    for r in annotations(True):
        has.add(r["ImageID"])
        if any(r[k] != "0" for k in ("IsGroupOf", "IsDepiction", "IsInside")):
            forbidden.add(r["ImageID"])
    labels = {
        r["ImageID"]: int(r["Confidence"]) for r in annotations(False) if r["Source"] == "verification"
    }
    result = {}
    with ThreadPoolExecutor(10) as pool:
        for c in (0, 1):
            keys = ordered(
                k for k, v in labels.items() if k not in forbidden and v == c and (k in has) == bool(c)
            )
            count = 0
            for i in range(0, len(keys), 64):
                batch = keys[i : i + 64]
                for k, h in zip(batch, pool.map(oi_download, batch), strict=True):
                    if count == 512:
                        continue
                    if h and bytes.fromhex(h) not in seen:
                        result[k] = h
                        seen.add(bytes.fromhex(h))
                        count += 1
                print("extra held-out", len(result), flush=True)
                if count == 512:
                    break
            if count != 512:
                raise ValueError("Missing independent data")
    (ROOT / "extra.json").write_text(json.dumps({k: result[k] for k in ordered(result)}))


if __name__ == "__main__":
    prepare()
