"""Independent staging-only split checks. No loader here yields holdout imagery."""

import hashlib
import json
from collections import Counter

from . import panels as p
from .assets import OUT, sha
from .near import META, Guard


def audit():
    """Recheck both split inventories without making reserve data available to evaluation."""
    guard = Guard()
    seen = {s: set() for s in p.SPLITS}
    hashes = set()
    pixels = set()
    totals = {}
    lock_sha = {}
    for lock, place, need in [
        (p.LOCK, p.PRIMARY, p.N_MAIN),
        (p.RESERVE_LOCK, p.RESERVE, p.N_RESERVE),
    ]:
        summary = json.loads(lock.read_text())
        if summary["history"] != sha(META) or summary["prior_lock"] != sha(p.old.LOCK):
            raise ValueError("History changed")
        counts = Counter()
        for split in p.SPLITS:
            path = place / (split + ".json")
            if sha(path) != summary["panels"][split]["sha256"]:
                raise ValueError("Wrong manifest")
            group = json.loads(path.read_text())
            if len(group) != need[split] or set(group) & seen[split]:
                raise ValueError("Count or membership")
            seen[split].update(group)
            for entry in group.values():
                h = entry["sha256"]
                raw = (place / "frames" / h).read_bytes()
                if hashlib.sha256(raw).hexdigest() != h or h in hashes:
                    raise ValueError("Duplicate file or hash mismatch")
                hashes.add(h)
                reason, found = guard.check(raw)
                if (
                    reason
                    or entry["pixel_sha256"] != found["pixel_sha256"]
                    or entry["wh"] != list(found["wh"])
                ):
                    raise ValueError(("Content repeat or metadata mismatch", reason))
                pixels.add(found["pixel_sha256"])
                counts["images"] += 1
                counts["valid_faces"] += sum(entry["valid"])
                counts["empty"] += not entry["valid"]
                if len(entry["boxes"]) != len(entry["valid"]):
                    raise ValueError("Missing validity flag")
            print(place.name, split, counts["images"], flush=True)
        if counts["images"] != sum(need.values()):
            raise ValueError("Wrong image count")
        totals[place.name] = dict(counts)
        lock_sha[place.name] = sha(lock)
    if (
        len(hashes) != len(pixels)
        or len(hashes) != 4064
        or guard.size != guard.initial + len(hashes)
    ):
        raise ValueError("Split deduplication")
    report = {
        "counts": totals,
        "lock_sha256": lock_sha,
        "prior_unique_files": guard.initial,
        "unique_received_files": len(hashes),
        "unique_decoded_frames": len(pixels),
        "exact_hits": 0,
        "near_duplicate_guard_hits": 0,
    }
    (OUT / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    audit()
