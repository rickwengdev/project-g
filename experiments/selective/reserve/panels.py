"""Read the confirmation sample only after a separate signed experiment gate.

The module does not perform any file I/O on import. It never falls back to the
primary evaluation images. Main manifests are read only for split disjointness.
"""

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

SPLITS = ("ufdd", "fddb", "mask", "oi", "dark")
N_RESERVE = dict(zip(SPLITS, (128, 256, 96, 512, 256), strict=True))
N_MAIN = dict(zip(SPLITS, (448, 512, 320, 1024, 512), strict=True))
ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/selective/cohorts"
OUT = ROOT / "reports/selective/cohorts"
RESERVE = DATA / "reserve"
PRIMARY = DATA / "main"
LOCK = OUT / "reserve_lock.json"
MAIN_LOCK = OUT / "lock.json"
GATE = ROOT / "reports/selective/reserve/freeze.json"
EXPECTED = "450ea29115e2abb2670a006d9ba55cea58a07df1dc0c4139cf393de210392a39"
EXPECTED_MAIN = "d5c6ec06ccb2f2f308f5841b2c82b1cf5a16e438066f6af3bbf8cb3646cc429b"


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _locked(path, expected):
    raw = path.read_bytes()
    if _sha(raw) != expected:
        raise ValueError("Digest mismatch: " + path.name)
    return json.loads(raw)


def _gate():
    # Always check the separate post-discovery gate before opening any cohort
    # metadata. The hash of the source reserve manifest is fixed in policy.
    if not GATE.is_file():
        raise RuntimeError("The reserve requires a new frozen experiment")
    data = json.loads(GATE.read_text())
    if not isinstance(data, dict) or data.get("reserve") != EXPECTED:
        raise ValueError("The confirmation experiment is not bound to this reserve")
    return data


def _check_source(meta, role):
    expected = N_RESERVE if role == "reserve" else N_MAIN
    if meta.get("purpose") != role or set(meta["panels"]) != set(SPLITS):
        raise ValueError("Expected the correct five datasets")
    for s, n in expected.items():
        if meta["panels"][s]["images"] != n:
            raise ValueError("Unexpected cohort count")


def _read(path, fingerprint, expected):
    d = _locked(path, fingerprint)
    if not isinstance(d, dict) or len(d) != expected["images"]:
        raise ValueError("Panel size mismatch")
    n = empty = 0
    for r in d.values():
        if not all(
            isinstance(r[q], str) and re.fullmatch("[0-9a-f]{64}", r[q])
            for q in ("sha256", "pixel_sha256")
        ):
            raise ValueError("Bad frame identifier")
        mask = r["valid"]
        if len(r["boxes"]) != len(mask) or not all(isinstance(x, bool) for x in mask):
            raise ValueError("Invalid masks")
        if len(r["wh"]) != 2 or any(type(v) is not int or v <= 0 for v in r["wh"]):
            raise ValueError("Missing frame shape")
        b = np.asarray(r["boxes"], "d").reshape(-1, 4)
        if len(b) != len(mask) or not np.isfinite(b).all():
            raise ValueError("Missing or non-finite labels")
        good = b[np.asarray(mask, bool)]
        if (
            (good[:, 2:] <= 0).any()
            or (good[:, :2] + good[:, 2:] <= 0).any()
            or (good[:, :2] >= r["wh"]).any()
        ):
            raise ValueError("Invalid valid target")
        n += sum(mask)
        empty += int(not len(b))
    if (n, empty) != (expected["faces"], expected["empty"]):
        raise ValueError("Annotation count mismatch")
    return d


@lru_cache(maxsize=1)
def _check_inventory(paths, main_sha, reserve_sha):
    main, hold, primary_folder, reserve_folder = paths
    original = _locked(main, main_sha)
    current = _locked(hold, reserve_sha)
    _check_source(original, "main")
    _check_source(current, "reserve")
    for attr in ["seed", "history", "prior_lock", "prior_files", "near_guard"]:
        if original[attr] != current[attr]:
            raise ValueError("The two panels have different histories")
    seen_id = set()
    seen_sha = set()
    seen_pix = set()
    for meta, folder in [(original, primary_folder), (current, reserve_folder)]:
        for split in SPLITS:
            spec = meta["panels"][split]
            rows = _read(folder / (split + ".json"), spec["sha256"], spec)
            for k, r in rows.items():
                # Different datasets may legitimately have the same numeric ID.
                if (
                    (split, k) in seen_id
                    or r["sha256"] in seen_sha
                    or r["pixel_sha256"] in seen_pix
                ):
                    raise ValueError("ID, file, or decoded-pixel overlap")
                seen_id.add((split, k))
                seen_sha.add(r["sha256"])
                seen_pix.add(r["pixel_sha256"])
    return len(seen_sha)


def _meta():
    _gate()
    paths = (MAIN_LOCK, LOCK, PRIMARY, RESERVE)
    if _check_inventory(paths, EXPECTED_MAIN, EXPECTED) != sum(N_MAIN.values()) + sum(
        N_RESERVE.values()
    ):
        raise ValueError("Incomplete audit")
    return _locked(LOCK, EXPECTED)


def table(split):
    if split not in SPLITS:
        raise ValueError("Reserve split must be one of the five declared names")
    spec = _meta()["panels"][split]
    return _read(RESERVE / (split + ".json"), spec["sha256"], spec)


def _decode(row):
    # Keep imports data-independent for pre-lock controller setup.
    import cv2

    raw = (RESERVE / "frames" / row["sha256"]).read_bytes()
    if _sha(raw) != row["sha256"]:
        raise ValueError("Changed reserve image")
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if (
        im is None
        or list(im.shape[1::-1]) != row["wh"]
        or _sha(im) != row["pixel_sha256"]
    ):
        raise ValueError("Unexpected decode or changed image content")
    return im


def images(split):
    for key, row in table(split).items():
        yield key, _decode(row)


def ground_truth(split):
    return {
        k: (np.asarray(r["boxes"], "d").reshape(-1, 4), np.asarray(r["valid"], bool))
        for k, r in table(split).items()
    }


def verify(check_images=True):
    """Read & check all ten manifests and optionally the reserve image bytes.

    Primary image files are never opened. A fresh inventory check is forced
    here, while table() can reuse prior disjointness verification in-process.
    """
    _gate()
    _check_inventory.cache_clear()
    meta = _meta()
    if check_images:
        for split in SPLITS:
            for row in table(split).values():
                _decode(row)
    return meta
