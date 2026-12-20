"""Public readers for the final study. No file access at import.

Access requires a separately frozen method protocol bound to the requested
stage. Opening one stage never opens the other stage's manifest or pictures.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[3]
DATA = BASE / "data/selective/finalset"
OUT = BASE / "reports/selective/finalset"
SPLITS = ("afw", "pascal", "mmd", "oi")
SEED = 24122289
EXPECTED = "275a73343e65bde4672db4e8f3b0029e3d6815e08c5c946a6433bfc631eb58fc"
EXPECTED_CONFIRM = "483b5d55c06411ccca78484f647db5bd8ac2034ff2233f9345a1eea33181b04f"
N_PRIMARY = dict(zip(SPLITS, (143, 593, 2950, 141), strict=True))
N_CONFIRM = dict(zip(SPLITS, (61, 254, 1266, 59), strict=True))


def _digest(b):
    return hashlib.sha256(b).hexdigest()


def _encode(x):
    return (
        json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def _check(p, expected):
    raw = p.read_bytes()
    if _digest(raw) != expected:
        raise ValueError("Unapproved digest for " + p.name)
    return json.loads(raw)


def _label_check(split, row):
    for field in ("sha256", "pixel_sha256", "scene"):
        if not re.fullmatch(r"[a-f0-9]{64}", row[field]):
            raise ValueError("Invalid fingerprint")
    if (
        not isinstance(row["wh"], list)
        or len(row["wh"]) != 2
        or any(type(v) is not int or v <= 0 for v in row["wh"])
    ):
        raise ValueError("Bad image shape")
    flags = row["valid"]
    boxes = np.asarray(row["boxes"], "d").reshape(-1, 4)
    if len(flags) != len(boxes) or not all(isinstance(v, bool) for v in flags):
        raise ValueError("Invalid ignore flags")
    wh = np.asarray(row["wh"]) - int(split in ("afw", "pascal"))
    if (
        not np.isfinite(boxes).all()
        or (boxes[:, :2] < 0).any()
        or (boxes[:, 2:] <= 0).any()
        or (boxes[:, :2] + boxes[:, 2:] > wh + 1.0e-8).any()
    ):
        raise ValueError("Non-finite or out-of-bounds face")
    if split != "oi" and not flags:
        raise ValueError("Missing positives")
    if split == "oi" and (bool(flags) != bool(row["verified"]) or not all(flags)):
        raise ValueError("OI human verification disagreement")
    if split == "mmd":
        q = row["quality"]
        if (
            not all(flags)
            or len(row["classes"]) != len(flags)
            or len(q["face_consistency"]) != len(flags)
        ):
            raise ValueError("MMD label length")
        if type(q["strict"]) is not bool or q["strict"] == any(
            q["annotation_flags"].values()
        ):
            raise ValueError("MMD sensitivity flags")


def _decode(path, row):
    import cv2

    blob = path.read_bytes()
    if path.is_symlink() or _digest(blob) != row["sha256"]:
        raise ValueError("Bad image digest")
    x = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    if (
        x is None
        or list(x.shape[1::-1]) != row["wh"]
        or _digest(x) != row["pixel_sha256"]
    ):
        raise ValueError("Decoded pixels differ")
    return x


@dataclass(frozen=True)
class Reader:
    stage: str
    EXPECTED: str
    LOCK: Path
    GATE: Path
    folder: Path
    SPLITS = SPLITS

    @property
    def sizes(self):
        return N_PRIMARY if self.stage == "primary" else N_CONFIRM

    def _meta(self):
        if not self.GATE.is_file():
            raise RuntimeError(
                f"The {self.stage} panel requires a separate experiment freeze"
            )
        gate = json.loads(self.GATE.read_bytes())
        if (
            not isinstance(gate, dict)
            or gate.get("stage") != self.stage
            or gate.get("finalset") != self.EXPECTED
        ):
            raise ValueError("Wrong experiment gate or data lock")
        meta = _check(self.LOCK, self.EXPECTED)
        if (
            meta.get("purpose") != self.stage
            or meta.get("schema") != "finalset.1"
            or meta.get("seed") != SEED
            or set(meta["panels"]) != set(SPLITS)
        ):
            raise ValueError("Invalid final panel")
        audit = _check(self.LOCK.parent / "audit.json", meta["audit_sha256"])
        if (
            audit["seed"] != SEED
            or audit["schema"] != meta["schema"]
            or audit["roster_sha256"][self.stage] != meta["roster_sha256"]
            or any(
                audit[k]
                for k in (
                    "shared_ids",
                    "shared_files",
                    "shared_pixels",
                    "shared_scenes",
                )
            )
            or audit["references"]["total_files"] != 77550
        ):
            raise ValueError("Unverified independence")
        return meta

    def table(self, split):
        if split not in SPLITS:
            raise ValueError("Unknown finalset domain")
        spec = self._meta()["panels"][split]
        rows = _check(self.folder / (split + ".json"), spec["sha256"])
        if len(rows) != spec["images"] or len(rows) != self.sizes[split]:
            raise ValueError("Image count mismatch")
        n = ignored = empty = 0
        for row in rows.values():
            _label_check(split, row)
            n += sum(row["valid"])
            ignored += len(row["valid"]) - sum(row["valid"])
            empty += not row["valid"]
        if (n, ignored, empty) != (spec["faces"], spec["ignored"], spec["empty"]):
            raise ValueError("Unexpected target totals")
        return rows

    def images(self, split):
        for k, row in self.table(split).items():
            yield k, _decode(self.folder / "frames" / row["sha256"], row)

    def ground_truth(self, split):
        return {
            k: (
                np.asarray(v["boxes"], "d").reshape(-1, 4),
                np.asarray(v["valid"], bool),
            )
            for k, v in self.table(split).items()
        }

    def scene_ids(self, split):
        """Contiguous block numbers in sorted image ID order, for shared draws."""
        rows = self.table(split)
        return np.unique([rows[k]["scene"] for k in sorted(rows)], return_inverse=True)[
            1
        ].astype(np.int64)

    def sensitivity_ids(self, split):
        """Subset for a secondary whole-image restriction. No box is relabeled."""
        return {
            k
            for k, row in self.table(split).items()
            if split != "mmd" or row["quality"]["strict"]
        }

    def verify(self, check_images=True):
        meta = self._meta()
        roster = []
        seen_files = set()
        seen_pixels = set()
        scene_domains = {}
        for s in SPLITS:
            rows = self.table(s)
            for key, r in rows.items():
                h, p, scene = r["sha256"], r["pixel_sha256"], r["scene"]
                if (
                    h in seen_files
                    or p in seen_pixels
                    or scene_domains.setdefault(scene, s) != s
                ):
                    raise ValueError("Duplicate file, pixels or cross-domain scene")
                seen_files.add(h)
                seen_pixels.add(p)
                roster.append((_digest(_encode([s, key])), h, p, scene))
                if check_images:
                    _decode(self.folder / "frames" / h, r)
        if _digest(_encode(sorted(roster))) != meta["roster_sha256"]:
            raise ValueError("Changed panel roster")
        return meta


primary = Reader(
    "primary", EXPECTED, OUT / "lock.json", OUT / "freeze.json", DATA / "primary"
)
confirm = Reader(
    "confirm",
    EXPECTED_CONFIRM,
    OUT / "confirm_lock.json",
    OUT / "confirm_freeze.json",
    DATA / "confirm",
)
LOCK = primary.LOCK
GATE = primary.GATE
table = primary.table
images = primary.images
ground_truth = primary.ground_truth
scene_ids = primary.scene_ids
sensitivity_ids = primary.sensitivity_ids
verify = primary.verify
