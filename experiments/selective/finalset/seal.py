"""Seal validated stages without creating or using experiment-opening gates."""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import catalog as c
from . import quality, screen
from .assets import CD_SHA, DATA, MMD, OUT, REV, SEED, SHA, sha
from .oi import CACHE, TABLES

ASSIGNMENT = "4b7c981a50a3b134633b4685d2c307cbe4bdf711c58540180b7a10a249e47dc3"
ROLES = {"primary": "lock.json", "confirm": "confirm_lock.json"}


def materialize(records, s, folder):
    if s in ("afw", "pascal"):
        images = {k: img for k, img, *_ in c.source_matrix(s)}
    for k, v in records.items():
        path = folder / "frames" / v["sha256"]
        if not path.exists():
            if s in ("afw", "pascal"):
                c.write_once(path, images[k])
            else:
                source = (MMD / "images" / k) if s == "mmd" else (CACHE / (k + ".jpg"))
                path.hardlink_to(source)
        if path.is_symlink() or sha(path) != v["sha256"]:
            raise ValueError("Changed source frame")


def check_fresh(folder, source, expected_thumb):
    """A second full file read and decode. The screen itself used the sources."""

    def one(q):
        k, v = q
        blob = (folder / "frames" / v["sha256"]).read_bytes()
        if c.digest(blob) != v["sha256"]:
            raise ValueError("Bad archive digest")
        h, wh, t = c.fingerprint(blob)
        if (
            h != v["pixel_sha256"]
            or list(wh) != v["wh"]
            or not np.array_equal(t, expected_thumb[k])
        ):
            raise ValueError("New decode differs")

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(one, source.items()))


def table_stats(records, s, folder):
    path = folder / (s + ".json")
    c.write_once(path, c.encode(records))
    if c.checked(path, sha(path)) != records:
        raise ValueError("Manifest round-trip failure")
    cnt = Counter(r["scene"] for r in records.values())
    spec = {
        "sha256": sha(path),
        "images": len(records),
        "faces": sum(sum(r["valid"]) for r in records.values()),
        "ignored": sum(len(r["valid"]) - sum(r["valid"]) for r in records.values()),
        "empty": sum(not r["boxes"] for r in records.values()),
        "ignore_only": sum(
            bool(r["boxes"]) and not any(r["valid"]) for r in records.values()
        ),
        "strata": dict(Counter(r["stratum"] for r in records.values())),
        "scenes": len(cnt),
        "multi_image_scenes": sum(n > 1 for n in cnt.values()),
        "max_scene": max(cnt.values()),
    }
    if s == "mmd":
        spec["sensitivity"] = quality.summary(records)
    return spec


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    if any(
        (OUT / p).exists()
        for p in [*ROLES.values(), "freeze.json", "confirm_freeze.json"]
    ):
        raise FileExistsError("Selection already sealed or opened")
    plan = c.checked(screen.DATA_PATH, ASSIGNMENT)
    for name, h in plan["stats"]["catalog_sha256"].items():
        if sha(c.SRC / name) != h:
            raise ValueError("Catalog changed")
    if (
        plan["stats"]["rules"] != screen.RULES
        or plan["stats"]["local_geometric"]["policy"] != screen.local.POLICY
    ):
        raise ValueError("Rules differ from screen")
    prior, _, _, old_ids, _, _, _ = screen.read()
    seen_file = {h for h, _ in prior}
    seen_pixel = {p for _, p in prior}
    seen_id = set(old_ids)
    known_scenes = {}
    roster = {}
    panels = {stage: {} for stage in ROLES}
    mmd_anns = c.checked(MMD / "annotations.json", c.MMD_ANN)
    for stage in ROLES:
        folder = DATA / stage
        (folder / "frames").mkdir(parents=True, exist_ok=True)
        roster[stage] = []
        for s in screen.ACTIVE:
            rows = json.loads((c.SRC / (s + ".json")).read_bytes())["rows"]
            arr = np.load(c.SRC / (s + ".npy"), allow_pickle=False)
            by_key = {r["id"]: r for r in rows}
            thumbs = {r["id"]: thumb for r, thumb in zip(rows, arr, strict=True)}
            records = {}
            for k, m in plan[stage][s].items():
                v = by_key[k].copy()
                if v.pop("id") != k or v["sha256"] != m["sha256"]:
                    raise ValueError("Wrong source assignment")
                if (
                    (s, k) in seen_id
                    or v["sha256"] in seen_file
                    or v["pixel_sha256"] in seen_pixel
                ):
                    raise ValueError("Cross-study duplicate")
                seen_file.add(v["sha256"])
                seen_pixel.add(v["pixel_sha256"])
                seen_id.add((s, k))
                v["scene"] = m["scene"]
                if known_scenes.setdefault(v["scene"], (stage, s)) != (stage, s):
                    raise ValueError("Shared scene between stages or domains")
                v["stratum"] = screen.stratum(s, v)
                if s == "mmd":
                    name = k + ".json"
                    ann = c.checked(MMD / "annotations" / name, mmd_anns[name])
                    v["quality"] = quality.mmd(v, ann)
                records[k] = v
                roster[stage].append(
                    (
                        c.digest(c.encode([s, k])),
                        v["sha256"],
                        v["pixel_sha256"],
                        v["scene"],
                    )
                )
            materialize(records, s, folder)
            check_fresh(folder, records, thumbs)
            panels[stage][s] = table_stats(records, s, folder)
            print(stage, s, len(records), panels[stage][s]["faces"], flush=True)
        if {p.name for p in (folder / "frames").iterdir()} != {
            r[1] for r in roster[stage]
        }:
            raise ValueError("Unexpected frame in stage")
    references = {
        "initial": 73310,
        "earlier_studies": 4064,
        "additional_make_ml": 176,
        "total_files": len(prior),
        "total_pixels": len({p for _, p in prior}),
    }
    inventory = {
        "schema": "finalset.1",
        "seed": SEED,
        "references": references,
        "source_sha256": {
            "history": c.HISTORY_SHA,
            "previous_lock": c.LOCKS,
            "make_ml": c.MASK_SHA,
            "dark_face": c.DARK_SHA,
            "afw_pascal": SHA,
            "annotations_commit": REV,
            "mmd_v4_directory": CD_SHA,
            "mmd_annotations": c.MMD_ANN,
            "mmd_files": c.MMD_IMAGES,
            "oi_annotation": TABLES,
            "oi_files": c.OI_SHA,
        },
        "assignment_sha256": ASSIGNMENT,
        "quality": quality.RULES,
        "screen": plan["stats"],
        "shared_ids": 0,
        "shared_files": 0,
        "shared_pixels": 0,
        "shared_scenes": 0,
        "split_sizes": {k: len(v) for k, v in roster.items()},
        "roster_sha256": {k: c.digest(c.encode(sorted(v))) for k, v in roster.items()},
        "verified_second_decode": sum(len(v) for v in roster.values()),
    }
    c.write_once(OUT / "audit.json", c.encode(inventory))
    for stage, filename in ROLES.items():
        meta = {
            "purpose": stage,
            "schema": "finalset.1",
            "seed": SEED,
            "panels": panels[stage],
            "audit_sha256": sha(OUT / "audit.json"),
            "roster_sha256": inventory["roster_sha256"][stage],
        }
        c.write_once(OUT / filename, c.encode(meta))
        print(stage, "lock", sha(OUT / filename), flush=True)


if __name__ == "__main__":
    build()
