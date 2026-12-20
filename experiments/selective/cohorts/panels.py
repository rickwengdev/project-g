"""Prepare disjoint evaluation cohorts. The public loader accepts main panel IDs only."""

import hashlib
import json
from collections import Counter
from io import BytesIO
from pathlib import Path
from xml.etree.ElementTree import fromstring
from zipfile import ZipFile

import numpy as np
from PIL import Image

from dataset import decode
from experiments.adapt import panels as old
from experiments.direction.blind import unused
from experiments.l4 import novel
from experiments.robust.data import UFDD, ufdd_truth

from . import assets
from .assets import OUT, ROOT, SEED, order, sha
from .near import LIMITS, META, Guard

SPLITS = ("ufdd", "fddb", "mask", "oi", "dark")
N_MAIN = {"ufdd": 448, "fddb": 512, "mask": 320, "oi": 1024, "dark": 512}
N_RESERVE = {"ufdd": 128, "fddb": 256, "mask": 96, "oi": 512, "dark": 256}
LOCK = OUT / "lock.json"
RESERVE_LOCK = OUT / "reserve_lock.json"
PRIMARY = ROOT / "main"
RESERVE = ROOT / "reserve"


def _ufdd():
    _, wider = unused()
    train, hashes, old_ids = old.index_ufdd(wider)
    used = set(old_ids)
    aliases = {Path(k).name: k for k in hashes}
    if len(aliases) != len(hashes):
        raise ValueError("Ambiguous UFDD aliases")
    used.update(aliases[k] for k in old.table("ufdd"))
    if len(used) != 5492 or len(hashes) != 6424:
        raise ValueError("Unexpected UFDD inventory")
    ids = {im["file_name"]: str(im["id"]) for im in train["images"]}
    gt = ufdd_truth(list(ids.values()), train)
    pool = set(hashes) - used
    if not pool <= set(ids):
        raise ValueError("Unlabeled UFDD image")
    with ZipFile(UFDD) as z:
        for name in order(pool):
            boxes, valid = gt[ids[name]]
            raw = z.read(name)
            yield Path(name).name, raw, boxes, valid, (384, 384), {}


def _fddb():
    data, gt = old.fddb_pool()
    used = set(old.historical(old.FD_HISTORY, 512)) | set(old.table("fddb"))
    if len(used) != 768:
        raise ValueError("FDDB inventory drift")
    for key in order(set(data) - used):
        boxes = np.array([novel.rectangle(t) for t in gt[key]], "d").reshape(-1, 4)
        yield key, data[key], boxes, np.ones(len(boxes), bool), None, {}


def _mask():
    if sha(old.MASK) != old.MASK_SHA:
        raise ValueError("Changed Make ML release")
    used = set(old.table("extra"))
    with ZipFile(old.MASK) as z:
        keys = {f"maksssksksss{i}" for i in range(853)}
        if set(z.namelist()) != {f"images/{k}.png" for k in keys} | {
            f"annotations/{k}.xml" for k in keys
        }:
            raise ValueError("Make ML file pairing mismatch")
        for k in order(keys - used):
            xml = fromstring(z.read("annotations/" + k + ".xml"))
            if xml.findtext("filename") != k + ".png":
                raise ValueError(k)
            w, h = [int(xml.findtext("size/" + n)) for n in ["width", "height"]]
            arr = []
            cats = []
            clipped = 0
            for obj in xml.findall("object"):
                cls = obj.findtext("name")
                if (
                    cls not in ("with_mask", "without_mask", "mask_weared_incorrect")
                    or obj.findtext("difficult") != "0"
                ):
                    raise ValueError("Unexpected Make ML class/ignore")
                x, y, a, b = [
                    int(obj.findtext("bndbox/" + tag))
                    for tag in ("xmin", "ymin", "xmax", "ymax")
                ]
                if not (1 <= x < a <= w + 1 and 1 <= y < b <= h + 1):
                    raise ValueError(k)
                clipped += int(a > w or b > h)
                arr.append([x - 1, y - 1, min(a, w) - x, min(b, h) - y])
                cats.append(cls)
            if not arr:
                raise ValueError("Missing annotation")
            yield (
                k,
                z.read(f"images/{k}.png"),
                np.array(arr, "d"),
                np.ones(len(arr), bool),
                (w, h),
                {"classes": cats, "clipped": clipped},
            )


def _oi(label, groups, boxes, stats):
    old_ids = set(old.historical(old.OI_HISTORY, 4784)) | set(old.table("oi"))
    if len(old_ids) != 5040:
        raise ValueError("OI inventory drift")
    for k in groups[label]:
        if k in old_ids:
            stats["previous_id"] += 1
            continue
        path = assets.retrieve(k)
        if path is None:
            stats["unavailable"] += 1
            continue
        raw = path.read_bytes()
        try:
            with Image.open(BytesIO(raw)) as im:
                w, h = im.size
                if im.getexif().get(274, 1) != 1:
                    stats["exif"] += 1
                    continue
                im.verify()
        except (OSError, ValueError, SyntaxError):
            stats["invalid_file"] += 1
            continue
        arr = np.asarray(boxes.get(k, []), "d").reshape(-1, 4)
        if bool(len(arr)) != bool(label):
            raise ValueError("Human verification disagreement")
        yield (
            k,
            raw,
            arr * [w, h, w, h],
            np.ones(len(arr), bool),
            (w, h),
            {"verified": label},
        )


def _dark():
    assets.get_dark()
    with ZipFile(assets.DARK) as z:
        keys = {str(i) for i in range(1, 6001)}
        expected = {f"dark_face/image/{k}.png" for k in keys} | {
            f"dark_face/label/{k}.txt" for k in keys
        }
        if set(z.namelist()) != expected or len(z.namelist()) != len(expected):
            raise ValueError("DARK FACE inventory mismatch")
        gt = {}
        for k in sorted(keys):
            rows = (
                z.read("dark_face/label/" + k + ".txt")
                .decode("ascii")
                .strip()
                .splitlines()
            )
            n = int(rows[0])
            b = np.array([list(map(int, r.split())) for r in rows[1:]], "d")
            if n < 1 or b.shape != (n, 4):
                raise ValueError("DARK FACE count mismatch")
            gt[k] = b
        if sum(map(len, gt.values())) != 50399:
            raise ValueError("DARK FACE annotation drift")
        for k in order(keys):
            b = gt[k].copy()
            b[:, 2:] -= b[:, :2]
            yield (
                k,
                z.read("dark_face/image/" + k + ".png"),
                b,
                np.ones(len(b), bool),
                None,
                {},
            )


def encode(record, domain, guard, stats, output):
    key, raw, boxes, valid, wh, extra = record
    if not np.isfinite(boxes).all() or boxes.shape != (len(valid), 4):
        raise ValueError("Invalid shapes")
    if domain == "dark":
        with Image.open(BytesIO(raw)) as im:
            wh = im.size
            if im.format != "PNG":
                raise ValueError("Expected original PNG")
        if (
            (boxes[:, :2] < 0).any()
            or (boxes[:, 2:] <= 0).any()
            or (boxes[:, :2] + boxes[:, 2:] >= wh).any()
        ):
            stats["invalid_dark_frame"] += 1
            return None
    err, entry = guard.check(raw)
    if err:
        stats[err] += 1
        return None
    w, h = entry["wh"]
    if wh is not None and (w, h) != wh:
        raise ValueError(f"{domain} {key}: frame dimensions differ")
    gt = boxes[valid]
    if (
        (gt[:, 2:] <= 0).any()
        or (gt[:, :2] + gt[:, 2:] <= 0).any()
        or (gt[:, :2] >= [w, h]).any()
    ):
        raise ValueError("Invalid or entirely outside face")
    entry.update(boxes=boxes.tolist(), valid=valid.tolist(), **extra)
    dest = output / "frames" / entry["sha256"]
    if not dest.exists():
        if domain == "oi":
            dest.hardlink_to(ROOT / "test" / (key + ".jpg"))
        else:
            dest.write_bytes(raw)
    if sha(dest) != entry["sha256"]:
        raise ValueError("Incorrect stored record")
    return entry


def collect(domain, groups, boxes, guard):
    stats = Counter()
    totals = [N_MAIN[domain], N_RESERVE[domain]]
    dataset = [{}, {}]
    if domain == "oi":
        sources = [_oi(c, groups, boxes, stats) for c in [0, 1]]
    else:
        sources = [
            {"ufdd": _ufdd, "fddb": _fddb, "mask": _mask, "dark": _dark}[domain]()
        ]
    for src in sources:
        for count, output, d in zip(totals, [PRIMARY, RESERVE], dataset, strict=True):
            need = count // len(sources)
            got = 0
            for r in src:
                key = r[0]
                entry = encode(r, domain, guard, stats, output)
                if entry is None:
                    continue
                if key in d:
                    raise ValueError("Duplicate ID")
                d[key] = entry
                got += 1
                if got == need:
                    break
            if got != need:
                raise ValueError((domain, count, got))
    print(domain, totals, dict(stats), flush=True)
    return [{k: d[k] for k in order(d)} for d in dataset], dict(stats)


def record_manifest(items, folder):
    result = {}
    for domain, d in items.items():
        path = folder / (domain + ".json")
        path.write_text(json.dumps(d, allow_nan=False, separators=(",", ":")) + "\n")
        record = {
            "images": len(d),
            "faces": sum(sum(r["valid"]) for r in d.values()),
            "empty": sum(not r["boxes"] for r in d.values()),
            "sha256": sha(path),
        }
        if domain == "mask":
            record["classes"] = dict(
                Counter(c for r in d.values() for c in r["classes"])
            )
            record["clipped"] = sum(r["clipped"] for r in d.values())
        if domain == "dark":
            record["original_dims"] = dict(
                Counter("x".join(map(str, r["wh"])) for r in d.values())
            )
        result[domain] = record
    return result


def prepare():
    if LOCK.exists() or RESERVE_LOCK.exists():
        raise FileExistsError("A selection is already sealed")
    OUT.mkdir(parents=True, exist_ok=True)
    for folder in (PRIMARY, RESERVE):
        (folder / "frames").mkdir(parents=True, exist_ok=True)
    guard = Guard()
    origin = guard.size
    both = [{}, {}]
    stats = {}
    groups, boxes = assets.oi_candidates()
    for s in SPLITS:
        items, log = collect(s, groups, boxes, guard)
        stats[s] = log
        both[0][s], both[1][s] = items
    count = sum(N_MAIN.values()) + sum(N_RESERVE.values())
    if len(guard.pixels) != origin + count or len(guard.blobs) != origin + count:
        raise ValueError("Wrong number of unique images")
    if any(set(both[0][s]) & set(both[1][s]) for s in SPLITS):
        raise ValueError("Overlapping split IDs")
    base = {
        "seed": SEED,
        "history": sha(META),
        "prior_files": origin,
        "exact_overlap": 0,
        "pixel_overlap": 0,
        "near_guard": LIMITS,
        "exclusions": stats,
        "oi_pool": [len(g) for g in groups],
        "oid_v5_sha256": assets.CSV_SHA,
        "dark_face_sha256": assets.DARK_SHA,
        "mask_sha256": old.MASK_SHA,
        "prior_lock": sha(old.LOCK),
    }
    for purpose, folder, items, lock in zip(
        ["main", "reserve"], [PRIMARY, RESERVE], both, [LOCK, RESERVE_LOCK], strict=True
    ):
        value = {"purpose": purpose, **base, "panels": record_manifest(items, folder)}
        with lock.open("x") as f:
            f.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
        print(purpose, sha(lock), flush=True)


def table(split):
    if split not in SPLITS:
        raise ValueError("Main panel only")
    path = PRIMARY / (split + ".json")
    meta = json.loads(LOCK.read_text())
    if meta.get("purpose") != "main" or sha(path) != meta["panels"][split]["sha256"]:
        raise ValueError("Modified or wrong panel")
    return json.loads(path.read_text())


def images(split):
    for key, v in table(split).items():
        p = PRIMARY / "frames" / v["sha256"]
        raw = p.read_bytes()
        if hashlib.sha256(raw).hexdigest() != v["sha256"]:
            raise ValueError("Modified image bytes")
        yield key, decode(raw)


def ground_truth(split):
    return {
        k: (np.asarray(v["boxes"], "d").reshape(-1, 4), np.asarray(v["valid"], bool))
        for k, v in table(split).items()
    }


if __name__ == "__main__":
    prepare()
