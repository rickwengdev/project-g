"""Prospective evaluation on previously unused files. Only image and label sources, never scores."""

import hashlib
import json
import re
import shutil
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from dataset import decode
from experiments.l4 import novel
from experiments.robust.data import OI, UFDD, annotations, digest, ufdd_truth

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "data"
ROOT = DATA / "adapt/panels"
OUT = PROJECT / "reports/adapt/panels"
SEED = 813410
OI_HISTORY = (*novel.MANIFESTS, "l4/confirm/oi.json")
UF_HISTORY = (
    "robust/new.json",
    "colab/ufdd.json",
    "colab/audit_ufdd.json",
    "budget/audit_ufdd.json",
    "l4/audit_ufdd.json",
    "l4/confirm/ufdd.json",
)
FD_HISTORY = ("l4/novel/panel.json", "l4/confirm/fddb.json")


def order(seq):
    return sorted(
        seq, key=lambda key: hashlib.sha256(f"{SEED}:{key}".encode()).digest()
    )


def historical(names, expected):
    used = {}
    for name in names:
        items = json.loads((DATA / name).read_text())
        if set(items).intersection(used):
            raise ValueError(f"Prior ID reuse: {name}")
        used.update(items)
    if len(used) != expected or len(set(used.values())) != len(used):
        raise ValueError(f"Prior set changed: {names[0]}")
    return used


def eligible():
    old = historical(OI_HISTORY, 4784)
    skip = set(old)
    present = set()
    for row in annotations(True):
        key = row["ImageID"]
        present.add(key)
        if any(row[f] != "0" for f in ("IsGroupOf", "IsDepiction", "IsInside")):
            skip.add(key)
    cls = {
        row["ImageID"]: int(row["Confidence"])
        for row in annotations(False)
        if row["Source"] == "verification"
    }
    return [
        order(
            k
            for k, c in cls.items()
            if c == label and (k in present) == bool(label) and k not in skip
        )
        for label in (0, 1)
    ]


def retrieve(key):
    if not re.fullmatch(r"[a-f0-9]{16}", key):
        raise ValueError(key)
    target = ROOT / "oi" / f"{key}.jpg"
    if not target.exists():
        tmp = target.with_suffix(".partial")
        cached = OI / target.name
        if cached.exists():
            shutil.copyfile(cached, tmp)
        else:
            r = subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--max-time",
                    "35",
                    "--retry",
                    "2",
                    f"https://open-images-dataset.s3.amazonaws.com/validation/{key}.jpg",
                    "-o",
                    str(tmp),
                ],
                capture_output=True,
                check=False,
            )
            if r.returncode:
                return None
        tmp.replace(target)
    try:
        with Image.open(target) as img:
            if img.getexif().get(274, 1) != 1:
                return None
        if min(decode(target.read_bytes()).shape[:2]) <= 0:
            return None
    except (OSError, ValueError, AttributeError):
        return None
    return digest(target)


def prefetch():
    groups = eligible()
    print("OI candidates after ID filter", list(map(len, groups)), flush=True)
    with ThreadPoolExecutor(10) as pool:
        for keys in groups:
            for i in range(0, 160, 32):
                print(
                    i,
                    sum(bool(h) for h in pool.map(retrieve, keys[i : i + 32])),
                    flush=True,
                )


SPLITS = ("ufdd", "oi", "fddb", "extra")
MASK_SHA = "cabae358a60492a1b96da0510c31475414b64100480ae52cadbe00753bbef904"
MASK_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/andrewmvd/face-mask-detection"
)
MASK = ROOT / "mask.zip"
LOCK = OUT / "lock.json"
FRAMES = ROOT / "frames"


def index_ufdd(wider):
    """Recover both older fit/dev partitions solely from published IDs and image digests."""
    source = json.loads((PROJECT / "experiments/direction/protocol.json").read_text())[
        "external"
    ]
    for name in ("images.zip", "annotations.zip"):
        if digest(UFDD.parent / name) != source[name]:
            raise ValueError("Changed UFDD release")
    with ZipFile(UFDD) as z:
        hashes = {
            k: hashlib.sha256(z.read(k)).digest()
            for k in z.namelist()
            if k.lower().endswith(".jpg")
        }
    with ZipFile(UFDD.parent / "annotations.zip") as z:
        train = json.loads(z.read("annotations/ufdd_train.json"))
        dev = json.loads(z.read("annotations/ufdd_val.json"))
    pool = sorted(train["images"], key=lambda im: im["id"])
    valid = {im["file_name"] for im in dev["images"]}
    if (
        len(valid) != 628
        or len(pool) != 5796
        or set(hashes) != valid | {im["file_name"] for im in pool}
    ):
        raise ValueError("UFDD membership mismatch")
    seen = wider | {hashes[k] for k in valid}
    fit = set()
    for j in np.random.default_rng(61429).permutation(len(pool)):
        k = pool[j]["file_name"]
        if hashes[k] not in seen:
            fit.add(k)
            seen.add(hashes[k])
        if len(fit) == 1024:
            break
    old = valid | fit | set(historical(UF_HISTORY, 3584).values())
    if len(old) != 5236:
        raise ValueError("Wrong old UFDD split")
    return train, hashes, old


def archive_hashes():
    from experiments.direction.blind import unused

    _, wider = unused()
    train, hashes, old_uf = index_ufdd(wider)
    known = wider.copy()
    counts = {"WIDER_train_val": len(wider)}
    for slug in ["direction/WIDER_test.zip", "cross/195.zip"]:
        with ZipFile(DATA / slug) as z:
            raw = {
                hashlib.sha256(z.read(k)).digest()
                for k in z.namelist()
                if k.lower().endswith(".jpg")
            }
        counts[slug] = len(raw)
        known.update(raw)
    for slug in ["agedb.tar.gz", "frontier/lfw.tgz"]:
        with tarfile.open(DATA / slug, "r|gz") as z:
            raw = {
                hashlib.sha256(z.extractfile(item).read()).digest()
                for item in z
                if item.isfile()
                and item.name.lower().endswith((".jpg", ".jpeg", ".png"))
            }
        counts[slug] = len(raw)
        known.update(raw)
    for slug, n, group in [("oi", 4784, OI_HISTORY), ("fddb", 512, FD_HISTORY)]:
        counts[slug] = n
        known.update(bytes.fromhex(h) for h in historical(group, n).values())
    known.update(hashes[k] for k in old_uf)
    counts["ufdd"] = len(old_uf)
    return train, hashes, old_uf, known, counts


def fddb_pool():
    for name, h in novel.ASSETS.items():
        if novel.sha(novel.ROOT / name) != h:
            raise ValueError("Missing pinned FDDB source")
    gt = novel.ellipses()
    data = {}
    with tarfile.open(novel.ROOT / "originalPics.tar.gz", "r|gz") as z:
        for item in z:
            k = item.name.removeprefix("originalPics/").removesuffix(".jpg")
            if item.isfile() and k in gt:
                raw = z.extractfile(item).read()
                if k in data and raw != data[k]:
                    raise ValueError("FDDB archive conflict")
                data[k] = raw
    if set(data) != set(gt):
        raise ValueError("FDDB incomplete")
    return data, gt


def oi_pool(known):
    from collections import defaultdict

    groups = eligible()
    print("OI pool", list(map(len, groups)), flush=True)
    accepted = {}
    with ThreadPoolExecutor(10) as pool:
        for keys in groups:
            collected = 0
            for start in range(0, len(keys), 32):
                batch = keys[start : start + 32]
                for key, h in zip(batch, pool.map(retrieve, batch), strict=True):
                    if not h or bytes.fromhex(h) in known:
                        continue
                    accepted[key] = h
                    known.add(bytes.fromhex(h))
                    collected += 1
                    if collected == 128:
                        break
                if collected == 128:
                    break
            if collected != 128:
                raise ValueError("Not enough OI candidates")
    boxes = defaultdict(list)
    for row in annotations(True):
        key = row["ImageID"]
        if key in accepted:
            x, y, x2, y2 = [float(row[q]) for q in ("XMin", "YMin", "XMax", "YMax")]
            if not 0 <= x < x2 <= 1 or not 0 <= y < y2 <= 1:
                raise ValueError("Bad OI box")
            boxes[key].append([x, y, x2 - x, y2 - y])
    if len(boxes) != 128:
        raise ValueError("OI label imbalance")
    items = {}
    for key in order(accepted):
        path = ROOT / "oi" / (key + ".jpg")
        with Image.open(path) as im:
            w, h = im.size
        b = np.array(boxes[key], "d").reshape(-1, 4) * [w, h, w, h]
        items[key] = entry(path.read_bytes(), b, np.ones(len(b), bool), expected=(w, h))
    return items, [len(g) for g in groups]


def entry(raw, b, valid, expected=None):
    img = decode(raw)
    h, w = img.shape[:2]
    if expected is not None and expected != (w, h):
        raise ValueError(f"Dimension mismatch {(w, h)} {expected}")
    if not np.isfinite(b).all() or b.shape != (len(valid), 4):
        raise ValueError("Annotation shape")
    if np.any((b[:, 2:] <= 0).any(1) & valid):
        raise ValueError("Degenerate face")
    if np.any((b[valid, :2] + b[valid, 2:] <= 0) | (b[valid, :2] >= [w, h])):
        raise ValueError("Outside image")
    sha = hashlib.sha256(raw).hexdigest()
    dest = FRAMES / sha
    if not dest.exists():
        dest.write_bytes(raw)
    if digest(dest) != sha:
        raise ValueError("Frame mismatch")
    return {"sha256": sha, "boxes": b.tolist(), "valid": valid.tolist(), "wh": [w, h]}


def mask_pool(known):
    from collections import Counter
    from xml.etree.ElementTree import fromstring

    if not MASK.exists():
        subprocess.run(
            [
                "curl",
                "-fLsS",
                "--max-time",
                "300",
                "--retry",
                "2",
                MASK_URL,
                "-o",
                str(MASK),
            ],
            check=True,
        )
    if digest(MASK) != MASK_SHA:
        raise ValueError("Make ML release changed")
    counts = Counter()
    stats = Counter()
    subset = {}
    with ZipFile(MASK) as z:
        names = {f"maksssksksss{i}" for i in range(853)}
        expected = {f"images/{k}.png" for k in names} | {
            f"annotations/{k}.xml" for k in names
        }
        if set(z.namelist()) != expected:
            raise ValueError("Unexpected Make ML release")
        for k in order(names):
            xml = fromstring(z.read(f"annotations/{k}.xml"))
            if xml.findtext("filename") != k + ".png":
                raise ValueError("Annotation filename")
            w, h = [int(xml.findtext("size/" + s)) for s in ("width", "height")]
            boxes = []
            cats = []
            clipped = 0
            for obj in xml.findall("object"):
                cls = obj.findtext("name")
                if (
                    cls not in ("with_mask", "without_mask", "mask_weared_incorrect")
                    or obj.findtext("difficult") != "0"
                ):
                    raise ValueError("Unexpected class/ignore")
                x, y, x2, y2 = [
                    int(obj.findtext("bndbox/" + s))
                    for s in ("xmin", "ymin", "xmax", "ymax")
                ]
                if not (1 <= x < x2 <= w + 1 and 1 <= y < y2 <= h + 1):
                    raise ValueError("Bad VOC endpoints")
                if x2 > w or y2 > h:
                    clipped += 1
                # VOC one-based inclusive endpoints to the local inclusive convention.
                boxes.append([x - 1, y - 1, min(x2, w) - x, min(y2, h) - y])
                cats.append(cls)
            if not boxes:
                raise ValueError("Missing person annotation")
            counts.update(cats)
            stats["full_clip_count"] += clipped
            raw = z.read(f"images/{k}.png")
            sha = hashlib.sha256(raw).digest()
            if sha in known:
                stats["duplicate_or_prior"] += 1
                continue
            known.add(sha)
            if len(subset) < 256:
                stats.update(cats)
                stats["selected_clip_count"] += clipped
                subset[k] = entry(
                    raw, np.asarray(boxes, "d"), np.ones(len(boxes), bool), (w, h)
                )
    if sum(counts.values()) != 4072 or len(subset) != 256:
        raise ValueError("Mask pool count")
    return subset, dict(stats), dict(counts)


def prepare():
    if LOCK.exists():
        raise FileExistsError("This cohort was already locked")
    OUT.mkdir(exist_ok=True, parents=True)
    FRAMES.mkdir(exist_ok=True, parents=True)
    (ROOT / "oi").mkdir(exist_ok=True)
    train, uh, used_uf, known, counts = archive_hashes()
    old = known.copy()
    print("Previously used", len(known), counts, flush=True)
    data, gt = fddb_pool()
    fh = {k: hashlib.sha256(v).digest() for k, v in data.items()}
    fd = {}
    full_uf = set(uh.values())
    for k in order(set(data) - set(historical(FD_HISTORY, 512))):
        if fh[k] in known or fh[k] in full_uf:
            continue
        known.add(fh[k])
        boxes = np.array([novel.rectangle(v) for v in gt[k]], "d").reshape(-1, 4)
        fd[k] = entry(data[k], boxes, np.ones(len(boxes), bool))
        if len(fd) == 256:
            break
    del data
    known.update(fh.values())
    uf = {}
    file_ids = {i["file_name"]: str(i["id"]) for i in train["images"]}
    target = ufdd_truth(list(file_ids.values()), train)
    with ZipFile(UFDD) as z:
        for k in order(set(uh) - used_uf):
            if uh[k] in known:
                continue
            known.add(uh[k])
            uf[Path(k).name] = entry(z.read(k), *target[file_ids[k]], (384, 384))
            if len(uf) == 256:
                break
    known.update(full_uf)
    print("FDDB / UFDD", len(fd), len(uf), flush=True)
    oi, remaining = oi_pool(known)
    extra, stats, full = mask_pool(known)
    cohorts = {"ufdd": uf, "fddb": fd, "oi": oi, "extra": extra}
    files = {
        bytes.fromhex(v["sha256"]) for items in cohorts.values() for v in items.values()
    }
    if len(files) != 1024 or files.intersection(old):
        raise ValueError("Duplicate image")
    manifests = {}
    for split, items in cohorts.items():
        if len(items) != 256:
            raise ValueError(split)
        p = ROOT / (split + ".json")
        p.write_text(json.dumps(items, allow_nan=False, separators=(",", ":")) + "\n")
        manifests[split] = {
            "images": len(items),
            "faces": sum(sum(v["valid"]) for v in items.values()),
            "empty": sum(not v["boxes"] for v in items.values()),
            "sha256": digest(p),
        }
    summary = {
        "seed": SEED,
        "prior_counts": counts,
        "prior_unique_sha256": len(old),
        "exact_file_overlap": 0,
        "unique_images": len(files),
        "panels": manifests,
        "oi_remaining_before_download_negative_positive": remaining,
        "mask": {
            "url": MASK_URL,
            "sha256": MASK_SHA,
            "all_labels": full,
            "selected_and_audit": stats,
        },
        "previous_manifest_sha256": {
            k: digest(DATA / k) for k in (*OI_HISTORY, *FD_HISTORY, *UF_HISTORY)
        },
    }
    with LOCK.open("x") as out:
        out.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(manifests, flush=True)


def table(split):
    if split not in SPLITS:
        raise ValueError(split)
    p = ROOT / f"{split}.json"
    if digest(p) != json.loads(LOCK.read_text())["panels"][split]["sha256"]:
        raise ValueError("Panel modified")
    return json.loads(p.read_text())


def images(split):
    for k, v in table(split).items():
        p = FRAMES / v["sha256"]
        raw = p.read_bytes()
        if hashlib.sha256(raw).hexdigest() != v["sha256"]:
            raise ValueError(k)
        yield k, decode(raw)


def ground_truth(split):
    return {
        k: (np.asarray(v["boxes"], "d").reshape(-1, 4), np.asarray(v["valid"], bool))
        for k, v in table(split).items()
    }


if __name__ == "__main__":
    prepare()
