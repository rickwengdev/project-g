"""Construct an offline image and annotation inventory for isolation checks.

No detector, feature model, prediction file, or blind score is loaded.
The two earlier prospective manifests contribute only file identifiers and
fixed hashes. Previously used image bytes are decoded only for de-duplication.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
from scipy.io import loadmat

from . import assets, oi
from .assets import BASE, DATA, MMD, ordered, sha

SPLITS = ("afw", "pascal", "mmd", "oi", "dark")
PRIOR = BASE / "data/selective/cohorts"
REPORTS = BASE / "reports/selective/cohorts"
HISTORY = PRIOR / "history.npz"
HISTORY_SHA = "cc5b5c4c97f4c7f06da08bbcca0c2725fd575234253f519791e92e87d957f57a"
MASK = BASE / "data/adapt/panels/mask.zip"
MASK_SHA = "cabae358a60492a1b96da0510c31475414b64100480ae52cadbe00753bbef904"
LOCKS = {
    "main": "d5c6ec06ccb2f2f308f5841b2c82b1cf5a16e438066f6af3bbf8cb3646cc429b",
    "reserve": "450ea29115e2abb2670a006d9ba55cea58a07df1dc0c4139cf393de210392a39",
}
DARK = PRIOR / "dark_face_part001.zip"
DARK_SHA = "30244fab28c6729e089e039098d078297714dbb4b5d7348a3b96f205bb5c0a54"
DARK_GAP = 10
MMD_ANN = "6f883e883cdb984d75d9c3cb67f8a3a8bd385e0f904175189e9c4692c8019177"
MMD_IMAGES = "b28bcf3fdbabc9e5fe9fbd585c60a4022fe8c31763117bc44fe2cd8154db44dd"
OI_SHA = "3e86da12dffe7c8477142652d983df0d2e3e515ec9cafa8571f62f8911572e6e"
FACE_CLASSES = {
    "face_with_mask",
    "face_no_mask",
    "face_other_covering",
    "face_with_mask_incorrect",
}
SRC = DATA / "catalog"
cv2.setNumThreads(1)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def checked(path, expected):
    b = path.read_bytes()
    if digest(b) != expected:
        raise ValueError("Unrecognized artifact " + path.name)
    return json.loads(b)


def write_once(path, b):
    if path.exists():
        if path.read_bytes() != b:
            raise FileExistsError("Content changed: " + path.name)
    else:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(b)
        tmp.replace(path)


def encode(x):
    return (
        json.dumps(
            x, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False
        )
        + "\n"
    ).encode()


def fingerprint(blob):
    im = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    if im is None or im.ndim != 3 or im.shape[2] != 3:
        raise ValueError("Invalid decode")
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    t = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    return digest(im), tuple(im.shape[1::-1]), t


def earlier():
    """No labels from earlier panels are rendered, inspected or used."""
    seen = set()
    for label, h in LOCKS.items():
        path = REPORTS / ("lock.json" if label == "main" else "reserve_lock.json")
        meta = checked(path, h)
        if meta["purpose"] != label:
            raise ValueError("Incorrect historical cohort")
        for split in sorted(meta["panels"]):
            manifest = checked(
                PRIOR / label / (split + ".json"), meta["panels"][split]["sha256"]
            )
            for k, row in manifest.items():
                key = (split, k)
                if key in seen or not re.fullmatch("[a-f0-9]{64}", row["sha256"]):
                    raise ValueError("Historical collision")
                seen.add(key)
                yield label, split, k, row["sha256"], row["pixel_sha256"]
    if len(seen) != 4064:
        raise ValueError("Incomplete preceding cohorts")


def extra_history():
    if sha(HISTORY) != HISTORY_SHA or sha(MASK) != MASK_SHA:
        raise ValueError("Prior references changed")
    with np.load(HISTORY, allow_pickle=False) as h:
        blobs = set(h["sha"].astype("U64"))
        pixels = set(h["pix"].astype("U64"))
    if len(blobs) != 73310 or len(pixels) != 73310:
        raise ValueError("Wrong initial history size")
    rows = list(earlier())
    thumb = []
    ids = []

    def decode(r):
        label, _split, _k, h, pix = r
        raw = (PRIOR / label / "frames" / h).read_bytes()
        if digest(raw) != h:
            raise ValueError("Changed historical bytes")
        px, _, t = fingerprint(raw)
        if px != pix:
            raise ValueError("Historical decode mismatch")
        return h, px, t

    with ThreadPoolExecutor(3) as pool:
        for h, pix, t in pool.map(decode, rows):
            if h in blobs or pix in pixels:
                raise ValueError("Previous panel leak")
            blobs.add(h)
            pixels.add(pix)
            thumb.append(t)
            ids.append((h, pix))
    with ZipFile(MASK) as z:
        names = sorted(k for k in z.namelist() if k.endswith(".png"))
        if len(names) != 853:
            raise ValueError("Make ML inventory")
        for k in names:
            raw = z.read(k)
            h = digest(raw)
            if h in blobs:
                continue
            p, _, t = fingerprint(raw)
            blobs.add(h)
            pixels.add(p)
            thumb.append(t)
            ids.append((h, p))
    if len(ids) != 4064 + 176:
        raise ValueError("Unexpected Make ML remainder")
    write_once(SRC / "prior.json", encode(ids))
    save_thumbs("prior", thumb)
    print(
        "Additional historical references", len(rows), len(ids) - len(rows), flush=True
    )


def save_thumbs(s, arr):
    t = np.asarray(arr, dtype=np.uint8)
    if t.ndim != 3 or t.shape[1:] != (32, 32):
        raise ValueError("Unexpected thumbnail shape")
    b = io.BytesIO()
    np.save(b, t, allow_pickle=False)
    write_once(SRC / (s + ".npy"), b.getvalue())


def box_xywh(rects, matlab=False):
    b = np.asarray(rects, dtype="d").reshape(-1, 4).copy()
    # Manual MATLAB boxes use one-based inclusive corner coordinates.
    # The zero-based MMD format permits x_max==w and y_max==h.
    if matlab:
        # The shared flags() scorer adds one for inclusive-pixel IoU.
        # Shift BOTH endpoints before computing their difference.
        b -= 1
    b[:, 2:] -= b[:, :2]
    return b


def valid_geometry(b, wh):
    return (
        np.isfinite(b).all()
        and np.all(b[:, :2] >= 0)
        and np.all(b[:, 2:] > 0)
        and np.all(b[:, :2] + b[:, 2:] <= np.asarray(wh) + 1.0e-8)
    )


def source_matrix(s):
    ann = {"afw": assets.AFW, "pascal": assets.PASCAL}[s]
    fn = s + ".zip"
    if sha(DATA / ann) != assets.SHA[ann] or sha(DATA / fn) != assets.SHA[fn]:
        raise ValueError("Changed ECCV release")
    rows = loadmat(DATA / ann, simplify_cells=True, variable_names=["Annotations"])[
        "Annotations"
    ]
    with ZipFile(DATA / fn) as z:
        members = [n for n in z.namelist() if n.endswith(".jpg")]
        names = {Path(k).name: k for k in members}
        if (
            set(names) != {v["imgname"] for v in rows}
            or len(members) != len(rows)
            or len(names) != len(rows)
        ):
            raise ValueError("Unmatched files")
        nbox, nvalid = 0, 0
        for row in rows:
            a = np.asarray(row["objects"], "d").reshape(-1, 6)
            if (
                row["flags"] != 0
                or np.any(a[:, 4] != 0)
                or not np.isin(a[:, 5], [0, 1]).all()
            ):
                raise ValueError("Unexpected ignore policy")
            k = row["imgname"]
            valid = a[:, 5] == 0
            nbox += len(valid)
            nvalid += int(valid.sum())
            yield (
                k,
                z.read(names[k]),
                box_xywh(a[:, :4], True),
                valid,
                tuple(row["imgsize"][:2]),
                {},
                None,
            )
        if (nbox, nvalid) != {"afw": (545, 474), "pascal": (1635, 1580)}[s]:
            raise ValueError("Annotation drift")


def read_mmd():
    index = checked(MMD / "annotations.json", MMD_ANN)
    files = checked(MMD / "images.json", MMD_IMAGES)
    folder = MMD / "annotations"
    if (
        len(index) != 4327
        or len(files) != 4326
        or sha(folder / "train.csv") != index["train.csv"]
    ):
        raise ValueError("MMD integrity")
    # In v4 the *_header order* is misleading. These values occur in the
    # JSON's [left, top, right, bottom] order. Do not swap fields 2 and 3.
    with (folder / "train.csv").open() as f:
        csv_rows = Counter(
            (
                r["name"],
                r["classname"],
                tuple(int(r[k]) for k in ("x1", "x2", "y1", "y2")),
            )
            for r in csv.DictReader(f)
        )
    cnt = Counter()
    tally = Counter()
    for k, h in files.items():
        if not re.fullmatch(r"[0-9]+\.(jpg|jpeg|png)", k):
            raise ValueError("Bad member name")
        ann = checked(folder / (k + ".json"), index[k + ".json"])
        if ann["FileName"] != k or len(ann["Annotations"]) != ann["NumOfAnno"]:
            raise ValueError("Changed annotation keys")
        names = []
        boxes = []
        accessory = []
        for a in ann["Annotations"]:
            cls = a["classname"]
            rect = a["BoundingBox"]
            if a["Confidence"] != 1 or a["isProtected"] or len(rect) != 4:
                raise ValueError("Unexpected MMD metadata")
            cnt[k, cls, tuple(rect)] += 1
            tally[cls] += 1
            if cls in FACE_CLASSES:
                boxes.append(rect)
                names.append(cls)
            elif cls.startswith("face_") and cls != "face_shield":
                raise ValueError("New face class")
            else:
                accessory.append((cls, rect))
        blob = (MMD / "images" / k).read_bytes()
        if digest(blob) != h:
            raise ValueError("Image source mismatch")
        yield (
            k,
            blob,
            box_xywh(boxes),
            np.ones(len(names), dtype=bool),
            None,
            {"classes": names},
            accessory,
        )
    if (
        cnt != csv_rows
        or sum(tally.values()) != 15412
        or sum(tally[c] for c in FACE_CLASSES) != 7271
    ):
        raise ValueError("MMD CSV or label disagreement")


def read_oi():
    index = checked(oi.CACHE / "source.json", OI_SHA)
    data = oi.labels()
    if set(index) != set(data) or len(data) != 201:
        raise ValueError("OI inventory")
    for k, h in index.items():
        b = (oi.CACHE / (k + ".jpg")).read_bytes()
        if digest(b) != h:
            raise ValueError("Changed OI image")
        with Image.open(io.BytesIO(b)) as im:
            wh = im.size
        boxes = np.asarray(data[k], "d").reshape(-1, 4) * [*wh, *wh]
        yield (
            k,
            b,
            boxes,
            np.ones(len(boxes), bool),
            wh,
            {"verified": int(bool(len(boxes)))},
            None,
        )


def nearest(times, t):
    idx = bisect_left(times, t)
    return min(abs(t - v) for v in times[max(0, idx - 1) : idx + 1])


def old_dark():
    return {h for _, s, _, h, _ in earlier() if s == "dark"}


def times(z):
    """Extract only time separations from the public source, not EXIF location."""
    old = old_dark()
    reserved = []
    current = {}
    epoch = datetime(2000, 1, 1)

    def when(k):
        blob = z.read("dark_face/image/" + k + ".png")
        with Image.open(io.BytesIO(blob)) as im:
            stamp = im.getexif().get_ifd(34665).get(36867)
            t = int(
                (datetime.strptime(stamp, "%Y:%m:%d %H:%M:%S") - epoch).total_seconds()
            )
        return k, digest(blob) in old, t

    with ThreadPoolExecutor(3) as pool:
        for k, used, t in pool.map(when, map(str, range(1, 6001))):
            if used:
                reserved.append(t)
            else:
                current[k] = t
    if len(reserved) != len(old) or len(reserved) != 768:
        raise ValueError("Unexpected prior timestamps")
    return sorted(reserved), current


def read_dark(stats):
    if sha(DARK) != DARK_SHA:
        raise ValueError("Changed DARK FACE")
    with ZipFile(DARK) as z:
        used, free = times(z)
        stats["prior_file"] = len(used)
        # Prefer a candidate with an unused time, even before the visual screen.
        # Dates never enter a manifest, only relative offsets for later screening.
        acceptable = {k: v for k, v in free.items() if nearest(used, v) > DARK_GAP}
        stats["prior_window"] = len(free) - len(acceptable)
        base = min(acceptable.values())
        for k in ordered(acceptable, "dark"):
            label = (
                z.read("dark_face/label/" + k + ".txt")
                .decode("ascii")
                .strip()
                .splitlines()
            )
            b = np.array([list(map(int, r.split())) for r in label[1:]], "d")
            if int(label[0]) < 1 or b.shape != (int(label[0]), 4):
                raise ValueError("Bad DARK FACE count")
            extra = {
                "offset": acceptable[k] - base,
                "gap": nearest(used, acceptable[k]),
            }
            yield (
                k,
                z.read("dark_face/image/" + k + ".png"),
                box_xywh(b),
                np.ones(len(b), bool),
                None,
                extra,
                None,
            )


def mmd_check(boxes, accessory):
    """Exclude whole frames with suspected duplicate or missing faces; never add boxes."""
    lo = boxes[:, :2]
    hi = lo + boxes[:, 2:]
    area = boxes[:, 2:].prod(1)
    inter = (
        (np.minimum(hi[:, None], hi[None]) - np.maximum(lo[:, None], lo[None]))
        .clip(0)
        .prod(2)
    )
    if np.any(np.triu(inter / (area[:, None] + area[None] - inter), k=1) >= 0.80):
        return "overlapping_face_labels"
    on_face = {
        "mask_surgical",
        "mask_colorful",
        "eyeglasses",
        "sunglasses",
        "face_shield",
        "goggles",
        "gas_mask",
        "balaclava_ski_mask",
    }
    for cls, r in accessory:
        if cls not in on_face:
            continue
        p, q = np.array(r, "d").reshape(2, 2)
        if np.any(p >= q):
            return "invalid_accessory"
        overlap = (np.minimum(q, hi) - np.maximum(p, lo)).clip(0).prod(1)
        if not np.any(overlap >= 0.20 * np.minimum(area, (q - p).prod())):
            return "orphan_accessory"
    return None


def process(s, row):
    k, blob, b, valid, shape, extra, acc = row
    if b.shape != (len(valid), 4):
        raise ValueError("Annotation length mismatch")
    if not len(b) and s != "oi":
        return "no_face_annotation", None
    try:
        with Image.open(io.BytesIO(blob)) as im:
            wh = im.size
            if im.format not in ("JPEG", "PNG") or im.getexif().get(274, 1) != 1:
                return "orientation_or_format", None
            if shape is not None and wh != shape:
                raise ValueError("Incorrect source dimensions")
            if wh[0] * wh[1] > 60_000_000:
                return "over_60mp", None
    except (OSError, SyntaxError):
        return "damaged_image", None
    limit = np.asarray(wh) - int(s in {"afw", "pascal"})
    if not valid_geometry(b, limit):
        return "invalid_geometry", None
    if s == "mmd":
        error = mmd_check(b, acc)
        if error:
            return error, None
    p, actual, thumb = fingerprint(blob)
    if wh != actual:
        raise ValueError("Decode dimensions changed")
    rec = {
        "id": k,
        "sha256": digest(blob),
        "pixel_sha256": p,
        "wh": wh,
        "boxes": b.tolist(),
        "valid": valid.tolist(),
        **extra,
    }
    return rec, thumb


def source(s):
    stats = Counter()
    if s == "dark":
        iterator = read_dark(stats)
    elif s in {"afw", "pascal"}:
        iterator = source_matrix(s)
    elif s == "oi":
        iterator = read_oi()
    elif s == "mmd":
        iterator = read_mmd()
    else:
        raise ValueError(s)
    out = []
    thumbs = []
    with ThreadPoolExecutor(3) as pool:
        batch = []

        def drain():
            for future in batch:
                rec, t = future.result()
                if t is None:
                    stats[rec] += 1
                else:
                    out.append(rec)
                    thumbs.append(t)
            batch.clear()

        for row in iterator:
            batch.append(pool.submit(process, s, row))
            if len(batch) == 20:
                drain()
        drain()
    if len({r["id"] for r in out}) != len(out):
        raise ValueError("Duplicate names")
    print(s, "eligible", len(out), dict(stats), flush=True)
    save_thumbs(s, thumbs)
    write_once(SRC / (s + ".json"), encode({"rows": out, "exclusions": stats}))


if __name__ == "__main__":
    import sys

    SRC.mkdir(parents=True, exist_ok=True)
    for s in sys.argv[1:] or ["prior", *SPLITS]:
        if s == "prior":
            extra_history()
        else:
            source(s)
