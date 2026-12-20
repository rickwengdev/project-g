"""Source image inventory and conservative, label-blind near-duplicate screening."""

import hashlib
import json
import tarfile
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

import cv2
import numpy as np

from experiments.adapt import panels as old
from experiments.l4 import novel
from experiments.robust.data import OI, UFDD

from .assets import OUT, ROOT, sha

THUMB = 32
LIMITS = {
    "phash_hamming_max": 7,
    "dhash_hamming_max": 8,
    "max_thumbnail_mae": 7.0,
    "min_centered_correlation": 0.982,
    "thumbnail_side": THUMB,
}
HISTORY = ROOT / "history.npz"
META = OUT / "history.json"
DATA = old.DATA
cv2.setNumThreads(1)


def source_images():
    """Only original image bytes identified by archived panel IDs; no predictions."""
    wider = set()
    for slug in (
        "single/train.zip",
        "val.zip",
        "direction/WIDER_test.zip",
        "cross/195.zip",
    ):
        with ZipFile(DATA / slug) as z:
            for key in sorted(z.namelist()):
                if key.lower().endswith(".jpg"):
                    blob = z.read(key)
                    if slug in ("single/train.zip", "val.zip"):
                        wider.add(hashlib.sha256(blob).digest())
                    yield slug, blob
    if len(wider) != 16103:
        raise ValueError("Unexpected WIDER release")
    _, _, uf = old.index_ufdd(wider)
    with ZipFile(UFDD) as z:
        for key in sorted(uf):
            yield "ufdd", z.read(key)
    for slug in ("agedb.tar.gz", "frontier/lfw.tgz"):
        with tarfile.open(DATA / slug, "r|gz") as z:
            for item in z:
                if item.isfile() and item.name.lower().endswith(
                    (".jpg", ".jpeg", ".png")
                ):
                    yield slug, z.extractfile(item).read()
    for key, h in sorted(old.historical(old.OI_HISTORY, 4784).items()):
        path = OI / (key + ".jpg")
        if sha(path) != h:
            raise ValueError("OI hash")
        yield "oi", path.read_bytes()
    for h in sorted(old.historical(old.FD_HISTORY, 512).values()):
        p = novel.ROOT / (h + ".jpg")
        if sha(p) != h:
            raise ValueError("FDDB hash")
        yield "fddb", p.read_bytes()
    for s in old.SPLITS:
        for v in old.table(s).values():
            path = old.FRAMES / v["sha256"]
            if sha(path) != v["sha256"]:
                raise ValueError("Adaptation inventory changed")
            yield "adapt/" + s, path.read_bytes()


def hashes(t):
    dct = cv2.dct(t.astype(np.float32))[:8, :8].ravel()[1:]
    ph = np.packbits(np.r_[False, dct > np.median(dct)]).view(np.uint64)[0]
    small = cv2.resize(t, (9, 8), interpolation=cv2.INTER_AREA)
    dh = np.packbits(small[:, 1:] > small[:, :-1]).view(np.uint64)[0]
    return ph, dh


def fingerprint(raw):
    x = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if x is None:
        raise ValueError("Bad decode")
    h, w = x.shape[:2]
    pix = hashlib.sha256(x).hexdigest()
    thumb = cv2.resize(
        cv2.cvtColor(x, cv2.COLOR_BGR2GRAY),
        (THUMB, THUMB),
        interpolation=cv2.INTER_AREA,
    )
    return pix, (w, h), thumb


def build_history():
    OUT.mkdir(parents=True, exist_ok=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    if HISTORY.exists() or META.exists():
        raise FileExistsError("Prior inventory exists")
    count = {}
    history = []
    pixels = []
    dims = []
    thumbs = []
    seen = set()
    with ThreadPoolExecutor(4) as pool:
        work = []

        def drain():
            for f in work:
                p, d, t = f.result()
                pixels.append(p)
                dims.append(d)
                thumbs.append(t)
            work.clear()

        for label, raw in source_images():
            code = hashlib.sha256(raw).hexdigest()
            if code in seen:
                continue
            seen.add(code)
            count[label] = count.get(label, 0) + 1
            history.append(code)
            work.append(pool.submit(fingerprint, raw))
            if len(work) == 64:
                drain()
                if len(seen) % 1024 == 0:
                    print("history", label, len(seen), flush=True)
        drain()
    if len(history) != 72286 + 1024 or len(pixels) != len(history):
        raise ValueError(count)
    ph, dh = np.array([hashes(t) for t in thumbs], dtype=np.uint64).T
    with HISTORY.with_suffix(".tmp").open("wb") as f:
        np.savez(
            f,
            sha=np.asarray(history, "S64"),
            pix=np.asarray(pixels, "S64"),
            wh=np.array(dims, np.int32),
            thumb=np.array(thumbs),
            ph=ph,
            dh=dh,
        )
    HISTORY.with_suffix(".tmp").replace(HISTORY)
    report = {
        "count": count,
        "unique_files": len(history),
        "unique_pixels": len(set(pixels)),
        "archive_sha256": sha(HISTORY),
        "sorted_prior_sha256": hashlib.sha256(
            "".join(sorted(history)).encode()
        ).hexdigest(),
        "near": LIMITS,
        "previous_lock": sha(old.LOCK),
    }
    META.write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


class Guard:
    def __init__(self, capacity=10000):
        manifest = json.loads(META.read_text())
        if manifest["archive_sha256"] != sha(HISTORY) or manifest[
            "previous_lock"
        ] != sha(old.LOCK):
            raise ValueError("Prior inventory changed")
        self.size = manifest["unique_files"]
        self.initial = self.size
        n = self.size + capacity
        self.ph = np.empty(n, "u8")
        self.dh = np.empty(n, "u8")
        self.thumbs = np.empty((n, THUMB, THUMB), "u1")
        with np.load(HISTORY, allow_pickle=False) as prev:
            self.blobs = set(prev["sha"].astype("U64").tolist())
            self.pixels = set(prev["pix"].astype("U64").tolist())
            self.ph[: self.size] = prev["ph"]
            self.dh[: self.size] = prev["dh"]
            self.thumbs[: self.size] = prev["thumb"]

    def check(self, raw):
        h = hashlib.sha256(raw).hexdigest()
        if h in self.blobs:
            return "file", None
        pixel, wh, thumb = fingerprint(raw)
        if pixel in self.pixels:
            return "pixel", None
        for flip in (False, True):
            t = thumb[:, ::-1] if flip else thumb
            ph, dh = hashes(t)
            candidates = np.flatnonzero(
                (
                    np.bitwise_count(ph ^ self.ph[: self.size])
                    <= LIMITS["phash_hamming_max"]
                )
                | (
                    np.bitwise_count(dh ^ self.dh[: self.size])
                    <= LIMITS["dhash_hamming_max"]
                )
            )
            if not len(candidates):
                continue
            a = t.astype("f").reshape(-1)
            b = self.thumbs[candidates].astype("f").reshape(len(candidates), -1)
            mae = np.abs(b - a).mean(axis=1)
            a -= a.mean()
            b -= b.mean(1, keepdims=True)
            corr = (b * a).sum(1) / (
                np.linalg.norm(b, axis=1) * np.linalg.norm(a)
            ).clip(1.0e-8)
            near = np.flatnonzero(
                (mae <= LIMITS["max_thumbnail_mae"])
                | (corr >= LIMITS["min_centered_correlation"])
            )
            if len(near):
                origin = "prior" if candidates[near[0]] < self.initial else "selected"
                return "near_" + origin + ("_flip" if flip else ""), None
        self.ph[self.size], self.dh[self.size] = hashes(thumb)
        self.thumbs[self.size] = thumb
        self.blobs.add(h)
        self.pixels.add(pixel)
        self.size += 1
        return None, {"sha256": h, "pixel_sha256": pixel, "wh": wh}


if __name__ == "__main__":
    build_history()
