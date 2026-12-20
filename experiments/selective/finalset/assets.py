"""Fetch public assets with fixed provenance. Never extract or run untrusted code."""

from __future__ import annotations

import hashlib
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile, crc32

import requests

BASE = Path(__file__).resolve().parents[3]
DATA = BASE / "data/selective/finalset"
OUT = BASE / "reports/selective/finalset"
SEED = 24122289
MMD = DATA / "mmd"
URL = "https://www.kaggle.com/api/v1/datasets/download/wobotintelligence/face-mask-detection-dataset?datasetVersionNumber=4"
SIZE = 2682771423
CD_OFFSET = 2681485753
CD_SHA = "0aede11efcc4e9458fd3992395d9ec4486d3915c757e2d90af9328a2f5552d26"
PASCAL = "Annotations_Face_PASCALLayout_large_fixed.mat"
AFW = "new_annotations_AFW.mat"
REV = "d5f4d0b1bef7ee55c84cc177a3172105ab63a243"
ANN_URL = f"https://raw.githubusercontent.com/zzmcdc/face-eval/{REV}/annotations/"
ARCHIVES = {
    "afw": "1Kl2Cjy8IwrkYDwMbe_9DVuAwTHJ8fjev",
    "pascal": "1p7dDQgYh2RBPUZSlOQVU4PgaSKlq64ik",
}
SHA = {
    "afw.zip": "9e5750d9739609cf98e8c0f873e1e7ae00b5f6597824e169fd3795dd88dec241",
    "pascal.zip": "5a32828bccf131680b7dec75875785a5c7141aa3b84d7eca7b74c3fb9bcc973f",
    PASCAL: "9d3c0627ba788f6c02e6a963e8c6d54a5ce2ad1f08aec8f192c2a4efb639a5ff",
    AFW: "951dea379573ec9ca1cfc777bbde0a19267c230ce4a7fe1c0b89a2130278f2d0",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ordered(keys, stratum):
    def priority(key):
        return hashlib.sha256(f"{SEED}/{stratum}/{key}".encode()).digest()

    return sorted(keys, key=priority)


def fetch_archive(name):
    path = DATA / name
    if not path.exists():
        with requests.Session() as session:
            if name.endswith(".zip"):
                identifier = ARCHIVES[path.stem]
                resp = session.get(
                    "https://drive.google.com/uc",
                    params={"id": identifier, "export": "download"},
                    stream=True,
                    timeout=35,
                )
                resp.raise_for_status()
                if resp.headers.get("Content-Type", "").startswith("text/html"):
                    t = resp.raw.read(65000, decode_content=True).decode()
                    args = dict(re.findall('name="([^"]+)" value="([^"]+)"', t))
                    if (
                        "Google Drive can" not in t
                        or 'id="download-form"' not in t
                        or args.get("id") != identifier
                        or args.get("export") != "download"
                        or set(args) != {"confirm", "uuid", "id", "export"}
                    ):
                        raise RuntimeError("No public Google Drive file")
                    resp.close()
                    resp = session.get(
                        "https://drive.usercontent.google.com/download",
                        params=args,
                        stream=True,
                        timeout=70,
                    )
            else:
                resp = session.get(ANN_URL + name, stream=True, timeout=20)
            with resp:
                resp.raise_for_status()
                tmp = path.with_suffix(".part")
                limit = 120000000 if name.endswith(".zip") else 1000000
                with tmp.open("wb") as f:
                    for b in resp.iter_content(2**20):
                        if f.tell() + len(b) > limit:
                            raise ValueError("Overlong response")
                        f.write(b)
                if sha(tmp) != SHA[name]:
                    raise ValueError("Changed download")
                tmp.replace(path)
    if sha(path) != SHA[name]:
        raise ValueError("Changed source")


def range_read(start, end):
    """A bounded, half-open HTTP range. Never download a full fallback archive."""
    if not 0 <= start < end <= SIZE or end - start > 64 * 2**20:
        raise ValueError("Unexpected MMD range")
    for i in range(5):
        try:
            with requests.get(
                URL,
                headers={
                    "Range": f"bytes={start}-{end - 1}",
                    "Accept-Encoding": "identity",
                },
                stream=True,
                timeout=(18, 90),
            ) as r:
                if (
                    r.status_code != 206
                    or r.headers.get("Content-Range")
                    != f"bytes {start}-{end - 1}/{SIZE}"
                ):
                    raise ValueError(f"Unexpected HTTP range response {r.status_code}")
                data = bytearray()
                for part in r.iter_content(2**20):
                    if len(data) + len(part) > end - start:
                        raise ValueError("Too many bytes")
                    data.extend(part)
                if len(data) != end - start:
                    raise ValueError("Short response")
                return data
        except (requests.RequestException, ValueError):
            if i == 4:
                raise
            time.sleep(2**i)


class Window(io.RawIOBase):
    """Seekable view exposing only the pinned ZIP directory and one contiguous block."""

    def __init__(self, tail, start=0, block=b""):
        super().__init__()
        self.tail, self.start, self.block, self.pos = tail, start, block, 0

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        p = (0, self.pos, SIZE)[whence] + offset
        if p < 0:
            raise OSError("Negative offset")
        self.pos = p
        return p

    def read(self, n=-1):
        stop = SIZE if n < 0 else min(SIZE, self.pos + n)
        if self.pos >= stop:
            return b""
        if self.pos >= CD_OFFSET:
            b = self.tail[self.pos - CD_OFFSET : stop - CD_OFFSET]
        elif self.start <= self.pos and stop <= self.start + len(self.block):
            b = self.block[self.pos - self.start : stop - self.start]
        else:
            raise ValueError("Attempt to read unrequested ZIP bytes")
        self.pos = stop
        return bytes(b)


def directory():
    MMD.mkdir(parents=True, exist_ok=True)
    p = MMD / "directory.bin"
    tail = p.read_bytes() if p.exists() else range_read(CD_OFFSET, SIZE)
    if (
        len(tail) != SIZE - CD_OFFSET
        or hashlib.sha256(tail[:-22]).hexdigest() != CD_SHA
    ):
        raise ValueError("MMD directory changed")
    if not p.exists():
        p.write_bytes(tail)
    with ZipFile(Window(tail)) as z:
        items = z.infolist()
    if len(items) != 10353 or len({x.filename for x in items}) != len(items):
        raise ValueError("MMD inventory")
    return tail, sorted(items, key=lambda x: x.header_offset)


def paired(items):
    images = {}
    anns = {}
    for x in items:
        name = Path(x.filename).name
        if re.fullmatch(r"[0-9]+\.(?:jpe?g|png)", name, re.IGNORECASE):
            images[name] = x
        if re.fullmatch(r"[0-9]+\.(?:jpe?g|png)\.json", name, re.IGNORECASE):
            anns[name[:-5]] = x
    if len(images) != 6024 or len(anns) != 4326 or not set(anns).issubset(images):
        raise ValueError("Changed MMD pairing")
    return anns, {k: images[k] for k in anns}


def mmd_assets(images=False):
    tail, items = directory()
    anns, files = paired(items)
    assets = files if images else anns
    folder = MMD / ("images" if images else "annotations")
    folder.mkdir(exist_ok=True)
    wanted = {v.filename for v in assets.values()}
    if not images:
        wanted.update({"train.csv"})
    segments = []
    for i, e in enumerate(items):
        if e.filename not in wanted:
            continue
        offset = e.header_offset
        end = items[i + 1].header_offset if i + 1 < len(items) else CD_OFFSET
        if e.file_size > 40_000_000 or e.flag_bits & 1 or end < offset:
            raise ValueError("Bad MMD entry")
        if (
            not segments
            or end - segments[-1][0] > 24 * 2**20
            or offset - segments[-1][1] > 512 * 1024
        ):
            segments.append([offset, end, [e]])
        else:
            segments[-1][1] = end
            segments[-1][2].append(e)
    print(
        folder.name,
        len(wanted),
        len(segments),
        sum(b - a for a, b, _ in segments),
        flush=True,
    )

    def chunk(segment):
        a, b, entries = segment
        have = 0
        for item in entries:
            dst = folder / Path(item.filename).name
            if dst.exists():
                if (
                    dst.stat().st_size != item.file_size
                    or crc32(dst.read_bytes()) != item.CRC
                ):
                    raise ValueError("Changed cached MMD member")
                have += 1
        if have < len(entries):
            data = range_read(a, b)
            with ZipFile(Window(tail, a, data)) as z:
                for item in entries:
                    dst = folder / Path(item.filename).name
                    if not dst.exists():
                        blob = z.read(item.filename)
                        if len(blob) != item.file_size:
                            raise ValueError("Bad ZIP length")
                        tmp = dst.with_suffix(".part")
                        tmp.write_bytes(blob)
                        tmp.replace(dst)
        return len(entries)

    total = 0
    with ThreadPoolExecutor(4) as pool:
        for count in pool.map(chunk, segments):
            total += count
            print("MMD", folder.name, total, flush=True)
    if total != len(wanted):
        raise ValueError("Missed member")
    inventory = {Path(k).name: sha(folder / Path(k).name) for k in sorted(wanted)}
    p = MMD / (folder.name + ".json")
    raw = json.dumps(inventory, separators=(",", ":")).encode()
    if p.exists() and p.read_bytes() != raw:
        raise ValueError("Changed MMD inventory")
    if not p.exists():
        p.write_bytes(raw)
    print(folder.name, sha(p), flush=True)


if __name__ == "__main__":
    import sys

    DATA.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["images"]:
        mmd_assets(True)
    elif not sys.argv[1:]:
        for source in SHA:
            fetch_archive(source)
        mmd_assets()
    else:
        raise SystemExit(
            "Use no arguments for metadata or 'images' for paired MMD images"
        )
