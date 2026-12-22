"""Optional range transport for the two pinned training archives, retaining partial bytes."""

from __future__ import annotations

import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from zipfile import ZipFile

from ..sources import digest, read
from . import acquire

PART = 4 * 1024 * 1024


def jobs(k, source):
    p = acquire.archive(k)
    if p.exists():
        acquire.load(k)
        return []
    earlier = p.with_suffix(".partial")
    root = p.parent / "segments" / k
    root.mkdir(exist_ok=True, parents=True)
    start = earlier.stat().st_size if earlier.exists() else 0
    if start > source["size"]:
        raise ValueError("Partial file too large")
    return [
        (k, source, i, min(i + PART, source["size"]) - 1, root / f"{i:09d}.part")
        for i in range(start, source["size"], PART)
    ]


def chunk(q):
    k, info, start, stop, path = q
    n = stop - start + 1
    for _ in range(6):
        saved = path.stat().st_size if path.exists() else 0
        if saved == n:
            return
        if saved > n:
            raise ValueError("Segment overflow")
        begin = start + saved
        tmp = path.with_suffix(".received")
        args = [
            "curl",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "-fsSL",
            "--connect-timeout",
            "35",
            "--speed-limit",
            "200",
            "--speed-time",
            "45",
            "--max-time",
            "300",
            "--max-filesize",
            str(n - saved),
            "--range",
            f"{begin}-{stop}",
            "-D",
            "-",
            "-o",
            str(tmp),
        ]
        if "etag" in info:
            args.extend(["-H", 'If-Match: "' + info["etag"] + '"'])
        record = subprocess.run([*args, info["url"]], check=False, capture_output=True)
        head = record.stdout.decode("latin-1")
        expected = f"bytes {begin}-{stop}/{info['size']}"
        fields = re.findall(r"(?im)^content-range:\s*([^\r\n]+)", head)
        if (
            record.returncode not in (0, 18, 28, 56)
            or not fields
            or fields[-1].strip() != expected
        ):
            print("retry", k, begin, "status", record.returncode, flush=True)
            continue
        if "etag" in info and f'"{info["etag"]}"' not in head:
            raise ValueError("Unpinned range response")
        if tmp.stat().st_size > n - saved:
            raise ValueError("Excess bytes")
        if saved == 0:
            tmp.replace(path)
        else:
            with tmp.open("rb") as f, path.open("ab") as out:
                shutil.copyfileobj(f, out)
        if path.stat().st_size == n:
            print("range", k, start, stop, flush=True)
            return
    raise OSError(f"Resume again: {k}, {start}-{stop}")


def assemble(k, segments, info):
    p = acquire.archive(k)
    if p.exists():
        return
    tmp = p.with_suffix(".assembled")
    prefix = p.with_suffix(".partial")
    with tmp.open("wb") as f:
        if prefix.exists():
            with prefix.open("rb") as raw:
                shutil.copyfileobj(raw, f)
        for _, _, start, stop, file in segments:
            if f.tell() != start or file.stat().st_size != stop - start + 1:
                raise ValueError("Missing range")
            with file.open("rb") as raw:
                shutil.copyfileobj(raw, f)
    if tmp.stat().st_size != info["size"] or (
        "sha256" in info and digest(tmp) != info["sha256"]
    ):
        raise ValueError("Assembled file differs from manifest")
    with ZipFile(tmp) as z:
        if (
            sum(x.file_size for x in z.infolist()) > 3_000_000_000
            or z.testzip() is not None
        ):
            raise ValueError("ZIP validation failed")
    tmp.replace(p)


def main():
    acquire.verify()
    sources = read(acquire.SPEC)
    groups = {k: jobs(k, sources[k]) for k in ("sama", "rem")}
    tasks = [
        job for pair in zip_longest(*groups.values()) for job in pair if job is not None
    ]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(chunk, tasks))
    for k, pieces in groups.items():
        assemble(k, pieces, sources[k])
    acquire.fetch()


if __name__ == "__main__":
    main()
