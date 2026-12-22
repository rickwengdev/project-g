"""Lock numeric plan before reading any training labels. Download annotation ZIPs only."""

from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from ..sources import DATA as BASE
from ..sources import digest, https, read, seal
from .stats import HERE, REPORT, SOURCES

DATA = BASE / "triangle"
LOCK = REPORT / "lock.json"
INPUTS = REPORT / "archives.json"
SPEC = HERE / "archives.json"


def spec():
    return {
        "files": {
            n: digest(HERE / n)
            for n in [
                "acquire.py",
                "stats.py",
                "measure.py",
                "plan.json",
                "archives.json",
            ]
        },
        "prior": digest(REPORT.parent / "orientation.json"),
        "status": "Planned after val2017 label sensitivity study, before the new train-label analysis. Internal lock only.",
    }


def verify():
    if read(LOCK) != spec():
        raise ValueError("Changed numerical design")


def freeze():
    if LOCK.exists() or DATA.exists() or INPUTS.exists():
        raise FileExistsError("Late lock")
    seal(LOCK, spec())


def archive(k):
    if k not in SOURCES:
        raise KeyError(k)
    return BASE / "coco.zip" if k == "coco" else DATA / (k + ".zip")


def load(k):
    src = read(SPEC)[k]
    p = archive(k)
    download = not p.exists()
    target = p.with_suffix(".partial") if download else p
    if download:
        args = https(src["url"]) + [
            "--max-filesize",
            str(src["size"]),
            "--max-time",
            "1200",
            "--output",
            str(target),
        ]
        if "etag" in src:
            args.extend(["--header", 'If-Match: "' + src["etag"] + '"'])
        subprocess.run(args, check=True)
    if target.stat().st_size != src["size"]:
        raise ValueError(f"Unexpected size: {k}")
    h = digest(target)
    if src.get("sha256", h) != h:
        raise ValueError(f"Wrong file: {k}")
    if INPUTS.exists() and read(INPUTS)["files"][k] != h:
        raise ValueError("Receipt mismatch")
    if download:
        target.replace(p)
    print("checked", k, p.stat().st_size, h[:16], flush=True)
    return h


def fetch():
    verify()
    DATA.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(3) as pool:
        values = dict(zip(SOURCES, pool.map(load, SOURCES), strict=True))
    seal(INPUTS, {"files": values, "lock": digest(LOCK)})


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze()
    elif sys.argv[1] == "fetch":
        fetch()
    else:
        raise ValueError("Choose freeze or fetch")
