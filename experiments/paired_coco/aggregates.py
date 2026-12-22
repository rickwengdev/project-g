"""Package fixed-size numerical summaries, excluding predictions and per-image hits."""

from __future__ import annotations

import io
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import numpy as np

from .sources import DATA, REPORT, digest, read, seal

ARCHIVE = REPORT / "aggregates.zip"


def validate(file, layout):
    with np.load(file, allow_pickle=False) as data:
        if set(data.files) != layout.keys():
            raise ValueError("Unexpected fields")
        for k, shape in layout.items():
            x = data[k]
            if x.shape != shape or x.dtype != np.float64 or not np.isfinite(x).all():
                raise ValueError((k, x.shape))
    return file.read_bytes()


def put(z, name, buf):
    item = ZipInfo(name, (1980, 1, 1, 0, 0, 0))
    item.create_system = 3
    item.external_attr = 0o100644 << 16
    z.writestr(item, buf, compress_type=ZIP_STORED)


def package(dest):
    p = read(REPORT / "result.json")
    extra = read(REPORT / "factorial.json")
    layout = {
        a + "_" + t: (2, 2001 if a != "expand" else 1)
        for a in ["stock", "update", "expand"]
        for t in ["coco", "sama", "sama_geom", "rem", "rem_geom"]
    }
    rev = {
        "stock": (2, 2001),
        "update": (2, 2001),
        "stock_class": (2, 80),
        "update_class": (2, 80),
        "replay": (66,),
    }
    keys = read(REPORT / "design_lock.json")["design"]["plan"]["within"]
    with ZipFile(dest, "w") as out:
        for s in "AB":
            for k in keys:
                run = f"{s}_{k}"
                record = REPORT / "evidence" / (run + ".json")
                assert digest(record) == p["inputs"][run]
                path = DATA / "evaluation" / (run + ".npz")
                assert digest(path) == read(record)["samples"]
                put(out, "evaluation/" + path.name, validate(path, layout))
                for tag in ("sama", "rem"):
                    path = DATA / "followup" / f"{s}_{tag}_{k}.npz"
                    assert (
                        digest(path)
                        == extra["results"][tag][s]["models"][k]["evidence"]
                    )
                    put(out, "followup/" + path.name, validate(path, rev))
                path = DATA / "envelope" / f"{k}_{s}.npz"
                assert path.with_suffix(".ok").read_text() == digest(
                    REPORT / "supplement_lock.json"
                ) + digest(record) + digest(path)
                buffer = io.BytesIO()
                with np.load(path, allow_pickle=False) as data:
                    safe = {
                        a + "_" + b: data[a + "_" + b]
                        for a in ("sama", "rem")
                        for b in ("stock", "update")
                    }
                for x in safe.values():
                    assert (
                        x.shape == (16, 80)
                        and x.dtype == np.float64
                        and np.isfinite(x).all()
                    )
                np.savez_compressed(buffer, **safe)
                put(out, "finite/" + run + ".npz", buffer.getvalue())


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    buf = io.BytesIO()
    package(buf)
    if ARCHIVE.exists():
        if ARCHIVE.read_bytes() != buf.getvalue():
            raise ValueError("Refusing to overwrite archive with different data")
    else:
        with ARCHIVE.open("xb") as dst:
            dst.write(buf.getvalue())
    seal(
        REPORT / "aggregates.json",
        {
            "role": "Fixed-model aggregate paired draws, reverse-cell diagnostics and finite-policy class AP. No image-level arrays, labels or model files.",
            "sha256": digest(ARCHIVE),
            "main": digest(REPORT / "result.json"),
            "extra": digest(REPORT / "factorial.json"),
            "bounds": digest(REPORT / "envelope.json"),
            "code": digest(__file__),
            "bytes": ARCHIVE.stat().st_size,
            "formats": {
                "evaluation": "AP50, AP75 by observed + 2000 paired reweights. Expand is observed only.",
                "followup": "UV paired AP and per-class observations. Replay is global, class, 64 permutations.",
                "finite": "16 common coordinate choices x 80 class AP75 values, stock and update.",
            },
        },
    )
    print("verified", ARCHIVE.name, ARCHIVE.stat().st_size)


if __name__ == "__main__":
    main()
