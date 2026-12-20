"""Cross-check public label and photo archive member names without opening any files inside."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tarfile
from pathlib import Path
from zipfile import ZipFile

from experiments.selective.common import digest, save
from experiments.single.dataset import TRAIN, VAL
from fetch import FILES

from . import models as m

REV = "c6fe32b4025efac354f1895f9c8b628d2d074df9"
RELEASE = "https://github.com/meituan/YOLOv6/releases/download/0.3.1/"
URL = RELEASE + "widerface_label_yoloformat.tar.gz"
SHA = "0faa501266011d17e9e14210320d536316eade0b61c2a0dcb289a41b67a46b37"
SIZE = 7791790


def key_digest(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def image_ids(path, part):
    with ZipFile(path) as z:
        names = [
            Path(p).stem
            for p in z.namelist()
            if p.startswith(f"WIDER_{part}/images/") and p.endswith(".jpg")
        ]
    if len(set(names)) != len(names):
        raise ValueError("Image stem duplicates")
    return set(names)


def run():
    m.DATA.mkdir(exist_ok=True, parents=True)
    target = m.DATA / "label_manifest.tar.gz"
    if not target.exists():
        temporary = target.with_suffix(".part")
        subprocess.run(
            [
                "curl",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "-fLsS",
                "--max-time",
                "130",
                "--max-filesize",
                str(SIZE),
                "--retry",
                "2",
                URL,
                "-o",
                str(temporary),
            ],
            check=True,
        )
        if digest(temporary) != SHA:
            raise ValueError("Unrecognized public label package")
        temporary.replace(target)
    if digest(target) != SHA or target.stat().st_size != SIZE:
        raise ValueError("Changed published label package")
    with tarfile.open(target, "r|gz") as z:
        headers = [Path(member.name) for member in z if member.isfile()]
    train = {
        p.stem
        for p in headers
        if p.parent == Path("labels/train") and p.suffix == ".txt"
    }
    val = {
        p.stem for p in headers if p.parent == Path("labels/val") and p.suffix == ".txt"
    }
    source_train = image_ids(TRAIN, "train")
    source_val = image_ids(VAL, "val")
    if (
        len(headers) != 16106
        or len(train) != 12880
        or train != source_train
        or len(val) != len(source_val)
        or len(val) != 3226
        or train & source_val
    ):
        raise ValueError("Unexpected training membership")
    split = json.loads((m.BASE / "reports/single/splits.json").read_text())
    config = json.loads((m.BASE / "experiments/single/protocol.json").read_text())
    result = {
        "source_commit": REV,
        "license_code": "https://github.com/meituan/YOLOv6/blob/" + REV + "/LICENSE",
        "releases": {k: m.origin(k) for k in m.KEYS if digest(m.source(k)) == m.SHA[k]},
        "labels": {
            "url": URL,
            "sha256": SHA,
            "bytes": SIZE,
            "train": len(train),
            "val": len(val),
        },
        "train_and_official_train_same_filename_set": train == source_train,
        "official_train_count": len(source_train),
        "official_val_count": len(source_val),
        "intersection_training_label_stems_official_val": len(train & source_val),
        "training_stem_set_sha256": key_digest(train),
        "official_train_stem_set_sha256": key_digest(source_train),
        "official_val_stem_set_sha256": key_digest(source_val),
        "numeric_validation_label_names": sum(n.isdecimal() for n in val),
        "reference_pins": {
            "train": config["train_sha256"],
            "val": FILES["data/val.zip"][1],
        },
        "prior_archive_audit": {
            "path": "reports/single/splits.json",
            "sha256": digest(m.BASE / "reports/single/splits.json"),
            "train_content_duplicates_vs_validation": split["duplicates_vs_validation"],
        },
        "scope": "Verified published filename sets only, no image or label payloads read. The validation label filenames are numeric. Filename disjointness cannot exclude identical image content or establish actual training and model selection.",
    }
    save(m.OUT / "origin.json", result)
    print(result["labels"], result["prior_archive_audit"], flush=True)


if __name__ == "__main__":
    run()
