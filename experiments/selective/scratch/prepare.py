"""Use only WIDER training annotations; exclude possible visual repeats of WIDER val.

No annotation from WIDER val, test, main or reserve is opened. Public train label
coordinates go to the source training job only. Do not package training labels
with the independent adaptation program.
"""

import hashlib
import json
from zipfile import ZipFile

import numpy as np

from experiments.single import dataset as ds
from fetch import FILES

from ..cohorts import near
from ..common import BASE, OUT, ROOT, digest, save

WORK = ROOT / "scratch"
REPORT = OUT / "scratch"
TARGET = WORK / "labels.json"


def audit():
    for f, ref in [
        (ds.TRAIN, ds.PLAN["train_sha256"]),
        (ds.VAL, FILES["data/val.zip"][1]),
        (BASE / "data/split.zip", FILES["data/split.zip"][1]),
        (near.HISTORY, json.loads(near.META.read_text())["archive_sha256"]),
    ]:
        if digest(f) != ref:
            raise ValueError(f)
    gt = ds.labels()
    with ZipFile(ds.VAL) as v:
        val = {
            hashlib.sha256(v.read(k)).hexdigest()
            for k in sorted(v.namelist())
            if k.startswith("WIDER_val/images/") and k.endswith(".jpg")
        }
    with ZipFile(ds.TRAIN) as t:
        index = {
            k: hashlib.sha256(t.read("WIDER_train/images/" + k)).hexdigest()
            for k in sorted(gt)
        }
    with np.load(near.HISTORY, allow_pickle=False) as ref:
        by_hash = {k: i for i, k in enumerate(ref["sha"].astype("U64").tolist())}
        pix = ref["pix"].astype("U64").tolist()
        p, d = ref["ph"], ref["dh"]
    v = np.array([by_hash[k] for k in sorted(val)])
    seen = {pix[i] for i in v}
    ph, dh = p[v], d[v]
    eligible = []
    counts = {"exact_pixels": 0, "near": 0, "calibration": 0}
    calibrate = set(ds.names("fit")[:320])
    for k, h in index.items():
        i = by_hash[h]
        if pix[i] in seen:
            counts["exact_pixels"] += 1
            continue
        if np.any(
            (np.bitwise_count(ph ^ p[i]) <= 10) & (np.bitwise_count(dh ^ d[i]) <= 12)
        ):
            counts["near"] += 1
            continue
        seen.add(pix[i])
        if k in calibrate:
            counts["calibration"] += 1
            continue
        eligible.append(k)
    monitor = sorted(set(eligible) & set(ds.names("dev")[:192]))
    fit = sorted(set(eligible) - set(monitor))
    assert not set(eligible) & calibrate and len(fit) > 12000 and len(monitor) > 150
    assert len(val) == 3226 and len(index) == 12880

    def targets(name):
        a = gt[name]
        return (
            a[(a[:, 4] == 0) & (a[:, 2] > 0) & (a[:, 3] > 0), :4].astype(int).tolist()
        )

    payload = {
        "fit": {k: targets(k) for k in fit},
        "monitor": {k: targets(k) for k in monitor},
    }
    WORK.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(json.dumps(payload, separators=(",", ":")))
    report = {
        "purpose": "Standalone labelled WIDER training baseline, separate from all unlabelled adapter fits.",
        "seed": 721006,
        "wider_train_sha256": digest(ds.TRAIN),
        "split_sha256": digest(BASE / "data/split.zip"),
        "label_payload_sha256": digest(TARGET),
        "train_candidates": len(index),
        "val_unique": len(val),
        "exclusions": counts,
        "near_rule": "Exclude any train example with pHash <=10 and dHash <=12 from any public validation frame. Deduplicate exact decoded pixels within training and against validation. This is a screen, not identity-disjointness.",
        "calibration": "First 320 old WIDER fit images disjoint and removed from model training and monitoring.",
        "monitor": "Fixed training-only diagnostics. Checkpoint is always final EMA, never selected by validation, external panels or monitor score.",
        "splits": {
            s: {
                "count": len(q),
                "boxes": sum(map(len, q.values())),
                "sha256": hashlib.sha256("\n".join(q).encode()).hexdigest(),
            }
            for s, q in payload.items()
        },
    }
    save(REPORT / "source.json", report)
    return report


if __name__ == "__main__":
    print(audit())
