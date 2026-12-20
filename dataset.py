"""Reproducible, subject-disjoint AgeDB development and evaluation data."""

import hashlib
import re
import tarfile
from pathlib import Path

from engine import DATA, Detector, Encoder, cv2, np, primary

SEED = 1729


def images():
    seen = set()
    with tarfile.open(DATA / "agedb.tar.gz", "r|gz") as stream:
        for f in stream:
            if not f.isfile() or not f.name.endswith(".jpg"):
                continue
            path = Path(f.name)
            person = re.sub("[^a-z0-9]", "", path.parent.name.split("_", 2)[2].lower())
            age = int(path.stem.rsplit("_", 2)[1])
            raw = stream.extractfile(f).read()
            key = hashlib.sha256(raw).digest()
            if key in seen:
                continue
            seen.add(key)
            yield person, age, raw


def decode(raw):
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def partitions(ids):
    names = np.random.default_rng(SEED).permutation(np.unique(ids))
    n = len(names) // 5
    # Freeze all four sets before extraction. Training 60%, tuning 10%, calibration 10%, test 20%.
    groups = (names[2 * n :], names[n : n + n // 2], names[n + n // 2 : 2 * n], names[:n])
    return tuple(np.flatnonzero(np.isin(ids, part)) for part in groups)


def extract(detector="int8"):
    det, enc = Detector(detector), Encoder()
    rows = []
    for i, (person, age, raw) in enumerate(images()):
        frame = decode(raw)
        face = primary(det(frame), frame.shape)
        if face is None:
            v, z, base = np.zeros(512, np.float32), np.zeros(256, np.float32), np.nan
        else:
            v, z, base = enc(frame, face)
        rows.append((person, age, v, z, base))
        if i % 1000 == 0:
            print(i, flush=True)
    ids, ages, v, z, base = map(np.asarray, zip(*rows))
    paths = partitions(ids)
    print([(len(x), len(np.unique(ids[x])), int(np.isnan(base[x]).sum())) for x in paths])
    np.savez(DATA / f"features_{detector}.npz", ids=ids, ages=ages, v=v, z=z, base=base)


if __name__ == "__main__":
    import sys

    extract(*sys.argv[1:])
