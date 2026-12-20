"""Generate the local WIDER FACE hidden-test prediction archive. No upload or score."""

import hashlib
import json
from pathlib import PurePosixPath
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from dataset import decode
from experiments.single.dataset import VAL, fetch_archive
from fetch import WIDER

from .base import OUT, ROOT, digest
from .followup import FRESH, check, detector

SOURCE = ROOT / "WIDER_test.zip"
SHA = "3b0313e11ea292ec58894b47ac4c0503b230e12540330845d70a7798241f88d3"
DEST = ROOT / "WIDER_test_directional.zip"
CHUNK = 256


def test_names():
    with ZipFile(VAL.parent / "split.zip") as z:
        keys = z.read("wider_face_split/wider_face_test_filelist.txt").decode().splitlines()
    if len(keys) != 16097 or len(set(keys)) != 16097:
        raise ValueError("Bad test file list")
    for name in keys:
        path = PurePosixPath(name)
        if len(path.parts) != 2 or path.is_absolute() or ".." in path.parts or path.suffix != ".jpg":
            raise ValueError("Unexpected test path")
    return keys


def record(name, rows):
    # SCRFD's WIDER text export uses event/image.jpg, a count, then xywh score.
    if not np.isfinite(rows).all() or len(rows) > 750 or np.any(np.diff(rows[:, 4]) > 0):
        raise ValueError("Invalid detector output")
    if np.any(rows[:, 2:4] <= 0) or np.any((rows[:, 4] < 0.05) | (rows[:, 4] > 1)):
        raise ValueError("Invalid geometry")
    return f"{name}\n{len(rows)}\n" + "".join(
        "{:.6f} {:.6f} {:.6f} {:.6f} {:.9g}\n".format(*tuple(row)) for row in rows
    )


def txt(name):
    return name[:-4] + ".txt"


def verify_zip(archive, keys):
    counts = []
    with ZipFile(archive) as z:
        if z.namelist() != [txt(name) for name in keys]:
            raise ValueError("Archive member mismatch")
        for name in keys:
            first, n, *lines = z.read(txt(name)).decode().splitlines()
            if first != name or str(len(lines)) != n or len(lines) > 750:
                raise ValueError("Header mismatch")
            if lines:
                data = np.array([line.split() for line in lines], dtype="d")
                if data.shape != (len(lines), 5):
                    raise ValueError("Bad row width")
                record(name, data)
            counts.append(len(lines))
    return {
        "images": len(counts),
        "detections": sum(counts),
        "empty": counts.count(0),
        "max_per_image": max(counts),
    }


def package():
    check()
    keys = test_names()
    fetch_archive(SOURCE, WIDER + "WIDER_test.zip", SHA)
    net = detector("balanced")
    fingerprint = digest(FRESH)
    folder = ROOT / ("submission_" + fingerprint[:12])
    folder.mkdir(mode=0o700, exist_ok=True)
    files = []
    t = perf_counter()
    with ZipFile(SOURCE) as images:
        for i in range(0, len(keys), CHUNK):
            part = folder / f"{i:05}.zip"
            files.append(part)
            if part.exists():
                verify_zip(part, keys[i : i + CHUNK])
                continue
            tmp = part.with_suffix(".tmp")
            with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=2) as z:
                for name in keys[i : i + CHUNK]:
                    img = decode(images.read("WIDER_test/images/" + name))
                    rows = net(img)[:, [0, 1, 2, 3, -1]]
                    z.writestr(txt(name), record(name, rows))
            tmp.replace(part)
            print(min(i + CHUNK, len(keys)), round(perf_counter() - t, 1), flush=True)
    check()
    temp = DEST.with_suffix(".partial")
    with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=4) as z:
        for p in files:
            with ZipFile(p) as part:
                for k in part.namelist():
                    z.writestr(k, part.read(k))
    summary = verify_zip(temp, keys)
    temp.replace(DEST)
    summary.update(
        archive_sha256=digest(DEST),
        model_sha256=digest(ROOT / "balanced.onnx"),
        input_sha256=SHA,
        manifest=fingerprint,
        submitted=False,
        official_scores=None,
        list_sha256=hashlib.sha256("\n".join(keys).encode()).hexdigest(),
    )
    (OUT / "hidden_test.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    package()
