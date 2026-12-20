"""Audit author release variants by fixed byte arrays and static literal records only."""

import hashlib
import json
import pickletools
from collections import Counter
from zipfile import ZipFile

import numpy as np

from .audit import DATA, OUT, digest
from .provenance import ARTIFACT_SHA, URLS, get

SOURCE = "https://github.com/Krasjet-Yu/YOLO-FaceV2/releases/download/"
RELEASE = {
    "n": (3700673, "59664914e23a746362e6318c8ba7a4ed69b5c12611d5079c6b96fc6c97e0e5e5"),
    "s": (14374367, "fd640aefd5168488da94f77eab587961dc6ccd74068a1a1ebb8346270030a287"),
    "m": (42405065, "759d4b58fae4ea7d7077db34eda6c081ce41a820902b157d628846998072c9bf"),
    "l": (93664681, "f8c7edc4d9eb9bdee2266da6d0cc91fb215ec97458a76a699bc2ba58aa247840"),
}


def artifact(url, name, size, sha):
    p = get(url, DATA / ("yv2" + name + ".archive"), size)
    if p.stat().st_size != size or digest(p) != sha:
        raise ValueError("Unknown release")
    return p


def literal_state(archive, count_bn=False):
    # Only inspect literal keys and numeric IDs. Never evaluate object instructions.
    with ZipFile(archive) as z:
        refs = {
            v.filename.split("/")[-1]: v for v in z.infolist() if "/data/" in v.filename
        }
        prog = z.read(next(k for k in z.namelist() if k.endswith("/data.pkl")))
        tok = [(o.name, val) for o, val, _ in pickletools.genops(prog)]
        stride_i = tok.index(("BINUNICODE", "stride"))
        stride_key = tok[stride_i + 1][1]
        cfg = {}
        for name in [
            "yaml_file",
            "nc",
            "no",
            "nl",
            "na",
            "depth_multiple",
            "width_multiple",
        ]:
            i = tok.index(("BINUNICODE", name))
            if tok[i + 2][0] not in ("BININT1", "BINFLOAT", "BINUNICODE"):
                raise ValueError(name)
            cfg[name] = tok[i + 2][1]
        # A module index and a tensor storage ID can share a literal such as
        # "5". Only the storage tuple is followed by the BINPERSID marker.
        order = {
            val: i
            for i, (code, val) in enumerate(tok)
            if code == "BINUNICODE" and val in refs and tok[i + 6][0] == "BINPERSID"
        }
        buffers = {}
        for name, entry in refs.items():
            if entry.file_size != 12:
                continue
            i = order[name]
            if tok[i - 6] != ("BINGET", stride_key) or tok[i + 3] != ("BININT1", 3):
                raise ValueError("Unrecognized three-value buffer")
            buffers[name] = np.frombuffer(z.read(entry), "<f4").tolist()
        if not buffers or len({tuple(v) for v in buffers.values()}) != 1:
            raise ValueError("Unverified stride")
        cfg["stride_buffers"] = buffers
        if count_bn:
            i = tok.index(("BINUNICODE", "num_batches_tracked"))
            key = tok[i + 1][1]
            tracks = {}
            for name, loc in order.items():
                if tok[loc - 6] != ("BINGET", key) and loc - 8 != i:
                    continue
                if refs[name].file_size != 8 or tok[loc + 3] != ("BININT1", 1):
                    raise ValueError("Counter format mismatch")
                tracks[name] = int(np.frombuffer(z.read(refs[name]), "<i8")[0])
            if len(tracks) != 95:
                raise ValueError("Incomplete BN counter inventory")
            cfg["num_batches_tracked_values"] = dict(Counter(tracks.values()))
        return cfg


def compare(archive, conv):
    with ZipFile(archive) as z:
        raw = {
            hashlib.sha256(z.read(k)).digest() for k in z.namelist() if "/data/" in k
        }
    overlap = {name: n for name, (h, n) in conv.items() if h in raw}
    return {
        "identical_conv_buffers": len(overlap),
        "identical_fp16_values": sum(overlap.values()),
        "names": sorted(overlap),
    }


def run():
    best = artifact(URLS["author"], "_author", 37911727, ARTIFACT_SHA)
    lineage = json.loads((OUT / "lineage.json").read_text())
    if lineage["archive_sha256"] != ARTIFACT_SHA:
        raise ValueError("Lineage mismatch")
    with ZipFile(best) as z:
        layers = {}
        for name, (i, *_) in lineage["conv"].items():
            b = z.read("archive/data/" + str(i))
            layers[name] = (hashlib.sha256(b).digest(), len(b) // 2)
    first_url = SOURCE + "v1.0/preweight.pt"
    first = artifact(first_url, "_original_preweight", *RELEASE["s"])
    out = {
        "scope": "Static comparison only. Does not establish weight quality, training data membership or lineage direction.",
        "v1_best": {
            "url": URLS["author"],
            "sha256": digest(best),
            "state": literal_state(best, count_bn=True),
        },
        "v1_preweight": {"url": first_url, "sha256": digest(first)},
        "v2.1": {},
    }
    for tag, (size, sha) in RELEASE.items():
        url = SOURCE + f"v2.1/yolo-facev2{tag}-preweight.pt"
        file = artifact(url, tag, size, sha)
        entry = {
            "url": url,
            "bytes": size,
            "sha256": sha,
            "state": literal_state(file),
            "compared_to_best": compare(file, layers),
        }
        if tag == "s":
            if file.read_bytes() != first.read_bytes():
                raise ValueError("Releases differ")
            entry["exact_v1_preweight"] = True
        out["v2.1"][tag] = entry
        print(
            tag,
            entry["state"]["yaml_file"],
            entry["compared_to_best"]["identical_conv_buffers"],
        )
    (OUT / "preweights.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
