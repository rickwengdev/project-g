"""Local packet creation from the frozen graph registry. No blind-panel readers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx

from experiments.adapt import core
from experiments.direction.assets import MODELS
from experiments.frontier.assets import SPEC
from experiments.l4 import anchors, distance, distribution
from experiments.selective.frontier import six, yakhyo
from fetch import FILES as RESOURCES

from .pg_models import METHODS, active, digest, physical, recover, sha, xor_bytes

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
DATA = BASE / "data/selective/public"
OUT = BASE / "reports/selective/public"
FREEZE = OUT.parent / "freeze.json"
LOCK = "c71b739753eadc1697ec61a076efd65d3dd5c0244669e792eba1c15c5d78d624"
MATS = tuple(f"wider_{k}_val.mat" for k in ("face", "easy", "medium", "hard"))
SCRIPTS = ("pg_models.py", "pg_metrics.py", "pg_worker.py")
PACKAGES = ("onnx==1.24.0", "onnxruntime-gpu==1.32.0")


def canonical(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def freeze():
    if digest(FREEZE) != LOCK:
        raise ValueError("Selectivity lock changed")
    f = json.loads(FREEZE.read_text())
    for rel in (
        "kernels.cpp",
        "experiments/frontier/wider_ap.py",
        "experiments/selective/protocol.json",
    ):
        if digest(BASE / rel) != f["files"][rel]:
            raise ValueError("Frozen scoring source changed: " + rel)
    r = f["models"]
    if (
        len(r) != 27
        or len(f["eligible"]) != 18
        or len({v["before"]["sha256"] for v in r.values()}) != 27
    ):
        raise ValueError("Model membership mismatch")
    for key, entry in r.items():
        file = BASE / entry["source"]
        if file.is_absolute() and not file.resolve().is_relative_to(BASE):
            raise ValueError("Unexpected model path")
        if file.suffix != ".onnx":
            raise ValueError(key)
        for arm in METHODS:
            v = entry[arm]
            if v["abstain"] != (not v["changes"]) or v["abstain"] != (
                v["cost"]["sha256"] == entry["before"]["sha256"]
            ):
                raise ValueError((key, arm, "invalid abstention"))
            for stat in (
                "nodes",
                "conv",
                "conv_mac",
                "convtranspose_mac",
                "matmul_mac",
                "total_mac",
                "file_bytes",
            ):
                if entry["before"].get(stat, 0) != v["cost"].get(stat, 0):
                    raise ValueError((key, arm, stat))
    return f


def source_path(snapshot, key):
    return BASE / snapshot["models"]["yolo5m" if key == "y5p" else key]["source"]


def variant_path(snapshot, key, arm):
    v = snapshot["models"][key]
    if arm == "base" or v[arm]["abstain"]:
        return BASE / v["source"]
    return DATA.parent / "weights" / f"{key}_{arm}.onnx"


def _origin(key, sha256, length):
    def direct(url, expected):
        if expected != sha256:
            raise ValueError((key, "registry drift"))
        return {"url": url, "sha256": expected, "bytes": length}

    if key == "scrfd05":
        url, d = RESOURCES["data/buffalo_sc.zip"]
        return {
            "archive": {"url": url, "sha256": d, "bytes": 14969382},
            "bytes": length,
            "sha256": sha256,
        }
    if key in ("scrfd10", "scrfd25", "scrfd34", "scrfd34plain", "retina50"):
        return direct(SPEC[key]["url"], SPEC[key]["sha256"])
    if key in distance.EXTRA:
        name, d = distance.EXTRA[key]
        return direct(distance.URL + name, d)
    if key == "yunet":
        return direct(*RESOURCES["models/yunet.onnx"])
    if key in distribution.ASSETS:
        return direct(*distribution.ASSETS[key][:2])
    if key == core.EXTRA:
        return direct(core.URL, core.SHA)
    if key == "yolo5m":
        return direct(*MODELS[key])
    if key in anchors.UPSTREAM:
        return direct(anchors.source_url(key), anchors.FILES[key][1])
    for m in (six, yakhyo):
        if key in m.KEYS:
            return direct(m.URL[key], m.SHA[key])
    raise ValueError("Unknown model: " + key)


def _recipe():
    p = BASE / "reports/budget/yolo"
    removed = json.loads((p / "structure.json").read_text())["removed"]
    coeff = json.loads((p / "coefficients.json").read_text())["compensation"]
    return np.asarray(removed, "<i4").tobytes() + np.asarray(coeff, "<f8").tobytes()


def describe(snapshot, key):
    family = snapshot["models"][key]["family"]
    original = snapshot["models"]["yolo5m" if key == "y5p" else key]["before"]
    locked = snapshot["models"][key]
    base = locked["before"]
    origin = _origin(
        "yolo5m" if key == "y5p" else key, original["sha256"], original["file_bytes"]
    )
    decoder = {
        "YOLOv5": "anchors",
        "YOLOv7": "anchors",
        "YOLOv6": "meituan",
        "YuNet": "yunet",
        "RetinaFace": "retina",
        "SCRFD": "yakhyo" if key in yakhyo.KEYS else "scrfd",
    }.get(family, "dfl")
    mode = {
        "yunet": "bgr",
        "retina": "retina",
        "scrfd": "centered",
        "yakhyo": "centered",
    }.get(decoder, "rgb")
    entry = {
        "key": key,
        "family": family,
        "mode": mode,
        "decoder": decoder,
        "source": origin,
        "base": {"sha256": base["sha256"]},
        "conv_mac": base["conv_mac"],
        "total_mac": base["total_mac"],
        "eligible": key in snapshot["eligible"],
    }
    if decoder == "anchors":
        entry["anchors"] = anchors.anchors_for(key).tolist()
    if key == "y5p":
        entry.update(recipe="pruning.bin", recipe_sha256=sha(_recipe()))
    for a in METHODS:
        v = locked[a]
        entry[a] = {
            "abstain": v["abstain"],
            "sha256": v["cost"]["sha256"],
            "changes": v["changes"],
        }
    return entry


def _changes(arm, base, blob):
    """XOR only the raw FP32 arrays named by the freeze record."""
    left = onnx.load_model_from_string(base)
    right = onnx.load_model_from_string(blob)
    names = []
    parts = []
    for p, q in zip(left.graph.initializer, right.graph.initializer, strict=True):
        if p == q:
            continue
        if p.name != q.name or p.data_type != 1 or p.dims != q.dims or not q.raw_data:
            raise ValueError("Unexpected graph change")
        names.append(p.name)
        if not np.isfinite(np.frombuffer(q.raw_data, "<f4")).all():
            raise ValueError("Invalid FP32 update")
        parts.append(xor_bytes(p.raw_data, q.raw_data))
        q.raw_data = p.raw_data
    if not parts or names != arm["changes"] or right.SerializeToString() != base:
        raise ValueError("Unlisted graph changes")
    return b"".join(parts)


def patch_files(snapshot, key, files):
    entry = describe(snapshot, key)
    if key == "y5p":
        files[entry["recipe"]] = _recipe()
    base = recover(entry, source_path(snapshot, key), files.__getitem__)
    if digest(variant_path(snapshot, key, "base")) != entry["base"]["sha256"]:
        raise ValueError("Wrong local baseline " + key)
    for a in active(entry)[1:]:
        p = variant_path(snapshot, key, a)
        if digest(p) != entry[a]["sha256"]:
            raise ValueError(key + " " + a + " graph drift")
        delta = _changes(entry[a], base, p.read_bytes())
        filename = f"{key}_{a}.xor"
        entry[a].update(patch=filename, patch_sha256=sha(delta))
        files[filename] = delta
        # A reconstructed arm is accepted only if it reproduces the full frozen hash.
        physical(entry, a, base, files.__getitem__)
    return entry


def nms_code():
    src = (BASE / "kernels.cpp").read_text()
    start = src.index('extern "C" int g_nms(')
    return (
        "#include <algorithm>\n#include <vector>\n"
        + src[start : src.index("// Only the top 512", start)]
    ).encode()


def scoring_files():
    files = {k: (HERE / k).read_bytes() for k in SCRIPTS}
    files["nms.cpp"] = nms_code()
    raw = (BASE / "experiments/frontier/wider_ap.py").read_text()
    scorer = (
        raw[: raw.index("from engine")]
        + "from pathlib import Path as path\n\n"
        + raw[raw.index("LEVELS =") : raw.index("def cached(")]
    )
    files["local_wider.py"] = scorer.encode()
    for name in MATS:
        p = BASE / "data/frontier" / name
        if digest(p) != SPEC[name]["sha256"]:
            raise ValueError("Unexpected public WIDER matrix " + name)
        files[name] = p.read_bytes()
    return files


def definition():
    files = scoring_files()
    url, expected = RESOURCES["data/val.zip"]
    return {
        "lock": LOCK,
        "method_order": list(METHODS),
        "artifacts": {k: sha(v) for k, v in files.items()},
        "public_val": {"url": url, "sha256": expected, "bytes": 362752168},
        "input": "640x640 centered, float32, batch 1",
        "provider": "CUDAExecutionProvider",
        "tf32": False,
        "gpu": "NVIDIA L4",
        "threshold": 0.05,
        "pre": 5000,
        "post": 750,
        "iou": 0.4,
        "images": 3226,
        "annotation_totals": [7211, 13319, 31958],
        "packages": list(PACKAGES),
    }


def make_packet(snapshot, keys, boxes=False):
    files = scoring_files()
    protocol = definition()
    entries = {}
    for key in keys:
        entries[key] = patch_files(snapshot, key, files)
    # No local paths, no target annotations other than the four public MAT files.
    manifest = {
        "protocol": protocol,
        "protocol_sha256": sha(canonical(protocol)),
        "models": entries,
        "order": list(keys),
        "boxes": bool(boxes),
    }
    files["public.json"] = canonical(manifest)
    return files, manifest


def planned(snapshot):
    entries = {k: describe(snapshot, k) for k in snapshot["models"]}
    grouped = sorted(
        entries,
        key=lambda k: (
            ["rgb", "centered", "bgr", "retina"].index(entries[k]["mode"]),
            entries[k]["total_mac"],
            k,
        ),
    )
    return {k: entries[k] for k in grouped}


def selection(snapshot, keys=None, shard=None):
    entries = planned(snapshot)
    if keys is not None:
        if len(keys) != len(set(keys)) or not set(keys) <= set(entries) or shard:
            raise ValueError("Specify known unique keys or a shard")
        return [k for k in entries if k in keys]
    if not shard:
        return list(entries)
    i, n = map(int, shard.split("/"))
    if not 1 <= i <= n <= len(entries):
        raise ValueError("Use a one-based i/n shard")
    # Split contiguous preprocessing groups, balancing fixed dispatch and MACs.
    weight = np.array(
        [len(active(v)) * (1 + v["total_mac"] / 12e9) for v in entries.values()]
    )
    boundaries = [0]
    for j in range(1, n):
        candidates = np.arange(boundaries[-1] + 1, len(entries) - (n - j) + 1)
        ends = weight.cumsum()[candidates - 1]
        cuts = candidates[np.argmin(np.abs(ends - weight.sum() * j / n))]
        boundaries.append(int(cuts))
    boundaries.append(len(entries))
    return list(entries)[boundaries[i - 1] : boundaries[i]]
