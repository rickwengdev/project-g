"""Validate downloaded evidence before admitting complete fresh public model groups."""

from __future__ import annotations

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from experiments.frontier.wider_ap import annotations, evaluate

from . import catalog
from . import pg_metrics as metrics
from .pg_models import LEVELS, METHODS, active, digest, sha


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    temp.replace(path)


def references():
    gt = annotations()
    return list(gt), np.stack([mask.sum(0) for _, mask in gt.values()]).astype("<u2")


def _valid_hash(s):
    return (
        isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)
    )


def check_env(env):
    packages = {"onnx==" + env["onnx"], "onnxruntime-gpu==" + env["ort"]}
    if (
        env["gpu"] != "NVIDIA L4"
        or env["tf32_override"] != "0"
        or packages != set(catalog.PACKAGES)
    ):
        raise ValueError("Incompatible device or precision")


def _scores(local, remote):
    if set(local) != set(remote):
        raise ValueError("Summary fields")
    for k, v in local.items():
        if k in {"AP50", "AP75"}:
            if set(remote[k]) != set(LEVELS):
                raise ValueError("Difficulty labels")
            np.testing.assert_allclose(
                [v[g] for g in LEVELS],
                [remote[k][g] for g in LEVELS],
                rtol=0,
                atol=1e-10,
            )
        elif v != remote[k]:
            raise ValueError(("Statistics disagree", k))


def check_full(data, keys, arm):
    """Optional larger archive. Recheck every box, image mask and AP using the frozen scorer."""
    pred = np.column_stack((data["boxes"], data["scores"])).astype("<f4", copy=False)
    rows = np.split(pred, data["n"][:-1].cumsum())
    gt = annotations()
    rebuilt, t = metrics.evidence(rows, list(gt.values()), data["pre"], boxes=True)
    if t != arm["prediction_sha256"] or not np.array_equal(
        data["flags"], rebuilt["flags"]
    ):
        raise ValueError("Prediction hash or labels changed")
    by_key = dict(zip(keys, rows, strict=True))
    for cut in (50, 75):
        p = evaluate(by_key, min_iou=cut / 100)
        np.testing.assert_allclose(
            list(p.values()),
            [arm["summary"]["AP" + str(cut)][g] for g in LEVELS],
            rtol=0,
            atol=1e-9,
        )


def validate_pair(
    entry, item, read, keys, counts, boxes, *, cpu_test=False, check_boxes=True
):
    if (
        item["key"] != entry["key"]
        or item["family"] != entry["family"]
        or not _valid_hash(item["input_sha256"])
        or set(item["arms"]) != {"base", *METHODS}
    ):
        raise ValueError("Incomplete model group")
    for arm in ("base", *METHODS):
        r = item["arms"][arm]
        if r["sha256"] != entry[arm]["sha256"]:
            raise ValueError("Model graph mismatch")
        if arm not in active(entry):
            if r != {
                "sha256": entry["base"]["sha256"],
                "physical": False,
                "inferences": 0,
                "same_as": "base",
            }:
                raise ValueError("Unjustified cached arm")
            continue
        env = r["execution"]
        if (
            r["physical"] is not True
            or r["inferences"] != len(keys)
            or not _valid_hash(r["prediction_sha256"])
            or r["input_sha256"] != item["input_sha256"]
            or env["batch"] != 1
            or env["input_dtype"] != "float32"
            or env["tf32"] is not False
            or env["deterministic_compute"] is not True
        ):
            raise ValueError("Input or run count drift")
        if cpu_test:
            if env["provider"] != "CPUExecutionProvider":
                raise ValueError("Unexpected smoke-test provider")
        elif (
            env["provider"] != "CUDAExecutionProvider"
            or str(env["use_tf32_option"]).lower() not in ("0", "false")
            or env["convolution_search"] != "HEURISTIC"
        ):
            raise ValueError("Invalid GPU receipt")
        if r["evidence"] != entry["key"] + "_" + arm + ".npz":
            raise ValueError("Evidence file name")
        blob = read(r["evidence"])
        if sha(blob) != r["evidence_sha256"]:
            raise ValueError("Evidence checksum mismatch")
        data = metrics.unpack(blob, boxes)
        _scores(metrics.summarize(data, counts), r["summary"])
        if boxes and check_boxes:
            check_full(data, keys, r)


def records(boxes):
    return catalog.DATA / ("with_boxes" if boxes else "records")


def _folder(root, key):
    if not key.isalnum():
        raise ValueError("Model key")
    return root / key


def _record(item, entry, report, folder, archive, boxes):
    root = records(boxes)
    root.mkdir(parents=True, exist_ok=True)
    dest = _folder(root, item["key"])
    receipt = {
        "model": item,
        "protocol_sha256": report["protocol_sha256"],
        "manifest_sha256": report["manifest_sha256"],
        "backend": report["backend"],
        "order_sha256": report["order_sha256"],
        "job": folder.name,
        "boxes": boxes,
    }
    if dest.exists():
        old = json.loads((dest / "receipt.json").read_text())
        if (
            old["protocol_sha256"] != report["protocol_sha256"]
            or old["model"]["input_sha256"] != item["input_sha256"]
            or any(
                old["model"]["arms"][a]["prediction_sha256"]
                != item["arms"][a]["prediction_sha256"]
                for a in active(entry)
            )
        ):
            raise ValueError(
                "A different complete model group already exists. Preserve both for audit."
            )
        return
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / item["key"]
        stage.mkdir()
        for arm in active(entry):
            name = item["arms"][arm]["evidence"]
            (stage / name).write_bytes(archive.read(name))
        save(stage / "receipt.json", receipt)
        stage.replace(dest)


def ingest(folder):
    """Ingest only an archive paired with the locally prepared exact upload packet."""
    folder = Path(folder).resolve()
    if not folder.is_relative_to(catalog.DATA.resolve()):
        raise ValueError("Use a local public job folder")
    expected = json.loads((folder / "packet.json").read_text())
    if digest(folder / "job.zip") != expected["packet_sha256"]:
        raise ValueError("Job packet changed")
    with ZipFile(folder / "job.zip") as z:
        raw = z.read("public.json")
        spec = json.loads(raw)
    protocol = catalog.definition()
    fingerprint = sha(catalog.canonical(protocol))
    if spec["protocol"] != protocol or spec["protocol_sha256"] != fingerprint:
        raise ValueError("Job protocol changed")
    snap = catalog.freeze()
    keys, counts = references()
    boxes = spec["boxes"]
    result_path = folder / "results.zip"
    with ZipFile(result_path) as archive:
        names = archive.namelist()
        if (
            len(names) != len(set(names))
            or any(Path(n).name != n for n in names)
            or any(f.file_size > 65_000_000 for f in archive.infolist())
        ):
            raise ValueError("Archive layout")
        header = json.loads(archive.read("receipt.json"))
        if (
            header["protocol_sha256"] != fingerprint
            or header["manifest_sha256"] != sha(raw)
            or header["requested"] != spec["order"]
            or header["boxes"] != boxes
        ):
            raise ValueError("Unbound result")
        save(folder / "receipt.json", header)
        completed = header["completed"]
        if not completed:
            raise ValueError("No complete fresh model was returned. See receipt.json.")
        check_env(header["backend"])
        if (
            not set(completed) <= set(spec["order"])
            or set(completed) & set(header["failed"])
            or header["order_sha256"] != metrics.key_hash(keys)
        ):
            raise ValueError("Invalid image order or completion ledger")
        ref = archive.read("reference.npz")
        if sha(ref) != header["reference_sha256"]:
            raise ValueError("Missing reference receipt")
        with np.load(io.BytesIO(ref), allow_pickle=False) as z:
            if z["names"].tolist() != keys or not np.array_equal(z["totals"], counts):
                raise ValueError("Wrong WIDER membership")
        valid = {"receipt.json", "reference.npz"}
        for key, item in completed.items():
            entry = catalog.describe(snap, key)
            validate_pair(entry, item, archive.read, keys, counts, boxes)
            valid.update(item["arms"][a]["evidence"] for a in active(entry))
        if valid != set(names):
            raise ValueError("Unexpected payload")
        if header["status"] == "complete" and set(completed) != set(spec["order"]):
            raise ValueError("Falsely complete")
        for key, item in completed.items():
            _record(item, catalog.describe(snap, key), header, folder, archive, boxes)
        path = records(boxes) / "reference.npz"
        if not path.exists():
            path.write_bytes(ref)
    receipt = {
        "packet_sha256": expected["packet_sha256"],
        "archive_sha256": digest(result_path),
        "completed": list(completed),
        "missing": sorted(set(spec["order"]) - set(completed)),
        "status": header["status"],
    }
    save(folder / "verified.json", receipt)
    print("verified", receipt, flush=True)
    return receipt


def inventory(snapshot, boxes, *, strong=False):
    """No reuse of earlier experiments, incompatible FP32 recipes or stale WIDER caches."""
    root = records(boxes)
    protocol = sha(catalog.canonical(catalog.definition()))
    result = {}
    signatures = {}
    keys, counts = references()
    for key in catalog.selection(snapshot):
        folder = _folder(root, key)
        if not folder.exists():
            continue
        r = json.loads((folder / "receipt.json").read_text())
        item = r["model"]
        entry = catalog.describe(snapshot, key)
        check_env(r["backend"])
        if (
            r["protocol_sha256"] != protocol
            or r["boxes"] != boxes
            or r["order_sha256"] != metrics.key_hash(keys)
            or item["key"] != key
        ):
            raise ValueError("Stale record " + key)
        if (
            signatures.setdefault(entry["mode"], item["input_sha256"])
            != item["input_sha256"]
        ):
            raise ValueError("Different preprocessed inputs within the same mode")
        if strong:
            validate_pair(
                entry,
                item,
                lambda name, p=folder: (p / name).read_bytes(),
                keys,
                counts,
                boxes,
                check_boxes=False,
            )
        else:
            for arm in active(entry):
                form = item["arms"][arm]
                if (
                    form["sha256"] != entry[arm]["sha256"]
                    or form["inferences"] != len(keys)
                    or form["evidence"] != f"{key}_{arm}.npz"
                    or digest(folder / form["evidence"]) != form["evidence_sha256"]
                ):
                    raise ValueError("Corrupt checkpoint " + key)
        result[key] = r
    return result


def read_evidence(key, arm="base", boxes=False):
    """Return compact per-image scores and masks for new paired analyses."""
    if arm not in ("base", *METHODS):
        raise ValueError(arm)
    folder = _folder(records(boxes), key)
    r = json.loads((folder / "receipt.json").read_text())
    if r["protocol_sha256"] != sha(catalog.canonical(catalog.definition())):
        raise ValueError("Stale evidence")
    entry = catalog.describe(catalog.freeze(), key)
    if arm not in active(entry):
        arm = "base"
    receipt = r["model"]["arms"][arm]
    raw = (folder / f"{key}_{arm}.npz").read_bytes()
    if (
        sha(raw) != receipt["evidence_sha256"]
        or receipt["sha256"] != entry[arm]["sha256"]
    ):
        raise ValueError("Corrupt evidence")
    return metrics.unpack(raw, boxes)
