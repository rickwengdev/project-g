"""Exploratory follow-up after public WIDER errors, before any holdout scores."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from dataset import decode
from experiments.frontier.collect import Detector
from experiments.frontier.wider_ap import cached, evaluate
from experiments.single.audit import verify_graph
from experiments.single.dataset import VAL, names
from experiments.single.head import decode as decode_cells
from experiments.single.head import explicit, fold, layout, load_graph

from .base import HERE, KEY, OUT, ROOT, digest, export, initial, source
from .blind import unused, verify
from .fit import axes, regress
from .infer import model
from .metrics import independent, wider
from .public import read
from .rank import coefficients

FRESH = OUT / "followup_freeze.json"
CONTROLS = ("stock", "start", "selected", "balanced", "yolo5m", "yolo11m")


def build():
    data = source()
    _, size = coefficients(data)

    def projection(drift=0.8, x=1.2, y=1.0, gain=0.05, guard=0.0, **kwargs):
        op = axes(regress(data, protect=guard, **kwargs), drift, x, y)
        op[:, :, :2] += gain * size
        return op

    with np.load(ROOT / "maps.npz") as archive:
        old = dict(archive)
    chosen = projection()
    controls = {
        "balanced": chosen,
        "motion_only": projection(gain=0.0),
        "rank_only": old["stock"].copy(),
        "restore_guard": projection(guard=0.3),
        "full_gain": projection(gain=0.1),
        "no_direction": projection(odd=False),
        "isotropic": projection(isotropic=True),
        "x_only": projection(y=0.0),
        "y_only": projection(x=0.0),
        "no_drift": projection(drift=0.0),
        "no_sibling": projection(sibling=False),
        "unit": projection(drift=1.0, x=1.0),
        "start_with_rank": initial(),
        "restore_width": chosen + old["size_only"] - old["stock"],
    }
    for key in ("rank_only", "start_with_rank"):
        controls[key][:, :, :2] += 0.05 * size
    return controls


def lock():
    if FRESH.exists() or any((OUT / f"{k}.json").exists() for k in ("ufdd", "unused", "fresh")):
        raise ValueError("Follow-up can only be locked before previous holdout results")
    verify()
    cases = build()
    for op in cases.values():
        verify_graph(load_graph(KEY), fold(KEY, op))
    np.savez(ROOT / "followup.npz", **cases)
    manifest = {
        "primary_freeze": digest(OUT / "freeze.json"),
        "script": digest(Path(__file__)),
        "module": str(Path(__file__).relative_to(HERE.parent.parent)),
        "arm_hash": digest(ROOT / "followup.npz"),
        "export": export("balanced", cases["balanced"]),
        "basis": "Exploratory, after WIDER public evaluation. No gain search in this follow-up. Drop the confidence guard and size expansion, halve the extent-conditioned logit adjustment. Preserve the two axis gains and drift. Fixed before any UFDD or unused WIDER scores. Do not pick a replacement based on these results.",
        "fresh": "UFDD-384 train mirror, shuffled with seed 61429 after excluding byte duplicates with WIDER and the first UFDD holdout. Take first 1024 unique images. Same independent evaluator. No label-based subset selection.",
        "models": list(CONTROLS),
        "arms": list(cases),
    }
    with FRESH.open("x") as f:
        f.write(json.dumps(manifest, indent=2) + "\n")


def check():
    meta = json.loads(FRESH.read_text())
    for p, k in [
        (OUT / "freeze.json", "primary_freeze"),
        (Path(__file__), "script"),
        (ROOT / "followup.npz", "arm_hash"),
    ]:
        if digest(p) != meta[k]:
            raise ValueError("Follow-up manifest mismatch")
    if digest(ROOT / "balanced.onnx") != meta["export"]["sha256"]:
        raise ValueError("Follow-up model mismatch")


def detector(arm, coreml=True):
    if arm == "balanced":
        check()
        return Detector(KEY, 640, coreml, file=ROOT / "balanced.onnx")
    return model(arm, coreml)


def collect(arm, split, keys, archive):
    from time import perf_counter

    path = ROOT / f"{arm}_{split}.npz"
    receipt = path.with_suffix(".sha")
    if path.exists() and receipt.exists() and receipt.read_text() == digest(FRESH) + digest(path):
        return
    net = detector(arm)
    data = {}
    tic = perf_counter()
    with ZipFile(archive) as z:
        for i, (name, member) in enumerate(keys.items()):
            pred = net(decode(z.read(member)))
            if not np.isfinite(pred).all():
                raise ValueError("Non-finite detection")
            data[name] = pred[:, [0, 1, 2, 3, -1]].copy()
            if i % 512 == 0:
                print(arm, split, i, round(perf_counter() - tic, 2), flush=True)
    np.savez(path, **data)
    receipt.write_text(digest(FRESH) + digest(path))
    print("done", arm, split, len(keys), flush=True)


def fresh():
    verify()
    check()
    _, seen = unused()
    with ZipFile(ROOT / "annotations.zip") as z:
        prior = json.loads(z.read("annotations/ufdd_val.json"))
        obj = json.loads(z.read("annotations/ufdd_train.json"))
    with ZipFile(ROOT / "images.zip") as z:
        files = {Path(n).name: n for n in z.namelist() if n.lower().endswith(".jpg")}

        def entry(im):
            return files[Path(im["file_name"]).name]

        def sha(im):
            return hashlib.sha256(z.read(entry(im))).digest()

        seen.update(sha(im) for im in prior["images"])
        pool = sorted(obj["images"], key=lambda v: v["id"])
        if len(pool) != 5796:
            raise ValueError("UFDD split mismatch")
        keys = {}
        discarded = 0
        for idx in np.random.default_rng(61429).permutation(len(pool)):
            im = pool[idx]
            fp = sha(im)
            if fp in seen:
                discarded += 1
                continue
            seen.add(fp)
            keys[str(im["id"])] = entry(im)
            if len(keys) == 1024:
                break
    if len(keys) != 1024:
        raise ValueError("Incomplete split")
    for arm in CONTROLS:
        collect(arm, "fresh", keys, ROOT / "images.zip")
    gt = {}
    for name in keys:
        rows = [r for r in obj["annotations"] if str(r["image_id"]) == name]
        boxes = np.asarray([r["bbox"] for r in rows], dtype="d").reshape(-1, 4)
        valid = np.array([not (r.get("iscrowd", 0) or r.get("ignore", 0)) for r in rows], bool)
        gt[name] = (boxes, valid & (boxes[:, 2:] > 0).all(1))
    check()
    verify()
    stream = (
        ("selected" if k == "balanced" else "first" if k == "selected" else k, read(k + "_fresh"))
        for k in CONTROLS
    )
    report = independent(stream, gt, True)
    report.update(
        manifest=digest(FRESH),
        discarded=discarded,
        selected="balanced",
        first="original selection",
        order_sha256=hashlib.sha256("\n".join(keys).encode()).hexdigest(),
    )
    (OUT / "fresh.json").write_text(json.dumps(report, indent=2) + "\n")


def public():
    check()
    with np.load(ROOT / "followup.npz") as f:
        arms = dict(f)
    _, scales = layout(load_graph(KEY))
    diagnostics = {k: {} for k in arms}
    for i, name in enumerate(names("val")):
        with np.load(ROOT / "val" / f"{i:04}.npz") as f:
            idx = f["idx"]
            raw = np.pad(f["raw"], ((0, 0), (0, 20)))
            params = f["params"]
        for k, op in arms.items():
            diagnostics[k][name] = decode_cells(explicit(raw, idx, scales, op), idx, params)
    pred = read("balanced_val")
    replay = evaluate(diagnostics.pop("balanced"))
    delta = {k: 100 * (v - replay[k]) for k, v in evaluate(pred).items()}
    if max(map(abs, delta.values())) > 0.003:
        raise ValueError("Check replay")

    def stream():
        yield "selected", pred
        yield "stock", cached(KEY + "_640")
        for label in ("start", "selected", "yolo5m", "yolo11m"):
            yield ("first" if label == "selected" else label), read(label + "_val")
        for label in ("scrfd34", "scrfd10", "retina50"):
            yield label, cached(label + "_640")
        yield from diagnostics.items()

    results = wider(
        stream(), ("stock", "start", "first", "yolo5m", "yolo11m", "scrfd34", "scrfd10", "retina50")
    )
    results.update(selected="balanced", first="original selection", direct_minus_replay_pp=delta)
    (OUT / "followup_wider.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "lock":
        lock()
    elif sys.argv[1] == "public":
        public()
    elif sys.argv[1] == "fresh":
        fresh()
    elif sys.argv[1] == "collect":
        collect("balanced", "val", {n: "WIDER_val/images/" + n for n in names("val")}, VAL)
    else:
        raise ValueError("Unknown task")
