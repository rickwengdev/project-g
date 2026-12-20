"""A separate exploratory checkpoint and prospective, disjoint Open Images panel."""

import json

import numpy as np
from PIL import Image

from dataset import decode
from experiments.direction.metrics import (
    PROXIES,
    bootstrap,
    comparisons,
    external_sample,
)
from experiments.direction.verify_results import direct as verify_overall
from experiments.frontier.collect import Detector
from experiments.frontier.paired import sample
from experiments.frontier.wider_ap import LEVELS, evaluate
from experiments.single.cache import tensor
from experiments.single.head import LEVEL, features, layout, load_graph
from experiments.single.head import decode as boxes

from .cache import trace
from .data import HERE, OI, OUT, ROOT, annotations, digest
from .evaluate import previous, read
from .head import KEY, geometry, motion
from .infer import images, model, store
from .lock import verify
from .protect import prior
from .replay import project

LOCK = OUT / "exploratory.json"
ARMS = ("protected", "robust", "yolo5m", "yolo11m")
FAMILY = ("stock", "balanced", "robust", "motion", "yolo5m", "yolo11m")


def detector(coreml=True):
    path = ROOT / "protected.onnx"
    if digest(path) != json.loads((OUT / "protected.json").read_text())["models"]["protected"]["sha256"]:
        raise ValueError("Wrong export")
    return Detector(KEY, 640, coreml, file=path)


def collect_val():
    net = detector()
    data = {}
    for i, (k, im) in enumerate(images("wider")):
        data[k] = net(im)[:, [0, 1, 2, 3, -1]].copy()
        if i % 512 == 0:
            print("followup wider", i, flush=True)
    store("wider", "protected", data)


def manifest():
    keys = json.loads((ROOT / "extra.json").read_text())
    old = json.loads((ROOT / "oi.json").read_text())
    if len(keys) != 1024 or set(old) & set(keys) or set(old.values()) & set(keys.values()):
        raise ValueError("Invalid holdout")
    files = (
        [HERE / f for f in ["follow.py", "protect.py", "extra_data.py"]]
        + [ROOT / f for f in ["extra.json", "protected.onnx", "protected_filters.npz"]]
        + [OUT / "protected.json"]
    )
    return {
        "first": verify(),
        "files": {str(p.relative_to(HERE.parents[1])): digest(p) for p in files},
        "reason": "Exploratory after seeing public WIDER performance of the primary. Keep the same geometry, penalize rank changes on high-quality large positives and retain a scaled size prior. No original blind scores available at lock.",
        "extra": "Next 512 verified positive and 512 negative Open Images V5 val using the original rule, no duplicate bytes or image IDs. No reuse of the primary blind panels. Same endpoints and bootstrap. No new candidate after scoring.",
        "family": list(FAMILY),
    }


def lock():
    if any((OUT / (k + ".json")).exists() for k in ("oi", "ufdd", "extra", "follow_wider")):
        raise ValueError("Existing results prevent prospective freeze")
    data = manifest()
    with LOCK.open("x") as f:
        f.write(json.dumps(data, indent=2) + "\n")


def frames():
    for k, h in json.loads((ROOT / "extra.json").read_text()).items():
        p = OI / (k + ".jpg")
        if digest(p) != h:
            raise ValueError("Changed image")
        yield k, decode(p.read_bytes())


def labels():
    result = {}
    temp = {k: [] for k in json.loads((ROOT / "extra.json").read_text())}
    for r in annotations(True):
        k = r["ImageID"]
        if k not in temp:
            continue
        if any(r[t] != "0" for t in ("IsGroupOf", "IsInside", "IsDepiction")):
            raise ValueError("Unsupported box")
        a, b, c, d = [float(r[t]) for t in ("XMin", "YMin", "XMax", "YMax")]
        if not (0 <= a < c <= 1 and 0 <= b < d <= 1):
            raise ValueError("Invalid bbox")
        temp[k].append([a, b, c - a, d - b])
    verified = {
        r["ImageID"]: int(r["Confidence"]) for r in annotations(False) if r["Source"] == "verification"
    }
    for k, rows in temp.items():
        with Image.open(OI / (k + ".jpg")) as im:
            w, h = im.size
            if im.getexif().get(274, 1) != 1:
                raise ValueError("Unexpected orientation")
        if verified[k] != bool(rows):
            raise ValueError("Invalid panel")
        result[k] = (np.asarray(rows, "d").reshape(-1, 4) * [w, h, w, h], np.ones(len(rows), bool))
    if sum(len(t) == 0 for t, _ in result.values()) != 512:
        raise ValueError("Unbalanced")
    return result


def ablate():
    from scipy.special import expit, logit

    with np.load(ROOT / "protected_filters.npz") as f:
        filters = dict(f)
    with np.load(ROOT / "frozen.npz") as f:
        filters["robust"] = f["h1q1d1"]
    sizes = json.loads((OUT / "protected.json").read_text())["scale"]
    sizes["robust"] = 0.0
    groups = {name: {} for name in ["stock", "motion", "balanced", *filters]}
    net = trace()
    _, scales = layout(load_graph(KEY))
    delta = prior()[0, :, :2]
    translation = motion()
    for i, (key, im) in enumerate(frames()):
        x, params = tensor(im)
        raw, scores = project(net.run(x), np.stack(list(filters.values())))
        shift = features(np.pad(raw, ((0, 0), (0, 20))), LEVEL, scales) @ delta
        alt = expit(logit(raw[:, :2].clip(1e-12, 1.0 - 1e-7)) + shift)
        for j, k in enumerate(filters):
            if sizes[k]:
                scores[j] = expit(logit(scores[j].clip(1e-12, 1.0 - 1e-7)) + sizes[k] * shift)
        ids = np.flatnonzero((np.maximum.reduce([raw[:, :2], alt, scores.max(0)]) > 0.05).any(1))
        geom = geometry(raw[ids], ids, scales, translation)
        groups["stock"][key] = boxes(raw[ids], ids, params)
        groups["motion"][key] = boxes(geom, ids, params)
        geom[:, :2] = alt[ids]
        groups["balanced"][key] = boxes(geom, ids, params)
        for j, k in enumerate(filters):
            geom[:, :2] = scores[j, ids]
            groups[k][key] = boxes(geom, ids, params)
        if i % 512 == 0:
            print("ablate extra", i, flush=True)
    for k, v in groups.items():
        store("extra", "diag_" + k, v)


def report(external):
    gt = labels() if external else None
    groups = {k: i for i, k in enumerate(sorted(gt))} if external else None
    w = bootstrap(len(gt) if external else 61)
    rows = {}
    fixed = {}
    errors = {}
    split = "extra" if external else "wider"
    other = (
        (
            "stock",
            "balanced",
            "motion",
            "no_shield",
            "no_prior",
            "no_both",
            "prior_only",
            "protected",
            "robust",
        )
        if external
        else ("stock", "motion", "balanced", "start", "scrfd34", "scrfd10", "retina50")
    )
    for k in (*ARMS, *other):
        if external:
            replay = ("selected" if k == "protected" else k) in rows
            pred = read(split, ("diag_" if k in other and (k not in ARMS or replay) else "") + k)
            label = "selected" if k == "protected" else k
            values = external_sample(pred, gt, groups, w)
            if replay or label in rows:
                errors[k] = float(100 * np.max(np.abs(rows[label][0] - values[0])))
                np.testing.assert_allclose(rows[label][0], values[0], atol=0.0001, rtol=0)
                continue
            rows[label] = values
            fixed[label] = verify_overall(pred, gt)
            np.testing.assert_allclose(fixed[label]["ap50"], values[0, 0], atol=1.0e-9)
        else:
            from experiments.frontier.wider_ap import cached

            if k in ("robust", "protected"):
                pred = read(split, k)
            elif k in ("balanced", "start", "yolo11m", "yolo5m"):
                pred = previous(k)
            elif k == "motion":
                pred = read(split, "arm_motion")
            else:
                pred = cached((KEY if k == "stock" else k) + "_640")
            label = "selected" if k == "protected" else k
            rows[label] = sample(pred, w)
            np.testing.assert_allclose(rows[label][0], list(evaluate(pred).values()), atol=1e-9, rtol=0)
            from experiments.frontier.wider_ap import annotations

            from .evaluate import at_half

            fixed[label] = at_half(pred, annotations(), False)
    family = FAMILY if external else (*FAMILY, "start", "scrfd34", "scrfd10", "retina50")
    summary = comparisons(rows, PROXIES if external else LEVELS, family)
    summary.update(at_half=fixed, images=len(gt) if external else 3226, selected="protected")
    if external:
        summary.update(replay_error_pp=errors, empty=512, faces=sum(len(a) for a, b in gt.values()))
    (OUT / ("extra.json" if external else "follow_wider.json")).write_text(
        json.dumps(summary, indent=2) + "\n"
    )


def run():
    if manifest() != json.loads(LOCK.read_text()):
        raise ValueError("Not frozen")
    for k in ARMS:
        net = detector() if k == "protected" else model(k)
        result = {}
        for i, (key, im) in enumerate(frames()):
            result[key] = net(im)[:, [0, 1, 2, 3, -1]].copy()
            if i % 512 == 0:
                print("extra", k, i, flush=True)
        store("extra", k, result)
    ablate()
    if manifest() != json.loads(LOCK.read_text()):
        raise ValueError("Changed after freeze")
    report(True)


if __name__ == "__main__":
    import sys

    {"lock": lock, "collect": collect_val, "report": lambda: report(False), "run": run}[sys.argv[1]]()
