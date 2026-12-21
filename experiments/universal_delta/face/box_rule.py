"""Optional local box-convention calibration, no identity information in the rule."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .. import median
from . import deploy, fewshot, patch

FORMAT = "projectg.box-convention.1"
METHODS = ("direct", "presence", "projection", "certified")


def labels(file, read_image):
    """Read one local JSON object per line and never retain the pixels."""
    path = Path(file)
    visited = set()
    with path.open(encoding="utf-8-sig") as stream:
        for line, text in enumerate(stream, 1):
            if not text.strip():
                continue
            data = json.loads(text)
            if (
                not isinstance(data, dict)
                or not isinstance(data.get("image"), str)
                or "boxes_xywh" not in data
            ):
                raise ValueError(f"第 {line} 行需要 image 和 boxes_xywh")
            image = (path.parent / data["image"]).resolve()
            if not image.is_file() or image in visited:
                raise ValueError(f"第 {line} 行圖片不存在或重複")
            visited.add(image)
            scene = data.get("scene", str(image))
            if not isinstance(scene, str) or not scene.strip():
                raise ValueError(f"第 {line} 行的 scene 應為非空字串")
            boxes = data["boxes_xywh"]
            if not isinstance(boxes, list) or any(
                not isinstance(r, list)
                or len(r) != 4
                or any(type(x) not in (float, int) for x in r)
                for r in boxes
            ):
                raise ValueError(f"第 {line} 行應使用每個框四個數字的陣列")
            rect = np.asarray(boxes, "d").reshape(-1, 4)
            if not np.isfinite(rect).all() or np.any(rect[:, 2:] <= 0):
                raise ValueError(f"第 {line} 行的座標須有限且寬高為正")
            yield scene, read_image(image), rect


def estimate(samples, backbone, method="direct"):
    if method not in METHODS or backbone not in deploy.catalog():
        raise ValueError("未知的模型或估計方式")
    groups = {}
    pairs = []
    count = 0
    total = 0
    for scene, p, b in samples:
        count += 1
        total += len(b)
        d = fewshot.offset(p, (b, np.ones(len(b), bool)))
        if len(d):
            pairs.append(d)
            groups.setdefault(scene, []).append(np.median(d, axis=0))
    if count == 0:
        raise ValueError("校準檔沒有資料")
    n = sum(map(len, pairs))
    active = np.zeros(4)
    status = "too_few_matches"
    if n >= 4:
        point = np.median(np.vstack(pairs), axis=0)
        if method == "direct":
            active = point
            status = "applied"
        else:
            units = np.stack([np.median(a, axis=0) for a in groups.values()])
            rule = median.solve(units, alpha=0.05)
            if method == "presence":
                active = point if np.any(rule["projection"]) else active
            else:
                active = rule[method]
            status = (
                "applied"
                if active.any()
                else ("not_enough_scenes" if not rule["rank"] else "uncertain")
            )
    return {
        "format": FORMAT,
        "backbone": backbone,
        "variant": "delta-base",
        "source_sha256": deploy.catalog()[backbone]["source"],
        "proposal_threshold": 0.05,
        "confidence_cut": 0.4,
        "mutual_iou": 0.45,
        "estimator": method,
        "resolution": 640,
        "status": status,
        "frames": count,
        "labels": total,
        "matches": n,
        "matched_scenes": len(groups),
        "delta": active.tolist(),
    }


def fit(manifest, dest, backbone, method, read_image, coreml=False):
    output = Path(dest)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"不覆寫既有檔案 {output}")
    if not Path(manifest).is_file():
        raise FileNotFoundError("缺少本機標註檔")
    detector = deploy.detector(backbone, "base", coreml)
    rule = estimate(
        ((scene, detector(im), gt) for scene, im, gt in labels(manifest, read_image)),
        backbone,
        method,
    )
    rule["calibration_backend"] = "Core ML + CPU" if coreml else "CPU"
    patch.write((json.dumps(rule, indent=2, allow_nan=False) + "\n").encode(), output)
    return rule


def load(file, backbone=None, variant=None):
    x = json.loads(Path(file).read_text())
    if (
        not isinstance(x, dict)
        or x.get("format") != FORMAT
        or not isinstance(x.get("backbone"), str)
    ):
        raise ValueError("不支援的校準規則")
    key = x["backbone"]
    if (backbone is not None and backbone != key) or (
        variant is not None and variant != "delta-base"
    ):
        raise ValueError("校準規則只能用於建立時的原版骨幹，不能疊加其他變換")
    if (
        key not in deploy.catalog()
        or x.get("source_sha256") != deploy.catalog()[key]["source"]
        or x.get("variant") != "delta-base"
        or x.get("resolution") != 640
        or x.get("estimator") not in METHODS
    ):
        raise ValueError("模型版本或規則不相符")
    v = x.get("delta")
    if (
        not isinstance(v, list)
        or len(v) != 4
        or any(type(a) not in (int, float) or not -2 <= a <= 2 for a in v)
    ):
        raise ValueError("無效的幾何修正")
    if x.get("status") not in (
        "applied",
        "too_few_matches",
        "not_enough_scenes",
        "uncertain",
    ) or (x["status"] != "applied" and any(v)):
        raise ValueError("拒絕狀態和實際更新量不一致")
    return x


def adapt(detector, rule):
    # This post-NMS map preserves candidate identities, confidences and order.
    if not any(rule["delta"]):
        return detector

    def run(bgr):
        return fewshot.apply(detector(bgr), rule)

    return run
