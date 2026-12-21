"""Read public aggregate tables only. No galleries, input images or face identities."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..common import OUT, read

HERE = Path(__file__).resolve().parent
MODELS = {
    "resnet50": "ResNet-50",
    "resnet101": "ResNet-101",
    "convnext_tiny": "ConvNeXt-T",
    "convnext_small": "ConvNeXt-S",
    "mobilenet_v3_large": "MobileNetV3-L",
    "mobilenet_v3_small": "MobileNetV3-S",
    "efficientnet_b0": "EfficientNet-B0",
    "efficientnet_b1": "EfficientNet-B1",
    "vit_b_16": "ViT-B/16",
}
DOMAINS = {
    "afw": "AFW",
    "pascal": "PASCAL-Faces",
    "mmd": "Medical Mask",
    "oi": "Open Images",
}
DSETS = {
    "stl": "STL-10",
    "pets": "Oxford Pets",
    "euro": "EuroSAT",
    "dtd": "DTD",
    "resisc": "RESISC45",
}
SPLITS = {
    "threshold": "ImageNet-V2 Threshold",
    "r": "ImageNet-R",
    "sketch": "ImageNet-Sketch",
}


def result(name):
    return read(OUT / (name + ".json"))


def exists(name):
    return (OUT / (name + ".json")).is_file()


def data():
    raw = result("face/public/deployment")
    rules = result("face/head_lock")["models"]
    heavy = result("face/larger/measurement")["data"]
    extended = result("face/larger/lock")["models"]
    paired = {
        k: v
        for k, v in raw["paired"].items()
        if k in ("folded-base", "folded-constant4", "folded-worst4")
    }
    cases = {**raw["models"], **{k: v["mean"] for k, v in heavy.items()}}
    meta = {
        k: {"family": v["family"], "cost": v["source"]["total_mac"] / 1.0e9}
        for k, v in rules.items()
    }
    for k, v in extended.items():
        meta[k] = {"family": "YOLOv6", "cost": v["base"]["total_mac"] / 1.0e9}
    rows = {"all": raw["mean"], **cases}
    if exists("face/coordinate/results"):
        q = result("face/coordinate/results")
        rows["all"].update(q["mean"])
        for k, v in q["models"].items():
            rows[k].update(v)
        paired.update(q["paired"])
    panels = {}
    for stage in ("primary", "confirm"):
        file = "face/outside/" + stage
        if not exists(file):
            continue
        a = result(file)
        for k, entry in a["panels"].items():
            entry.pop("models", None)
            entry.pop("families", None)
            entry["averages"] = {name: v["ap"] for name, v in entry["averages"].items()}
        panels[stage] = a
    if exists("face/outside/policy_confirm"):
        extension = result("face/outside/policy_confirm")
        q = panels["confirm"]
        for name, vals in extension["average"].items():
            if name in q["averages"]:
                np.testing.assert_allclose(
                    vals, q["averages"][name], rtol=0, atol=1.0e-8
                )
            q["averages"][name] = vals
        for k, v in extension["panels"].items():
            q["panels"][k]["averages"].update(v["scores"])
    pruning = result("subset")
    frontier = result("frontier")
    initial = result("vision/internal/result")
    low = result("vision/generalization/results")
    extra = (
        result("vision/analytic/result") if exists("vision/analytic/result") else None
    )
    sensitivity = result("ranking/quartet")["axes"]
    bands = result("ranking/simultaneous")["axes"]
    for axis, section in sensitivity.items():
        for name, values in section.items():
            values.update(bands[axis][name])
    cifar = {}
    for k, dataset in [("c10", "CIFAR-10"), ("c100", "CIFAR-100")]:
        s = result("vision/" + k + "_scores")
        for labels, variants in s["results"].items():
            for test, v in variants.items():
                cifar[
                    (dataset if test == "test" else "CIFAR-10.1") + " · " + labels
                ] = v["mean_pct"]
    return {
        "rows": rows,
        "meta": meta,
        "paired": paired,
        "external": panels,
        "netnames": MODELS,
        "domains": DOMAINS,
        "datasets": DSETS,
        "testsets": SPLITS,
        "scalar": result("ranking/scalar")["certificates"],
        "repeats": result("face/outside/calibration_sensitivity")
        if exists("face/outside/calibration_sensitivity")
        else None,
        "matching": result("ranking/same_pairs")
        if exists("ranking/same_pairs")
        else None,
        "presence": result("face/outside/presence")
        if exists("face/outside/presence")
        else None,
        "guard": result("face/outside/gate_sensitivity")
        if exists("face/outside/gate_sensitivity")
        else None,
        "timing": result("face/coordinate/timing")
        if exists("face/coordinate/timing")
        else None,
        "analytic_control": result("vision/analytic/controls_result")
        if exists("vision/analytic/controls_result")
        else None,
        "directed": result("vision/analytic/directed_result")
        if exists("vision/analytic/directed_result")
        else None,
        "mobile_controls": result("vision/spectrum/controls")["scores"],
        "sweep": sensitivity,
        "risk": frontier["arms"],
        "matched": frontier["matched"],
        "prune": {
            k: {"arms": v["arms"], "tests": v["primary"]}
            for k, v in pruning["groups"].items()
        },
        "mac": pruning["mac_saved_pct"],
        "early": initial,
        "cifar": cifar,
        "low": {k: v["accuracy"] for k, v in low["per_domain"].items()}
        | {"all": low["macro"]},
        "mobile": result("vision/spectrum/diagnostics")["scores"],
        "analytic": extra,
    }


def dashboard():
    template = (HERE / "dashboard.html").read_text()
    content = json.dumps(
        data(), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    if template.count("DATA_OBJECT") != 1:
        raise ValueError("Expected unique data slot")
    for url, label in (
        ("README.md", "判讀與證據索引"),
        ("../../output/pdf/delta-study-zh.pdf", "中文研究報告"),
    ):
        if not (OUT / url).is_file():
            template = template.replace(f'<a href="{url}">{label}</a>', "")
    output = OUT / "index.html"
    output.write_text(template.replace("DATA_OBJECT", content.replace("<", "\\u003c")))
    print(output, output.stat().st_size)


if __name__ == "__main__":
    dashboard()
