"""Generate a self-contained comparison viewer and full, unrounded machine-readable result links."""

import json

from .base import HERE, OUT

PANELS = {
    "followup_wider": (
        "第二版 · WIDER 公開驗證",
        "第二版",
        3226,
        "公開集已用來診斷第一版。這是探索性比較。",
    ),
    "wider": (
        "第一版 · WIDER 公開驗證",
        "第一版",
        3226,
        "以 WIDER 訓練開發集挑選候選版。前一輪已知起點成績。",
    ),
    "fresh": (
        "第二版 · UFDD 新留出集",
        "第二版",
        1024,
        "由 UFDD 的訓練部分另抽影像，排除與前一組及 WIDER 位元相同的影像。",
    ),
    "ufdd": ("第一版 · UFDD 外部盲測", "第一版", 628, "UFDD-384 驗證部分，保留無人臉影像以計入誤報。"),
    "unused": (
        "第一版 · WIDER 額外留出集",
        "第一版",
        2048,
        "本輪修正未使用的 WIDER 訓練影像。原始預訓練骨幹可能看過。",
    ),
}
NAMES = {
    "stock": "SCRFD-34G 原版",
    "start": "85.576% 起點",
    "first": "第一版",
    "scrfd34": "SCRFD-34G 有定位點",
    "scrfd10": "SCRFD-10G 有定位點",
    "retina50": "RetinaFace-R50",
    "yolo5m": "YOLOv5m-face",
    "yolo11m": "YOLO11m-face",
    "geometry": "第一版只改幾何",
    "motion": "只改中心",
    "motion_only": "只改中心",
    "x_only": "僅修正水平位移",
    "y_only": "僅修正垂直位移",
    "start_retuned": "起點配新版增益",
    "no_drift": "移除平均偏移",
    "no_guard": "移除位移限制",
    "unit": "中心位移採單位增益",
    "fixed": "固定平移",
    "no_direction": "移除方向資訊",
    "no_sibling_score": "移除另一框的分數",
    "no_sibling": "移除另一框的分數",
    "no_robust": "移除穩健加權",
    "isotropic": "等向正規化",
    "size_only": "尺寸及分數修正",
    "start_with_size": "起點加尺寸及分數修正",
    "rank_only": "僅調整分數",
    "no_scale_rank": "移除尺寸排序修正",
    "no_quality_rank": "移除品質排序修正",
    "quality_probe": "品質排序對照",
    "scale_probe": "尺寸排序對照",
    "height_only": "僅保留高度調整",
    "width_only": "僅保留寬度調整",
    "restore_guard": "加回位移限制",
    "full_gain": "恢復第一版排序強度",
    "start_with_rank": "起點搭配第二版排序",
    "restore_width": "加回寬度調整",
}
METRICS = {
    "easy": "Easy",
    "medium": "Medium",
    "hard": "Hard",
    "overall": "整體",
    "height50": "臉高 ≥50 px",
    "height25": "臉高 ≥25 px",
    "height10": "臉高 ≥10 px",
}


def read(stem):
    return json.loads((OUT / (stem + ".json")).read_text())


def render():
    panels = {}
    lines = [
        "# 完整配對成績與消融",
        "",
        "[互動檢視](comparison.html) · [實驗說明](README.md)",
        "",
        "所有成績均為 AP50 百分比。差值為該輪候選版減去該列模型，單位為百分點。區間以 4,000 次配對重抽計算。整體判定使用 Bonferroni 同時單側 95% 下限。無下限者為額外消融。",
        "",
    ]
    for k, (name, target, num, desc) in PANELS.items():
        data = read(k)
        rows = data["results"]
        units = list(rows["selected"])
        title = [METRICS[v] for v in units]
        n = data.get("images", num)
        panels[k] = {
            "name": name,
            "title": target,
            "n": n,
            "desc": desc,
            "axes": units,
            "family": data["family"],
            "rows": rows,
            "all": data["all_positive"],
            "gate": data["all_simultaneous_lower_positive"],
        }
        lines += [
            f"## {name}",
            "",
            f"{desc} 影像數為 {n:,}。主要比較共 {data['comparisons']} 項。[彙總 JSON]({k}.json)",
            "",
        ]
        if "targets" in data:
            lines += [
                "高度門檻可重疊，沒有套用 WIDER 的官方難度名稱。各組目標數依序為 "
                + "、".join(map(str, data["targets"]))
                + f"。無框圖片 {data['empty_images']} 張。",
                "",
            ]
        lines += ["| 模型或消融 | " + " | ".join(title) + " |", "|---|" + "---:|" * len(units)]
        for label, vals in rows.items():
            display = target if label == "selected" else NAMES.get(label, label)
            lines.append(
                f"| {display} (`{label}`) | "
                + " | ".join(f"{100 * vals[u]['ap']:.4f}" for u in units)
                + " |"
            )
        for u in units:
            lines += [
                "",
                f"### {target}減對照組，{METRICS[u]}",
                "",
                "| 對照組 | 差值 | 95% 區間 | 同時下限 |",
                "|---|---:|---:|---:|",
            ]
            for label, vals in rows.items():
                if label == "selected":
                    continue
                d = vals[u]
                lo, hi = d["ci95_pp"]
                lb = d["simultaneous_lower_pp"]
                bound = "—" if lb is None else f"{lb:+.4f}"
                lines.append(
                    f"| {NAMES.get(label, label)} | {d['selected_minus_pp']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {bound} |"
                )
        lines.append("")
    (OUT / "tables.md").write_text("\n".join(lines))
    blob = {"panels": panels, "labels": NAMES, "metrics": METRICS, "timing": read("timing")}
    template = (HERE / "viewer.html").read_text()
    (OUT / "comparison.html").write_text(
        template.replace(
            "__DATA__", json.dumps(blob, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
        )
    )


if __name__ == "__main__":
    render()
