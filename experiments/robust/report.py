"""Render descriptive tables and an offline viewer from frozen, aggregate measurements."""

import json

from .data import HERE, OUT

PANELS = {
    "wider": ("主模型，WIDER 驗證集", "主模型", "公開資料已用於多輪研究，依官方難度索引評分。"),
    "oi": ("主模型，Open Images", "主模型", "全新外部資料來源。人工核實有臉及無臉各 600 張。"),
    "ufdd": ("主模型，UFDD 留出集", "主模型", "同一資料來源的 1,024 張新影像，沒有參與擬合或選參數。"),
    "follow_wider": ("探索版，WIDER 驗證集", "探索版", "主模型的公開結果促成這一項後續探索。"),
    "extra": ("探索版，第二批 Open Images", "探索版", "與第一批影像互斥，人工核實有臉及無臉各 512 張。"),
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
NAMES = {
    "stock": "原版 SCRFD-34G",
    "motion": "純幾何修正",
    "balanced": "上輪第二版",
    "robust": "本輪主模型",
    "yolo5m": "YOLOv5m-face",
    "yolo11m": "YOLO11m-face",
    "start": "85.576% 起點",
    "scrfd34": "34G 有關鍵點",
    "scrfd10": "10G 有關鍵點",
    "retina50": "RetinaFace-R50",
    "half": "半強度",
    "double": "雙倍強度",
    "pilot": "初步設定",
    "center_only": "只用中心特徵",
    "pooled": "合併資料等權訓練",
    "pointwise": "逐框二元分類",
    "no_strata": "移除臉高加權",
    "no_shield": "移除大臉保護",
    "no_prior": "移除尺寸先驗",
    "prior_only": "只加尺寸先驗",
    "no_both": "移除保護與先驗",
}
FACTORS = {
    "geometry": "G 中心修正",
    "hard_negatives": "H 困難負例",
    "iou_order": "Q 品質配對",
    "cross_domain": "D 跨域訓練",
}


def read(key):
    return json.loads((OUT / (key + ".json")).read_text())


def annotate(k):
    if len(k) == 8 and k[::2] == "ghqd":
        enabled = [
            label
            for bit, label in zip(k[1::2], ("幾何", "困難負例", "品質配對", "跨域"), strict=True)
            if bit == "1"
        ]
        return "、".join(enabled) or "基礎配對"
    return NAMES.get(k, k)


def render():
    panels = {}
    doc = [
        "# 固定預算下的完整消融與配對檢定",
        "",
        "[離線互動表](comparison.html)　[研究報告](README.md)",
        "",
        "AP50 為百分比。差值為該輪候選模型減去每列對照，單位是百分點。區間為 4,000 次配對重抽樣所得。主要對照另列各表 Bonferroni 同時單側下限。重算核對列未重複列入。",
        "",
    ]
    for key, (name, target, note) in PANELS.items():
        meta = read(key)
        values = {k: v for k, v in meta["results"].items() if not k.endswith("_replay")}
        axes = list(values["selected"])
        labels = {k: annotate(k) for k in values}
        labels["selected"] = target
        panels[key] = {
            "name": name,
            "target": target,
            "desc": note,
            "n": meta["images"],
            "axes": axes,
            "labels": labels,
            "family": meta["family"],
            "values": values,
            "effects": meta.get("effects", {}),
            "gate": meta["all_simultaneous_lower_positive"],
        }
        doc += [
            f"## {name}",
            "",
            f"{note} 共 {meta['images']:,} 張圖。[原始彙總]({key}.json)",
            "",
            "| 代碼 | 方法或開啟的因子 | " + " | ".join(METRICS[k] for k in axes) + " |",
            "|---|---|" + "---:|" * len(axes),
        ]
        for k, v in values.items():
            doc.append(
                f"| `{k}` | {labels[k]} | " + " | ".join(f"{100 * v[a]['ap']:.4f}" for a in axes) + " |"
            )
        if "effects" in meta:
            doc += [
                "",
                "### 各因子的八組配對平均差",
                "",
                "| 因子 | " + " | ".join(METRICS[k] for k in axes) + " |",
                "|---|" + "---:|" * len(axes),
            ]
            for k, row in meta["effects"].items():
                doc.append(
                    "| "
                    + FACTORS[k]
                    + " | "
                    + " | ".join(
                        f"{r['pp']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]"
                        for r in row.values()
                    )
                    + " |"
                )
        for axis in axes:
            doc += [
                "",
                f"### {METRICS[axis]} 的配對差值",
                "",
                "| 對照 | 差值 | 單項 95% 區間 | 同時下限 |",
                "|---|---:|---:|---:|",
            ]
            for k, v in values.items():
                if k == "selected":
                    continue
                item = v[axis]
                a, b = item["ci95_pp"]
                limit = item["simultaneous_lower_pp"]
                lb = "—" if limit is None else f"{limit:+.4f}"
                doc.append(
                    f"| {labels[k]} | {item['selected_minus_pp']:+.4f} | [{a:+.4f}, {b:+.4f}] | {lb} |"
                )
        doc.append("")
    data = {
        "panels": panels,
        "metrics": METRICS,
        "groups": FACTORS,
        "diagnostics": read("diagnostic"),
        "timing": read("timing"),
    }
    (OUT / "tables.md").write_text("\n".join(doc))
    (OUT / "comparison.html").write_text(
        (HERE / "viewer.html")
        .read_text()
        .replace(
            "__DATA__", json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
        )
    )


if __name__ == "__main__":
    render()
