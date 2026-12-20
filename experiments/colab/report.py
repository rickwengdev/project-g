"""Regenerate the comparison tables using aggregate measurements only."""

import json

from .audit import OUT

LABELS = {
    "motion": "純定位版，初始化",
    "stock": "SCRFD-34G 原版",
    "balanced": "前輪方向修正",
    "robust": "跨域排序",
    "protected": "大臉保護版",
    "selected": "Colab 聯合訓練",
    "yolo5m": "YOLOv5m-face",
    "yolo11m": "YOLO11m-face",
    "joint": "訓練後，搜尋所得感受野",
    "restored": "訓練後，還原感受野",
    "search_only": "訓練前，搜尋所得感受野",
}


def read(stem):
    return json.loads((OUT / (stem + ".json")).read_text())


def diff(item):
    a, b = item["ci95_pp"]
    return f"{item['selected_minus_pp']:+.3f} [{a:+.3f}, {b:+.3f}]"


def render():
    train = read("training")
    text = [
        "# Colab 實驗數據",
        "",
        "每欄的 AP50 以百分比表示。差值為聯合訓練版減該列對照，方括號為 4,000 次配對重抽的單項 95% 區間，單位為百分點。",
        "",
        "## 開發集感受野搜尋",
        "",
        "特徵層依步幅 8、16、32 排列。各域代理風險為候選框二元交叉熵加 0.1 倍最高背景分數和 0.8 倍未覆蓋比例。此處只檢查最高分的 512 個原始候選，以 IoU 0.5 和分數 0.3 判斷覆蓋，不含 NMS。排序依兩域較高的風險加兩域風險總和的四分之一，越小越好。",
        "",
        "| 膨脹率 | WIDER 風險 | UFDD 風險 | 選擇分數 |",
        "|---|---:|---:|---:|",
    ]
    for r in train["search"]:
        text.append(
            f"| {r['dilation']} | {r['dev']['wider']['risk']:.5f} | {r['dev']['ufdd']['risk']:.5f} | {r['value']:.5f} |"
        )
    text += [
        "",
        "## 3,226 張 WIDER FACE 公開驗證圖",
        "",
        "| 方法 | Easy | Medium | Hard | Hard 差值 [95% 區間] | 命中 | 誤報 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    w = read("wider")
    for k, r in w["results"].items():
        ap = " | ".join(f"{100 * v['ap']:.4f}" for v in r.values())
        t = w["at_half"][k]
        text.append(
            f"| {LABELS[k]} | {ap} | {diff(r['hard'])} | {t['correct_at_half']:,} | {t['false_at_half']:,} |"
        )
    text += [
        "",
        "命中與誤報使用 Hard 索引及 0.5 分數門檻。YOLO 對照的神經網路算量不同。所有逐項區間及主要比較的同時單側下限見 [WIDER 摘要](wider.json)。",
        "",
        "## 同一批權重下的感受野消融",
        "",
        "| 組合 | Easy | Medium | Hard |",
        "|---|---:|---:|---:|",
    ]
    for key, items in read("ablation")["ap"].items():
        text.append(
            "| " + LABELS[key] + " | " + " | ".join(f"{100 * v:.4f}" for v in items.values()) + " |"
        )
    text += [
        "",
        "[配對差值](ablation.json) 只比較同一權重切換膨脹率的結果。兩個訓練後的組別來自同一次訓練，不代表在原始感受野下重新訓練的效果。",
    ]
    for k, label in [("oi", "Open Images V5"), ("ufdd", "UFDD-384")]:
        d = read(k)
        text += [
            "",
            "## " + label + " 新留出集",
            "",
            f"共 {d['images']} 張圖，{d['target_faces']} 張有效人臉，{d['empty']} 張無臉圖片。最小臉高依原始標註的像素計算，各組可重疊。[配對區間]({k}.json)",
            "",
            "| 方法 | 整體 AP | ≥50 px | ≥25 px | ≥10 px | 整體差值 [95% 區間] | 無臉圖片誤報數 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for key, r in d["results"].items():
            aps = " | ".join(f"{100 * v['ap']:.4f}" for v in r.values())
            text.append(
                f"| {LABELS[key]} | {aps} | {diff(r['overall'])} | {d['at_half'][key]['empty_images_with_fp_at_half']} |"
            )
    timing = read("timing")
    text += [
        "",
        "## Mac 配對計時",
        "",
        "同一批 160 張已解碼圖片，在暖機後輪替三次。包含預處理、前向推論、後處理，排除影像解碼與首次編譯。",
        "",
        "| 方法 | 中位 ms | p95 ms | 相對純定位版中位變化 |",
        "|---|---:|---:|---:|",
    ]
    for k in ("motion", "balanced", "selected"):
        m = timing[k]
        text.append(f"| {LABELS[k]} | {m['p50_ms']:.3f} | {m['p95_ms']:.3f} | {m['change_pct']:+.3f}% |")
    (OUT / "tables.md").write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    render()
