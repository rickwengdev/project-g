"""Render the two public training-development panels with explicit evaluation boundaries."""

from __future__ import annotations

import argparse
import json

from experiments.selective.common import digest

from . import challenge, views

NAMES = {"y7": "YOLOv7-Face", "m6l": "YOLOv6-L Face"}
DISPLAY = {
    "s640": "640",
    "s640_mirror": "640 ＋ 翻轉",
    "s960": "960",
    "rect1280": "1280 × 960 按方向",
    "s1280": "1280",
    "tile2": "2 × 2 瓦片",
    "s640_s960": "640 ＋ 960",
    "s640_rect1280": "640 ＋ 方向矩形",
    "s640_s1280": "640 ＋ 1280",
    "s640_tile2": "640 ＋ 四瓦片",
    "s1600": "1600",
    "s640_s960_s1280": "640 ＋ 960 ＋ 1280",
    "s640_s1600": "640 ＋ 1600",
    "s1280_mirror": "1280 ＋ 翻轉",
    "tile2_s1280": "四瓦片 ＋ 1280",
    "tile3": "3 × 3 瓦片",
    "s640_tile3": "640 ＋ 九瓦片",
    "all_views": "全部 20 次前向",
}
KEY_METHODS = (
    "s640",
    "s960",
    "rect1280",
    "s1280",
    "tile2",
    "s1600",
    "tile3",
    "all_views",
)


def interval(v):
    lo, hi = v["ci95_pp"]
    return f"{v['pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def report(suite):
    conditional = suite is challenge

    def read(name):
        return json.loads((suite.OUT / (name + ".json")).read_text())

    docs = {k: read(k) for k in NAMES}
    if any(p["missing"] or p["plan"] != digest(suite.PLAN) for p in docs.values()):
        raise ValueError("Inconsistent or incomplete sweep")
    ref = docs["y7"]
    size = ref["paired_images"]
    density = ref["positive_frames"]["height_lt10"]
    concentration = 100 * ref["largest_image_fraction"]["height_lt10"]
    tiny = ref["targets"]["height_lt10"]
    total = ref["targets"]["all_valid"]
    lines = [
        "# " + ("小臉條件式敏感度" if conditional else "多視角與解析度的隨機樣本初篩"),
        "",
        f"固定 WIDER 訓練集舊開發切分中的 {size} 張圖，共 {total:,} 個有效框。其中 {density} 張含有合計 {tiny} 個高度小於 10 像素的目標，單張最多占 {concentration:.1f}%。",
        (
            "本組是在首批隨機樣本發現高度集中後追加，先要求每張含 1 至 50 個極小臉，再按固定雜湊抽出 48 張。它和首批 64 張及先前校準 fit 均不重疊。這是對特定場景的條件式分析。"
            if conditional
            else "首批未按臉部數量篩選。由於極小臉集中在少數場景，應另外查閱[條件式敏感度](../tiny_sensitivity/README.md)。"
        ),
        "",
        "**使用限制**　外部模型可能在預訓練階段見過這些影像。所有數值都只供工程探索。全體 AP 使用有效框，並非官方 Easy、Medium、Hard。沒有讀取新盲測、官方驗證或測試影像。對照均使用同一份未改動原始權重，不含已接受的幾何修正。",
        "",
        "## 評測步驟與讀表方式",
        "",
        "保留長寬比置中補邊，RGB 除以 255，空白區像素 114。矩形依方向使用寬 1280 高 960 或相反，瓦片兩軸相鄰區域重疊約 25%，各片輸入 640。翻轉後先映回原圖。多視角合併採原分數穩定排序，嚴格大於 0.05，取前 5,000，使用 IoU 0.4 貪婪 NMS，最多留 750。",
        "",
        "表格的 AP50 與 AP75 使用全體有效框和 WIDER 含端點座標的配對規則。小臉分組僅依原圖高度。極小臉覆蓋率計算在 score > 0.005 下，至少有一個框達 IoU 0.5 的比例，未做一對一配對或 NMS。召回則為正式 0.05 流程後的真陽性率。TP / FP 以顯示分數 ≥ 0.5 計算。精度與召回單位為百分比。",
        "",
        "每個 Conv 或 ConvTranspose 乘加算兩個浮點運算，表列單張圖名義 GFLOP，不含非線性、解碼、影像搬移及 NMS。效益為相對 640 基線每增加 100 GFLOP，極小臉召回增加的百分點，不能直接換算成延遲。",
        "",
    ]
    for key, title in NAMES.items():
        d = docs[key]
        lines.extend(
            [
                f"## {title}",
                "",
                "| 視角 | GFLOP | 全體 AP50 | 全體 AP75 | 高 <20 召回 | 高 <10 覆蓋 | 高 <10 召回 | 效益 | 全體 TP / FP |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for a, v in d["arms"].items():
            all_faces = v["all_valid"]
            x = v["height_lt10"]
            gain = x["recall_pp_per_extra_100_gflop"]
            ef = "—" if gain is None else f"{gain:+.2f}"
            lines.append(
                f"| {DISPLAY[a]} | {v['gflop_per_image']:.1f} | {100 * all_faces['ap50']:.2f} | {100 * all_faces['ap75']:.2f} | {100 * v['height_lt20']['recall05']:.2f} | {100 * x['coverage005']:.2f} | {100 * x['recall05']:.2f} | {ef} | {all_faces['hits']['recall50']} / {all_faces['hits']['fp50']} |"
            )
        lines.extend(
            [
                "",
                f"[完整逐項統計與來源摘要]({key}.json) · [配對對照]({key}_contrasts.json) · [各階段計數]({key}_capacity.json) · [截斷驗收]({key}_caps.json)",
                "",
                "### 同張影像的配對差值",
                "",
                "相減順序依表中第一欄，單位為百分點和逐項 95% 百分位區間。相同影像權重重抽 4,000 次，固定全樣本分數正規化，某一組若抽不到目標則略過該次的組內估計。未校正多重比較，不能作為確認性檢定。",
                "",
                "| 左減右 | GFLOP 差 | 有效框 AP50 | 極小臉召回 | 極小臉各自獨有覆蓋數 |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for tag, row in read(key + "_contrasts")["comparisons"].items():
            first, second = tag.split("_minus_")
            t = row["height_lt10"]
            count = t["exclusive_at_005"]
            lines.append(
                f"| {DISPLAY[first]} 減 {DISPLAY[second]} | {row['gflop_difference']:+.1f} | {interval(row['all_valid']['ap50'])} | {interval(t['recall05'])} | {count[0]} / {count[1]} |"
            )
        lines.extend(
            [
                "",
                "### 極小臉從候選到命中的損失",
                "",
                "前六個數值是每階段仍有機會命中或已命中的目標數。第 3 欄的最近匹配依模型預測框最大 IoU 指派給單一真值，移除不可能同時匹配的重複覆蓋。最後一欄另外移除前後數量上限，分數下限與 NMS IoU 維持不變。",
                "",
                "| 視角 | 0.005 覆蓋 | 0.05 覆蓋 | 最近匹配 | 前 5000 | NMS 後 | 後 750 | 解除兩上限 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        cap = read(key + "_capacity")["arms"]
        for a in KEY_METHODS:
            row = cap[a]
            measures = " | ".join(str(x[2]) for x in row["stages"].values())
            lines.append(
                f"| {DISPLAY[a]} | {measures} | {row['policies']['neither']['hits'][2]} |"
            )
        lines.append("")
        if conditional:
            low = read(key + "_tail")
            lines.extend(
                [
                    "### 低分尾部與前截斷的獨立消融",
                    "",
                    "四欄均保留後 750。每格依序為極小臉命中數與全體 AP50 百分比。另有[不分箱排序、誤報及配對資料]("
                    + key
                    + "_tail.json)。在同一前截斷設定下，放低門檻只將低分候選接到原有結果之後，程式逐張核對原有框與順序完全保留。0.5 顯示門檻的 TP 和 FP 因而不變，低分候選可能大幅增加後處理成本。",
                    "",
                    "| 視角 | 前 5000、0.05 | 前 5000、0.005 | 不限前數、0.05 | 不限前數、0.005 |",
                    "|---|---:|---:|---:|---:|",
                ]
            )
            for a in KEY_METHODS:
                row = low["arms"][a]
                measurements = " | ".join(
                    f"{v['hits'][2]} / {100 * v['ap50'][0]:.2f}" for v in row.values()
                )
                lines.append(f"| {DISPLAY[a]} | {measurements} |")
            lines.append("")
    lines.append(
        "[重現步驟及部署介面](../../../../experiments/selective/heavy/README.md)"
    )
    (suite.OUT / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--challenge", action="store_true")
    report(challenge if p.parse_args().challenge else views)
