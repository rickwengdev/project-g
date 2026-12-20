"""Render the numerical appendix, interactive comparison and long-format CSV."""

import csv
import json

import numpy as np

from experiments.robust.data import digest

from .build import verify
from .common import HERE, OUT, PLAN
from .registry import FILES, LOCK, family
from .sensitivity import across

ARMS = dict(
    zip(
        PLAN["arms"],
        (
            "原版",
            "位移",
            "尺寸",
            "排序",
            "位移＋尺寸",
            "位移＋排序",
            "尺寸＋排序",
            "完整零校準",
            "等比例縮放",
            "只用 WIDER 擬合",
            "兩域平均損失",
            "另用 16 張校準",
        ),
        strict=True,
    )
)
SPLITS = {"ufdd": "UFDD", "oi": "Open Images", "fddb256": "FDDB 附加"}
ORDER = sorted(FILES, key=lambda k: (family(k), k))


def load(n):
    return json.loads((OUT / (n + ".json")).read_text())


def fmt(v):
    a, b = v["ci95"]
    return f"{v['pp']:+.3f} [{a:+.3f}, {b:+.3f}]"


def macro(panel, metric, name="zero", light=False):
    costs = load("freeze")["models"]
    selected = {
        k: (v[name][metric] - v["base"][metric]) * 100
        for k, v in panel["models"].items()
        if not light or not costs[k]["over_24g"]
    }
    return float(across(selected))


def dataset():
    lock = verify()
    blind = load("blind")
    extra = load("extra")
    public = load("public")
    timer = load("timing")
    if {
        public["lock"],
        blind["lock_sha256"],
        timer["lock"],
        load("rotation")["lock"],
        load("novel_lock")["base_freeze"],
        load("confirm_lock")["base"],
    } != {digest(LOCK)}:
        raise ValueError("Mixed model freezes")
    if extra["freeze"] != digest(OUT / "novel_lock.json") or load("confirm_results")[
        "lock"
    ] != digest(OUT / "confirm_lock.json"):
        raise ValueError("Mixed model freezes")
    if set(public["models"]) != set(FILES):
        raise ValueError("WIDER results incomplete")
    panels = blind["panels"] | {"fddb256": extra}
    for s, p in panels.items():
        p["count"] = 512 if s != "fddb256" else 256
    info = {}
    for k in ORDER:
        cost = lock["models"][k]["before"]
        t = timer["models"][k]
        info[k] = {
            "family": family(k),
            "mac": cost["conv_mac"] / 1.0e9,
            "extra": cost["matmul_mac"] / 1.0e9,
            "ms": [t[a]["p50_ms"] for a in ("base", "zero")],
        }
    return {
        "panels": panels,
        "passed": blind["passed"],
        "wins": blind["positive_on_both"],
        "sensitivity": load("sensitivity")["panels"],
        "diag": load("projection"),
        "rotation": load("rotation"),
        "arms": ARMS,
        "public": public["models"],
        "confirm": load("confirm_results"),
        "info": info,
    }


def export(data):
    with (OUT / "results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "domain",
                "architecture",
                "weight",
                "unseen_family",
                "under_24G",
                "arm",
                "mode",
                "AP50_pct",
                "AP75_pct",
                "delta_pp",
                "TP_at_0.5",
                "FP_at_0.5",
                "before_NMS",
                "kept",
            ]
        )
        for s, panel in data["panels"].items():
            for k in ORDER:
                for arm in ARMS:
                    row = panel["models"][k][arm]
                    mode = (
                        "original head outputs"
                        if arm == "base"
                        else "compiled"
                        if arm == "zero"
                        else "replay"
                    )
                    writer.writerow(
                        [
                            s,
                            family(k),
                            k,
                            family(k) != "YOLOv5",
                            data["info"][k]["mac"] <= 24,
                            arm,
                            mode,
                            row["ap50"] * 100,
                            row["ap75"] * 100,
                            row["delta_pp"],
                            row["correct_at_half"],
                            row["false_at_half"],
                            row["proposals"],
                            row["kept"],
                        ]
                    )
    with (OUT / "transfer.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["domain", "fitted_on", "deployed_on", "same_architecture", "delta_AP50_pp"]
        )
        for s, rows in data["rotation"]["deltas"].items():
            for a in ORDER:
                for b in ORDER:
                    w.writerow([s, a, b, family(a) == family(b), rows[b][a]])
    html = (HERE / "view.html").read_text()
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (OUT / "comparison.html").write_text(html.replace("__DATA__", blob))


def report(data):
    panels = data["panels"]
    confirm = data["confirm"]
    rotation = data["rotation"]["aggregate"]
    sensitivity = data["sensitivity"]
    residuals = load("size_error")
    lat = load("timing")["models"]
    a = [
        "# 單一來源的人臉框修正能否跨權重遷移？",
        "",
        "[互動圖表](comparison.html)　[756 筆消融](results.csv)　[1,323 筆來源互換](transfer.csv)　[離線工具](../../output/l4/project-g-transfer.zip)　[重現與方法](../../experiments/l4/README.md)",
        "",
        "**主盲測與後續確認均未通過事先設定的全部標準。** 同一組 15 個係數可編譯到八個系列、21 份指定的模型。未參與擬合的七個家族中，只有 YOLOv7、YOLOv8、YOLO12 在兩個主面板的平均 AP50 均上升。對框尺寸的修正尤其受資料域影響。保留原有部署預設。",
        "",
        "## 預先指定的主要結果",
        "",
        "單一來源為剪枝的 YOLOv5m-face，修正係數使用 1,024 張 WIDER 訓練圖和 1,024 張已退出盲測的 UFDD 圖擬合。所有目標共用同一組參數。來源家族的四個版本排除後，主估計包含 17 組權重、七個架構家族。每個家族內先平均，家族間再等權平均。這一點也適用於以下的次要 AP75 診斷。",
        "",
        "| 留出面板 | 張數 | AP50 差值與 95% 區間 | AP75 差值與 95% 區間 | 進步家族 | ≤24G 子集 AP50 差值 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s, p in panels.items():
        count = sum(p["family"][f]["zero"]["pp"] > 0 for f in p["unseen"])
        a.append(
            f"| {SPLITS[s]} | {p['count']} | {fmt(p['macro']['zero'])} | {fmt(sensitivity[s]['paired_macro_ap75'])} | {count}/7 | {macro(p, 'ap50', light=True):+.3f} |"
        )
    a.extend(
        [
            "",
            "差值均為修正減原版，單位為百分點。主測只包含 UFDD 和 Open Images，兩個單側下界按 0.05/2 校正，且至少四個家族在兩組均需為正。對 4,000 次配對影像重抽，每次在所有模型上共用相同樣本。這些區間只反映抽取測試圖片的不確定性，沒有把模型當作隨機獨立樣本。24G 欄為同樣排除來源家族後的 11 組、六個家族，屬事後分層。",
            "",
            "UFDD 與 Open Images 使用全新圖片，但專案曾用過這兩個資料域。FDDB 從未用於本輪擬合，於看過部分主測結果後額外鎖定。採橢圓的未裁切緊包矩形，不能與官方橢圓 ROC 比較。所有面板都未檢查近似影像、相同人物或第三方完整預訓練資料。[FDDB 排重與轉換](novel/README.md)",
            "",
            "## 12 組消融與控制",
            "",
            "第一欄的原版來自原始輸出，DFL 另外讀取診斷用的距離分布。完整零校準欄對每張圖執行實體折疊 ONNX。其餘十組在固定權重的快取上重放，其中 16 張校準使用每個目標在兩個舊 fit 分割的前八張圖。單域控制只限制修正係數的擬合資料，初始剪枝過程曾使用兩域資料。",
            "",
            "| 方法 | UFDD | Open Images | FDDB |",
            "|---|---:|---:|---:|",
        ]
    )
    for arm, title in ARMS.items():
        a.append(
            "| "
            + title
            + " | "
            + " | ".join(f"{p['macro'][arm]['pp']:+.3f}" for p in panels.values())
            + " |"
        )
    worst = max(
        abs(x["zero"]["replay_gap_pp"])
        for p in panels.values()
        for x in p["models"].values()
    )
    a.extend(
        [
            "",
            f"完整方法的快取重放與實體 ONNX 在所有權重與三個面板的 AP50 最大差為 {worst:.6f} 個百分點。這項比較只驗證重放精度，解碼近似本身的偏差另列於圖表。",
            "",
            "下表對八項因子組合，平均三個因素全部六種加入順序的邊際增益。最後一欄是五個來源重抽樣版本各自重放的跨家族 AP50 差值範圍。這些版本共享預訓練模型，不代表五次從頭訓練。",
            "",
            "| 面板 | 中心位移 | 長寬修正 | 分數調整 | 五個來源重抽樣版本 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for s in panels:
        c = sensitivity[s]["components_pp"]
        seeds = sensitivity[s]["seed_macro_ap50_pp"]
        a.append(
            f"| {SPLITS[s]} | {c['shift']:+.3f} | {c['size']:+.3f} | {c['rank']:+.3f} | {min(seeds):+.3f} ～ {max(seeds):+.3f} |"
        )
    a.extend(
        [
            "",
            "## 為什麼跨資料域會退步",
            "",
            "固定原版 NMS 留下、分數至少 0.5 且與有效真值最佳 IoU 至少 0.4 的配對。每個模型先取中位比例，然後依前述方法平均。比例大於 1 代表標註比偵測框更大。這是有條件的配對診斷，無法獨立區分標註規則、物體尺度和影像分布的影響。",
            "",
            "| 面板 | 標註寬 / 預測寬 | 標註高 / 預測高 | 單改尺寸後寬度比 | 單改尺寸後高度比 | 固定配對 IoU 差值 pp |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for s in panels:
        r = residuals[s]["macro"]
        a.append(
            "| "
            + SPLITS[s]
            + " | "
            + " | ".join(
                f"{x:.3f}"
                for x in [
                    *r["target_over_base_wh"],
                    *r["moved_over_base_wh"],
                    r["mean_iou_delta_pp"],
                ]
            )
            + " |"
        )
    a.extend(
        [
            "",
            "FDDB 的標註範圍在這批配對中較大，但尺寸修正會縮小預測框。21 組權重在這組 FDDB 的 AP50 全部下降。這也說明為何需要分開檢查 AP50 與更嚴格的 AP75。",
            "",
            "## 後續確認，停用尺寸和排序係數",
            "",
            "這個假設來自上面的負面結果。保留已鎖定的中心係數，每個未見家族只取卷積量最小的一個模型，共七組。重新留出 768 張互不相交的影像，兩組直接推論對比原版和中心版，完整方法則從快取重放。這批圖與主測不同，不可把不同表的分數直接相減。",
            "",
            "| 新面板 | 圖片 / 臉 | 相對原版 AP50 與 95% 區間 | 三組校正下界 | 相對完整修正 AP50 | 相對原版 AP75 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for s, r in confirm["panels"].items():
        gap = np.mean(
            [
                (v["shift"]["ap75"] - v["base"]["ap75"]) * 100
                for v in r["models"].values()
            ]
        )
        name = "FDDB" if s == "fddb" else SPLITS[s]
        a.append(
            f"| {name} | {r['count']} / {r['faces']} | {fmt(r['shift_vs_base'])} | {r['shift_vs_base']['lower3']:+.3f} | {fmt(r['shift_vs_full_replay'])} | {gap:+.3f} |"
        )
    a.extend(
        [
            "",
            "只有 UFDD 對原版的校正下界大於零。只移中心能減輕 FDDB 退步，但尚未證明對原版有普遍增益。停用尺寸係數不保證所有非線性解碼器在選框後保留完全相同的實際尺寸。",
            "",
            "## 輪換來源的敏感度分析",
            "",
            "每次只用一個來源模型的輸出擬合，固定相同的 64 張 WIDER 與 64 張 UFDD 訓練圖。每個面板完整重放 21 × 21 個組合。這是主實驗開始後的探索性分析。摘要排除剪枝衍生版，家族外 56 個有向配對等權平均。家族內不同權重與對角線各以權重配對平均。沒有根據此表更換主要模型。",
            "",
            "| 面板 | 跨架構進步方向 | 跨架構平均 | 同家族其他權重 | 原權重自身 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for s in panels:
        r = rotation[s]
        a.append(
            f"| {SPLITS[s]} | {r['positive_pairs']} / {r['n']} | {r['cross_family_pp']:+.3f} | {r['same_family_other_weight_pp']:+.3f} | {r['self_pp']:+.3f} |"
        )
    a.extend(
        [
            "",
            "## 全部權重與公開驗證",
            "",
            "WIDER FACE 公開驗證集 3,226 張，Colab NVIDIA L4，原版、零校準版各單次 640×640 前向，以 1,000 個門檻及官方難度遮罩做本機評分。表中 AP 是零校準版的百分比，括號為相對同一顆 GPU 原版的百分點差。這不是官方隱藏測試成績。最右欄是在 Mac 的 Core ML 測得之兩版中位延遲。",
            "",
            "| 模型 | 卷積 G MAC | Easy | Medium | Hard | UFDD Δ | OI Δ | FDDB Δ | 原版 → 修正 ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for k in ORDER:
        w = data["public"][k]
        info = data["info"][k]
        row = [k, f"{info['mac']:.4f}"] + [
            f"{w['zero'][l] * 100:.3f} ({(w['zero'][l] - w['base'][l]) * 100:+.3f})"
            for l in ["easy", "medium", "hard"]
        ]
        row.extend(
            f"{p['models'][k]['zero']['delta_pp']:+.3f}" for p in panels.values()
        )
        row.append(" → ".join(f"{x:.2f}" for x in info["ms"]))
        a.append("| " + " | ".join(row) + " |")
    eligible = [k for k in ORDER if data["info"][k]["mac"] <= 24]

    def high(keys):
        return max(keys, key=lambda k: data["public"][k]["zero"]["hard"])

    best, free = high(eligible), high(ORDER)
    simultaneous = [
        k
        for k in eligible
        if all(
            data["public"][k]["zero"][l] >= v
            for l, v in [("easy", 0.965), ("medium", 0.955), ("hard", 0.87)]
        )
    ]
    for label, k in [
        ("24G 上限內的最高 Hard", best),
        ("包含大型參照時的最高 Hard", free),
    ]:
        result = data["public"][k]
        delta = (result["zero"]["hard"] - result["base"]["hard"]) * 100
        a.extend(
            [
                "",
                f"{label} 為 {k}，{data['info'][k]['mac']:.4f}G 卷積 MAC，Hard 從 {result['base']['hard'] * 100:.3f}% 變為 {result['zero']['hard'] * 100:.3f}%（{delta:+.3f} 個百分點）。",
            ]
        )
    a.extend(
        [
            "",
            f"24G 上限內同時達到 96.50%、95.50%、87.00% 的模型數量為 {len(simultaneous)} / {len(eligible)}。上一輪 86.573% 使用了針對 YOLOv5m 的特定校正和放寬有效提案門檻的溫度，後端也不同，不能用兩輪的差值當作單一算子消融。",
        ]
    )
    diffs = [l["zero"]["change_pct"] for l in lat.values()]
    a.extend(
        [
            "",
            f"Mac M1 Pro、Core ML ALL 可回退 CPU。每組用同樣 48 張預解碼圖做 AB/BA 交錯，另暖機五張，包含 letterbox、模型推論、解碼與 NMS。21 組模型各自的中位延遲百分比變化的中位數為 {np.median(diffs):+.3f}%，{sum(x > 3 for x in diffs)} 組慢超過 3%。這次計時只驗證完整零校準版。詳細 p95、個別區間見[測速紀錄](timing.json)。",
            "",
            "每個原版和對應修正版具有相同的 ONNX 節點、屬性、張量形狀與 Conv / MatMul 乘加數。14 份模型在 24G 卷積上限內，另外七份僅做遷移研究。判定等算量時逐模型配對，沒有把所有模型視為同算力。y5p 是 yolo5m 的剪枝衍生版。模型來源、控制、失敗條件與數學細節見[方法說明](../../experiments/l4/README.md)。",
            "",
            "## 研究結論",
            "",
            "研究證據支持相同幾何語義可跨多個偵測頭編譯，也支持固定縮框在不同資料域會造成方向相反的風險。尚未證實通用免校準精度增益、跨任務可用性、原理首創性或全面領先。下一個有判別力的實驗是預先固定標註框定義，獨立重標同一批圖片的臉部邊界與完整頭部邊界，再測哪類目標適合尺度修正。這可直接區分標註規則與影像分布兩個解釋。",
            "",
            "[主盲測](blind.json) · [FDDB](extra.json) · [新圖確認](confirm_results.json) · [來源互換](rotation.json) · [五個種子與 AP75](sensitivity.json) · [定位誤差](size_error.json) · [解碼近似](projection.json) · [公開驗證](public.json)",
        ]
    )
    (OUT / "README.md").write_text("\n".join(a) + "\n")


if __name__ == "__main__":
    d = dataset()
    export(d)
    report(d)
