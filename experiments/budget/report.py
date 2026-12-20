"""Produce the offline comparison and a self-contained Chinese evidence table."""

import json

from .run import ARMS, HERE, OUT, SPLITS
from .study import verify

NAMES = {
    "yolo": "A · YOLOv5m 修正版",
    "light": "B · SCRFD-10G 修正版",
    "other": "C · YOLO11s 修正版",
    "compact": "D · SCRFD 蒸餾版",
    "yolo5m": "YOLOv5m-face",
    "yolo11m": "YOLO11m-face",
    "scrfd10": "SCRFD-10G",
    "yolo11s": "YOLO11s-face",
    "motion": "SCRFD 原教師",
    "pruned": "A 僅剪枝",
    "geometry": "A 剪枝＋幾何",
    "temperature": "A 剪枝＋溫度",
}


def load(name):
    return json.loads((OUT / f"{name}.json").read_text())


def generate():
    cost = verify()["cost"]
    data = {k: load(k) for k in [*SPLITS, "timing", "decision"]}
    data.update(names=NAMES, cost=cost, mech=load("mechanism"))
    html = (
        (HERE / "view.html")
        .read_text()
        .replace(
            "__PAYLOAD__",
            json.dumps(
                data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ),
        )
    )
    (OUT / "comparison.html").write_text(html)

    def ap(k, s="wider", level="overall"):
        return 100 * data[s]["results"][k]["ap"][level]

    def line(k):
        return " | ".join(f"{ap(k, s, l):.3f}" for s, l in points)

    def interval(v):
        lo, hi = v["ci95_pp"]
        return f"{v['pp']:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    def ms(k, backend="coreml"):
        a = data["timing"][backend]["ms"][k]
        return f"{a['p50_ms']:.2f} / {a['p95_ms']:.2f}"

    points = [("wider", k) for k in ("easy", "medium", "hard")] + [
        ("ufdd", "overall"),
        ("oi", "overall"),
    ]
    lines = [
        "# 24G 單骨幹人臉偵測實驗",
        "",
        "[互動比較](comparison.html)　[事前規則](../../experiments/budget/protocol.json)　[鎖定紀錄](freeze.json)　[逐項判定](decision.json)　[執行與重建](../../experiments/budget/README.md)",
        "",
        f"**{sum(r['passes'] for r in data['decision'].values())} / 4 條路線通過全部條件。** A 是四個候選中 WIDER Hard 最高的一組。相較原版 YOLOv5m-face，三個難度均有正向增益。對 YOLO11m-face，Hard 較高，Easy 和 Medium 較低。外部兩組相對原版的配對區間都跨零。",
        "",
        "## 同一輸入尺寸下的結果",
        "",
        "AP50 以百分比表示，卷積量單位為十億次乘加，延遲單位為毫秒。所有方法保留一個骨幹、一次 640×640 前向。24G 是上限。不同骨幹的算量仍有差距，嚴格等算量的算子比較見下一節。",
        "",
        "| 模型 | 卷積 G | Easy | Medium | Hard | UFDD | Open Images | Core ML p50 / p95 | CPU p50 / p95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in list(NAMES)[:9]:
        lines.append(
            f"| {NAMES[k]} | {cost[k]['conv_mac'] / 1e9:.4f} | {line(k)} | {ms(k)} | {ms(k, 'cpu')} |"
        )
    lines.extend(
        [
            "",
            "WIDER 使用公開驗證集 3,226 張。UFDD 留出 512 張，其中 281 張無標註臉。Open Images V5 驗證集另留 256 張有人臉與 256 張人工驗證無人臉的影像。兩組按既有面板 ID 與影像檔案雜湊排重，無法排除相似照、相同人物或第三方全部預訓練資料。兩組都使用本地整體 AP50，不套用 WIDER 難度。",
            "",
            "C、YOLO11s 與 YOLO11m 各有 0.06144G 的 MatMul。A 與原版 YOLOv5m 的卷積量相差約 0.424%。表中 YOLOv5m、YOLO11m 和原教師超過本輪預算，保留為外部對手與參照。",
            "",
            "## 直接拆分幾何與分數溫度",
            "",
            "下表四個 ONNX 都有 88 個卷積，23,999,385,600 卷積 MAC。以相同圖結構做 2 × 2 消融，幾何修正改動中心與長寬，溫度只將物件分數的 logit 乘 0.7。所有組別分別完整推論。",
            "",
            "| 方法 | Easy | Medium | Hard | UFDD | Open Images | Hard 最高召回 % | 每圖最終框數 | Core ML p50 / p95 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    mech = data["mech"]["wider"]
    for k in ["pruned", "geometry", "temperature", "yolo"]:
        r = mech["raw"][k]
        lines.append(
            f"| {NAMES[k]} | {line(k)} | {r['stats']['hard']['max_recall'] * 100:.3f} | {r['n'] / 3226:.2f} | {ms(k)} |"
        )
    g = data["wider"]["comparisons"]["geometry"]["pruned"]["hard"]
    h = data["wider"]["comparisons"]["yolo"]["temperature"]["hard"]
    matched = mech["common"]["yolo"]
    lines.extend(
        [
            "",
            f"固定原分數，加入幾何後的 Hard 差值為 **{interval(g)}** 個百分點。固定溫度縮放，加幾何後為 **{interval(h)}** 個百分點。這兩項對照把分數門檻帶來的候選數差異與框定位分開。區間為單項 95% 配對重抽結果。",
            "",
            f"幾何修正的跨域效果較弱。固定原分數時，UFDD 差值為 {interval(data['ufdd']['comparisons']['geometry']['pruned']['overall'])}，Open Images 為 {interval(data['oi']['comparisons']['geometry']['pruned']['overall'])} 個百分點。兩個區間均跨零。UFDD 的最高點估計來自只改溫度的版本，這項消融沒有參與換模。後續應先驗證定位偏移是否隨標註慣例、遮擋或臉部尺寸改變。",
            "",
            f"把幾何版與完整 A 版限制到 {matched['same_boxes']:,} 個完全相同座標的最終框，涵蓋幾何版的 {100 * matched['fraction_of_parent']:.3f}%。按所有不同分數計算 Hard AP，溫度帶來 {matched['exact_delta_pp']['hard']:+.5f} 個百分點。這是事後機制檢查，不能消除 NMS 已改選框的影響。另見[固定 NMS 前候選的開發集實驗](yolo/fixed_proposals.json)。",
            "",
            "A 在 Hard 的 31,958 個標註目標中，最低評測門檻下漏掉 3,181 個，原版漏掉 3,693 個。按 0.5 顯示門檻的實用結果另列在下方。最低門檻下找回更多目標，並不保證預設門檻的偵測數或精度同時上升。",
            "",
            "## A 與兩個主要對手的差距",
            "",
            "數值為 A 減對照的 AP 百分點及單項 95% 配對區間。WIDER 按 61 個事件類別重抽，外部面板按影像重抽，各 4,000 次。兩個外部面板、四組候選和兩組對手，共 16 個單側比較，以 0.05 / 16 分位數計算同時下界。WIDER 的通過條件採三個絕對門檻 96.50、95.50、87.00。",
            "",
            "| 面板 | 對 YOLOv5m | 校正下界 | 對 YOLO11m | 校正下界 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for (s, l), label in zip(
        points, ["Easy", "Medium", "Hard", "UFDD", "Open Images"], strict=True
    ):
        cells = []
        for rival in ["yolo5m", "yolo11m"]:
            c = data[s]["comparisons"]["yolo"][rival][l]
            cells.extend(
                [interval(c), f"{c['lower16_pp']:+.3f}" if s != "wider" else "—"]
            )
        lines.append("| " + label + " | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "## 固定 0.5 顯示門檻",
            "",
            "| 模型 | Hard 命中 / 誤報 | UFDD 命中 / 誤報 | UFDD 空圖誤報張數 | Open Images 命中 / 誤報 | Open Images 空圖誤報張數 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for k in [*ARMS, "yolo5m", "yolo11m", "motion"]:
        cells = []
        for s in ["wider", "ufdd", "oi"]:
            r = data[s]["results"][k]["display"]
            cells.append(f"{r['correct_at_half']:,} / {r['false_at_half']:,}")
            if s != "wider":
                cells.append(
                    f"{r['empty_images_with_fp_at_half']} / {data[s]['empty']}"
                )
        lines.append("| " + NAMES[k] + " | " + " | ".join(cells) + " |")
    lat = data["timing"]["coreml"]["ms"]["yolo"]
    lines.extend(
        [
            "",
            f"Apple M1 Pro，ONNX Runtime {data['timing']['ort']}。Core ML ALL 允許 CPU 回退，96 張預解碼圖片、8 張暖機、兩輪反序交錯。單執行緒 CPU 為 24 張、3 張暖機、單輪，僅作部署參考。延遲從輸入已解碼的照片至輸出偵測框，包含前後處理，未計相機、畫面更新、身分辨識或估齡。A 的 Core ML 中位延遲相對原版變動 {lat['change_pct']:+.2f}%，配對 95% 區間 [{lat['ci95_pct'][0]:+.2f}, {lat['ci95_pct'][1]:+.2f}]%。",
            "",
            "## 研究判讀",
            "",
            "- A 的可驗證貢獻是把同格多錨點的方向與尺度修正寫入既有卷積。分數溫度同時改變有效提案門檻。不能把完整 AP 差值都歸因於排序或自研算子。見 [A 的開發消融](yolo/README.md)。",
            "- B 在 Hard 進步，兩個外部面板均回落。C 在 UFDD 進步，Open Images 略降。[B 的消融](../../experiments/budget/light/README.md)和 [C 的消融](other/README.md)都使用開發集選模。",
            "- D 保留所有 43 個瓶頸的空間取樣、縮窄兩個內層，再以兩域共 2,048 張訓練影像蒸餾 512 步。教師到學生卷積量下降 46.92%，Hard 下降 6.354 個百分點。開發集特徵與輸出誤差下降沒有恢復原教師精度。單次短訓不能分離容量損失和欠訓練。",
            "- 後續[品質閘探索](gate/README.md)只使用開發集。固定 NMS 後的框再排序，UFDD 反而略退，未納入盲測。下次應從相同提案預算出發，對同一真值周圍的框做成對排序訓練，限制背景誤報，並預留新的資料。兩個已公開分數的面板都應退出選模後的確認測試。",
            "",
            "計算量調配與結構化剪枝已有先例，可對照 [SCRFD](https://arxiv.org/abs/2105.04714)、[ThiNet](https://arxiv.org/abs/1707.06342) 和 [通道剪枝與最小平方重建](https://arxiv.org/abs/1707.06168)。這一輪沒有提交 [WIDER 官方測試](https://shuoyang1213.me/WIDERFACE/index.html)，沒有證明全面 SOTA，也未驗證方法首創。論文若聚焦幾何修正，需要跨骨幹一致收益、獨立重訓和未使用過的確認集。",
            "",
            "[WIDER](wider.json)　[UFDD](ufdd.json)　[Open Images](oi.json)　[機制](mechanism.json)　[延遲](timing.json)　[Colab](compact.json)",
        ]
    )
    (OUT / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    generate()
