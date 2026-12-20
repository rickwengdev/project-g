"""Generate aggregate-only Markdown and data; never publish features or predictions."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports"
DATA = ROOT / "data/cross"
NAMES = {
    "digits": "手寫數字",
    "speech": "口說數字",
    "activity": "活動辨識",
    "age": "人臉估齡",
    "ford": "FordA",
}
MODES = {
    "cross": "CVRM",
    "equal": "固定各半",
    "self": "同折決策",
    "conv": "逐通道卷積",
    "attention": "完整注意力",
    "none": "無混合",
}
SEEDS = (137, 281, 523)


def results():
    rows = {}
    for task in NAMES:
        rows[task] = {}
        for key in MODES:
            records = []
            for seed in SEEDS:
                file = DATA / f"{task}_{seed}_{key}"
                record = json.loads(file.with_suffix(".json").read_text())
                errors = np.load(file.with_suffix(".npy"))
                assert (record["kind"], record["task"], record["seed"]) == (key, task, seed)
                assert len(errors) == record["test"] and abs(errors.mean() - record["value"]) < 2e-5
                records.append(record)
            values = np.array([r["value"] for r in records])
            rows[task][key] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
                "runs": records,
            }
    (OUT / "cvrm_runs.json").write_text(json.dumps(rows, indent=2) + "\n")
    return rows


def fmt(x, task):
    return f"{x:.3f}" if task == "age" else f"{x * 100:.2f}"


def generate():
    rows = results()
    diag = json.loads((OUT / "cvrm_diagnostics.json").read_text())
    end = diag["ford_end_to_end"]
    trace = diag["transfer"]
    lines = [
        "# CVRM｜五個辨識任務的對照實驗",
        "",
        "**目前不替換 Project G v1.2。** 交叉驗證殘差混合算子是可訓練的研究原型。它能在每筆輸入中選擇近處、遠處或不採用兩者。分折降低了直接自我配對的機會，但預測其他特徵和分辨類別的目標不同。這次動態門控在五項任務都沒有取得最高均值。固定各半在 FordA 最佳，也與卷積並列手寫數字第一。",
        "",
        "[論文與數學推導](跨領域%20辨識%20算子設計.md) · [重跑說明](../experiments/cvrm/README.md) · [90 次訓練原始統計](cvrm_runs.json) · [算子計時與診斷](cvrm_diagnostics.json)",
        "",
        "## 哪一種混合方式較準",
        "",
        "各格為三個種子的平均值 ± 樣本標準差。分類用正確率百分比，越高越好。估齡用平均絕對誤差（歲），越低越好。粗體標示未四捨五入的最佳均值，未作顯著性判定。",
        "",
        "| 任務 | " + " | ".join(MODES.values()) + " |",
        "| --- |" + " ---: |" * len(MODES),
    ]
    for task, label in NAMES.items():
        records = rows[task]
        optimum = (min if task == "age" else max)(a["mean"] for a in records.values())
        values = []
        for r in records.values():
            val = fmt(r["mean"], task) + " ± " + fmt(r["std"], task)
            values.append("**" + val + "**" if abs(r["mean"] - optimum) < 1e-7 else val)
        lines.append(
            "| " + label + (" ↓" if task == "age" else " ↑") + " | " + " | ".join(values) + " |"
        )
    lines.extend(
        [
            "",
            "每次訓練只用訓練資料更新參數，固定最後一輪評分。前四項完成後才加入 FordA 追測，沒有依測試排名選種子。三個種子不能涵蓋資料分割、設備或更換骨幹的變異。",
            "",
            "### 兩個不能混在一起的問題",
            "",
            "1. **路由有沒有用？** 固定各半、同折決策與 CVRM 使用同一組投影、支援位置及參數量，獨立訓練。固定各半始終各取 0.5。同折決策用本折評分後寫回本折，CVRM 用另一折決策。若固定各半更好，交叉驗證的代價在該任務沒有得到回報。",
            "2. **整體架構有沒有領先？** 另比核寬 3 的逐通道卷積加逐點投影、三頭完整 softmax 注意力與無混合。所有組共用兩層卷積前端、相同規格的前饋層和位置池化讀出，訓練後權重各自不同。這些小模型不能代表全部 CNN、Transformer、SSM 或人臉辨識系統。",
            "",
            "| 任務 | 訓練 / 測試 | 位置 | 輪數 | CVRM 參數 | 卷積參數 | 注意力參數 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    shapes = {"digits": "8×8", "age": "8×8", "ford": "500", "speech": "32", "activity": "32"}
    for task, label in NAMES.items():
        c, v, a = [rows[task][k]["runs"][0] for k in ("cross", "conv", "attention")]
        lines.append(
            f"| {label} | {c['train']:,} / {c['test']:,} | {shapes[task]} | {c['epochs']} | {c['parameters']:,} | {v['parameters']:,} | {a['parameters']:,} |"
        )
    lines.extend(
        [
            "",
            "## 長序列的時間成本",
            "",
            f"在 M1 Pro 上，PyTorch {diag['torch']}、FP32、CPU 單執行緒、batch 1。下表為 **微秒** 中位數，6 次暖機後隨機交錯 41 次，包含投影和輸出，不含外部網路。每組 24 通道、3 頭。原生版使用 C++ 雙精度累加，完整注意力使用 PyTorch SDPA，線性注意力用 ELU+1 核，卷積用深度分離卷積。這裡的張量為隨機生成，只驗證時間與數值。",
            "",
            "| 位置 | CVRM 原生 | CVRM PyTorch | 固定各半原生 | 完整注意力 | 線性注意力 | 卷積 | 核心暫存 KiB |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in diag["bench"]:
        times = " | ".join(
            f"{r['time_us'][k]['median']:.1f}"
            for k in (
                "fused",
                "torch_reference",
                "fused_equal",
                "softmax_sdpa",
                "linear_attention",
                "conv",
            )
        )
        lines.append(
            "| " + "×".join(map(str, r["shape"])) + f" | {times} | {r['cpp_scratch_bytes'] / 1024:.1f} |"
        )
    lines.extend(
        [
            "",
            "核心暫存依 C++ 中的工作陣列大小計算，遍歷不同樣本和頭時重用。它不包含輸入、投影、中間張量複製、索引、輸出或框架配置，因此不能當作整個程序的峰值記憶體。原生核心只支援 CPU 推論，訓練沿用 PyTorch 自動微分。",
            "",
            "### 用 FordA 真實訊號檢查整個模型",
            "",
            "固定種子 137、每筆 500 個位置，未降採樣。從測試集抽 128 筆，另用 10 筆暖機。隨機交錯，包含前端、混合、前饋層與分類頭。準確率取上表的三種子均值，時間只測種子 137。",
            "",
            "| 方案 | 正確率 | 中位微秒 | P95 微秒 |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for k, label in MODES.items():
        t = end["time_us"][k]
        lines.append(f"| {label} | {rows['ford'][k]['mean']:.2%} | {t['median']:.1f} | {t['p95']:.1f} |")
    change = end["comparisons"]["cross"]
    lines.extend(
        [
            "",
            f"將同一權重換成原生版後，FordA 測試集 1,320 筆中有 {change['changed']} 筆類別改變。分類輸出最大絕對差為 {change['max_diff']:.3g}。",
            "",
            "## 分折驗證在哪裡失效",
            "",
            "用種子 137、各任務全測試集。每一筆統計單位為一個樣本中的一個區塊、一折及一頭。拒用表示兩權重都為零。惡化表示套到目標折後，特徵預測平方誤差高於零預測。下界為正表示報告中的充分條件能確保改善。分母包含零權重情況，各決策並不獨立。這些都不是分類錯誤率。",
            "",
            "| 任務 | 決策數 | 拒用 | 目標折惡化 | 下界為正 | 原生最大絕對差 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for task, label in NAMES.items():
        d = trace[task]
        n = d["entries"]
        lines.append(
            f"| {label} | {n:,} | {d['abstained'] / n:.2%} | {d['worse'] / n:.2%} | {d['certified'] / n:.2%} | {d['max_native_error']:.3g} |"
        )
    lines.extend(
        [
            "",
            "### 凍結權重再改動路由",
            "",
            "只在推論時改變種子 137 的 CVRM。平移是把各區塊的決策循環移到下一塊，歸零是完全取消此混合更新。這裡沒有重新訓練。",
            "",
            "| 任務 | 原本 | 平移決策 | 固定各半 | 歸零 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for task, label in NAMES.items():
        r = trace[task]["interventions"]
        lines.append(
            "| "
            + label
            + " | "
            + " | ".join(fmt(r[k], task) for k in ("cross", "roll", "equal", "zero"))
            + " |"
        )
    lines.extend(
        [
            "",
            "## 評測邊界",
            "",
            "手寫數字採 sklearn digits 的分層隨機切分，未依書寫者隔離。語音與活動資料用來源的指定切分，語音 MFCC 插值到 32 個位置，活動訊號每四點平均。FordA 用原始訓練、測試檔。人臉採原有 AgeDB 人物切分與清理，僅用凍結網路節點 448 輸出的壓縮特徵做估齡實驗。沒有改動正式辨識、偵測、鏡頭或名單。",
            "",
            "這個設計會看完整輸入，無法直接當成因果串流算子。落地前需要獨立盲測、更多種子、同算力的競爭架構及相同資料的多解析度評估。是否值得用驗證門控，應先看固定各半與更便宜的卷積基準。",
            "",
        ]
    )
    (OUT / "CVRM.md").write_text("\n".join(lines))


if __name__ == "__main__":
    generate()
