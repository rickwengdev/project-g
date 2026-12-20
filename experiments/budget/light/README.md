# SCRFD-10G 小臉幾何與排序實驗

`data/budget/light/candidate.onnx` 保留原有九個輸出、58 個 Conv、158 個節點。單張 640 × 640 一次前向共 13,340,684,800 卷積 MAC。五點關鍵點、步幅 16 和 32 的輸出頭、步幅 8 的第二個錨點均原樣保留。演算法在訓練時使用額外特徵，部署只修改步幅 8 第一個錨點的分類和定位卷積權重與偏差。

```python
from pathlib import Path
from experiments.frontier.collect import Detector

model = Detector("scrfd10", 640, True, file=Path("data/budget/light/candidate.onnx"))
pred = model(image_bgr)[:, [0, 1, 2, 3, 14]]
```

## 設定與機制

- 使用 `experiments.frontier.assets.SPEC["scrfd10"]` 的帶五點版本。快取只取 `experiments.robust.data.sources` 的 WIDER train 1,024 張 fit 與 1,024 張 dev、UFDD 1,024 張 fit 與 628 張 dev。兩個 dev 分組已用來選擇模型，不能用來證明泛化。
- 在 fit 的步幅 8 第一個錨點，保留經 NMS 且最大 IoU 大於 0.38 的有效配對。WIDER 7,039 個配對的水平中心修正中位數為框寬的 −2.43%，UFDD 1,103 個配對為 +4.32%。相關性可能來自標註或資料分布，沒有分離這兩種原因。
- 幾何模型由局部兩個錨點的分數、邊緣距離及關鍵點預測中心殘差。相對兩邊等量反向移動以保持寬高。訓練用四次穩健加權回歸，對 IoU 接近 0.5 的樣本增加權重。由 WIDER 單域和兩域合併的回歸係數按 1 比 3 混合，只在第一個小錨點使用。
- 排序模型從原有 80 通道 3 × 3 卷積提取中心、四鄰域、水平差與垂直差四個正交方向。先消除可由原始 logit 和截距預測的部分，再按來源及原始 logit 分組，擬合 NMS 後第一個有效命中相對該組均值的殘差。最終正規化殘差乘以 0.05，併入原分類卷積。
- 探索階段以 WIDER 三個高度門檻的平均增益與 10 像素門檻增益各乘 0.5，再加 UFDD 全體增益的 0.25 倍。另扣除 UFDD 全體和 WIDER 最差高度分組的負增益幅度。這是工程選型準則，沒有把反覆搜尋的 dev 增益當成統計顯著性。改動 logit 常數偏差的額外試驗保留於 `diagnostics.json`。

## 開發集消融

以下為相對原模型的 AP50 百分點變化。WIDER 三欄只按原圖中標註框的高度分組，不能等同官方難度。使用 `experiments.direction.metrics.external_sample` 的 1,000 個門檻。

| 條件 | WIDER ≥50 | WIDER ≥25 | WIDER ≥10 | UFDD 全體 |
| --- | ---: | ---: | ---: | ---: |
| 僅幾何 | +0.023 | +0.045 | +0.432 | +0.556 |
| 僅排序 | +0.008 | −0.052 | +0.086 | +0.268 |
| 幾何與排序，部署模型 | +0.031 | +0.019 | +0.554 | +0.757 |

單項消融使用相同已擬合係數，停用另一項。排序訓練的配對來自幾何修正後的框。篩選與單項消融使用任一原始分數大於 0.025 的稀疏位置。凍結後在 1,652 張 dev 圖上透過原生 Detector 重跑每張 16,800 個候選，與稀疏估計的最大差異為 0.000255 個百分點。分數和距離的 CPU、Core ML 數值驗收各用兩個 dev 分組的前四張圖。

## 重現

需已備原始 SCRFD-10G、前一輪 `experiments.single.cache` 的 WIDER fit/dev 快取與 `experiments.robust.data.sources` 的影像和標註。此輪執行環境使用 Core ML，所有步驟均在專案根目錄執行。

```sh
set -e
for module in cache train geometry trace rank select diagnose export verify check
do
  .venv/bin/python -m "experiments.budget.light.$module"
done
```

輸出位於 `reports/budget/light/`。選型表在 `geometry.json` 和 `rank.json`，凍結摘要及全量複驗在 `lock.json` 和 `deployed.json`。重現腳本若遇到同名、不同位元的已凍結模型會停止。可用 `.venv/bin/python -m experiments.budget.light.check` 單獨檢查模型雜湊、圖結構、保留錨點和寬高守恆。
