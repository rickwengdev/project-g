# 路線 C ｜以邊界機率分布校準 YOLO11s-face

本輪在既有開發樣本上選出 **YOLO11s 加上逐區間偏置**，在 UFDD 的增益較大。WIDER 的差值信賴區間跨過零。結果僅適合選模，無法證明超越主流系統。

## 直接驗證

同一臺機器使用 ONNX Runtime 的 Core ML 執行提供者，可回退 CPU。輸入為單張 RGB 640 × 640，保留長寬比，補邊 114，像素除以 255。兩個模型使用相同單骨幹、一次前向、分數大於 0.05、NMS IoU 0.4、候選上限 5,000 和輸出上限 750。沒有鏡像、裁切或集成。

| 開發資料，各 512 張 | 原權重 AP50 | 校準 AP50 | 差值，百分點 | 配對 95% 區間，百分點 |
|---|---:|---:|---:|---:|
| WIDER train 的 dev 子集 | 77.267% | 77.378% | +0.111 | [−0.270, +0.553] |
| UFDD 既有 dev 子集 | 76.069% | 76.847% | +0.778 | [+0.242, +1.482] |

資料取自專案既有 fit 和 dev 各兩組，各域各分割以種子 7189 取 512 張。沒有使用 WIDER val 或新增外部測試集。AP50 使用所有有效框與 1,000 個閾值。高度遮罩只供診斷，不能當官方 Easy、Medium、Hard。重抽樣以影像為單位，配對 2,000 次，未校正選模偏差。直接執行原始及凍結 ONNX 的四種開發指標均與離線重放相符。見 [verified.json](verified.json) 和 [paired_dev.json](paired_dev.json)。

## 設計和消融

YOLO 的四條邊各以 16 個區間表示和錨點的距離。在分布 p 下，預期距離 μ 對第 i 個 logit 的導數為 pᵢ(i−μ)。用這組導數擬合預測和註記之間的有向邊界誤差，讓相同的偏置對不同分布產生不同位移。以原始 NMS 後結果與標註最佳 IoU 大於 0.35 的有效框作訓練樣本，依尺寸、置信度、擁擠程度及 IoU 加權，兩個來源各自正規化。每層每邊進行四次穩健加權嶺迴歸。

- slope 只學線性斜率，每邊的一階位移和距離變異數成比例。
- bins 學每個區間的偏置。入選版本只改動三個既有回歸層的偏置，共 192 個值，分類分支保持原樣。
- conditional 將斜率表示成四條邊中心化 logits 的仿射函數，可以一併折入回歸權重。
- half 將上述修正量縮小一半。

以兩個 dev 的整體 AP50 等權平均選模，任一資料集相較各自原始權重退步逾 0.1 個百分點即淘汰。下表均為開發集重放，單位為百分比。[完整結果](frozen.json) 包括各高度遮罩的診斷值。

| 候選 | WIDER | UFDD | 平均 |
|---|---:|---:|---:|
| yolo11s_stock | 77.267 | 76.069 | 76.668 |
| yolo11s_slope | 76.594 | 76.636 | 76.615 |
| yolo11s_slope_half | 77.501 | 76.430 | 76.965 |
| **yolo11s_bins** | **77.378** | **76.847** | **77.113** |
| yolo11s_bins_half | 77.462 | 76.506 | 76.984 |
| yolo11s_conditional | 77.069 | 76.807 | 76.938 |
| yolo11s_conditional_half | 77.544 | 76.503 | 77.023 |
| yolo12s_stock | 77.426 | 74.369 | 75.898 |
| yolo12s_slope | 75.741 | 75.495 | 75.618 |
| yolo12s_slope_half | 77.446 | 74.638 | 76.042 |
| yolo12s_bins | 77.235 | 75.429 | 76.332 |
| yolo12s_bins_half | 77.591 | 75.131 | 76.361 |
| yolo12s_conditional | 76.426 | 75.802 | 76.114 |
| yolo12s_conditional_half | 77.517 | 74.769 | 76.143 |

## 預算、來源與重現

用拋棄式探針圖取得每個 Conv 和 MatMul 的實際輸出尺寸，乘加次數不計激活、softmax、資料移動、縮放和 NMS。模型來源為 Mobilint 的固定版本 [YOLO11s-face](https://huggingface.co/mobilint/YOLO11s-face/tree/54bf8091c878b9e56c3c88bca8c7af9ae0ae1095) 和 [YOLO12s-face](https://huggingface.co/mobilint/YOLO12s-face/tree/07438ef88052879caf9f454666825cae3524c7c7)。兩張模型卡均標示 GPL-3.0 並指向 [akanametov/yolo-face](https://github.com/akanametov/yolo-face)。本輪只載入經 SHA-256 驗證的 ONNX，未使用模型卡上的 MXQ 指標。

| 模型 | 卷積 MAC | 注意力 MatMul MAC | 兩者合計 |
|---|---:|---:|---:|
| [YOLO11s](yolo11s.json) 與凍結版本 | 10,648,499,200 | 61,440,000 | 10,709,939,200 |
| [YOLO12s](yolo12s.json) | 10,602,931,200 | 983,040,000 | 11,585,971,200 |

[交錯量測](timing.json) 在 WIDER dev 暖機 16 張，之後 128 張交替 AB 與 BA，含補邊、推論、解碼和 NMS，不含檔案解碼。原權重與校準版中位延遲分別為 20.63 和 23.33 ms，配對差中位數 +2.80 ms。當時有其他工作同時執行。雖然圖與乘加次數相同，這次未觀察到延遲改善。

快速重建使用 [192 個修正值](correction.json)，不需要重新擬合或讀取資料集。已驗證重建的模型與凍結檔 SHA-256 一致。

```sh
.venv/bin/python -B -m experiments.budget.other.restore
.venv/bin/python -B -m unittest experiments.budget.other.test_fit
```

```python
from experiments.budget.other.detector import Detector
detect = Detector(coreml=True)
rows = detect(image_bgr)  # Nx15，左上角 x、y、寬、高，十個保留零值，分數
```

從既有資料集完整重現本輪可在獨立工作目錄執行下列命令。重跑擬合會寫入本路線的模型及報表。

```sh
.venv/bin/python -B -m experiments.budget.other.capture yolo11s yolo12s --coreml --n 512
.venv/bin/python -B -m experiments.budget.other.fit
.venv/bin/python -B -m experiments.budget.other.verify --coreml
.venv/bin/python -B -m experiments.budget.other.paired
.venv/bin/python -B -m experiments.budget.other.timing --coreml
```
