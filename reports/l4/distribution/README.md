# 六組 DFL 權重的零校準編譯驗證

[算子](../../../experiments/l4/distribution.py)　[驗證程式](../../../experiments/l4/test_distribution.py)　[來源及雜湊](sources.json)　[排除紀錄](excluded.json)　[CPU](cpu.json)　[Core ML](coreml.json)

YOLOv8n、YOLO11n/s/m、YOLO12s/m 的原始模型都保留一個骨幹、一次 640×640 前向和原有輸出。六組模型的四維浮點權重串接雜湊均不同，無法據此保證訓練資料與訓練歷史彼此獨立。YOLOv8m 的公開模型固定為 960×960，ONNX Runtime 拒絕 640×640 輸入，故排除。YOLOv8n 的五點輸出未參與計分。

## 通用規則與可折疊近似

固定每個步幅的水平、垂直相對位移 `dx, dy`、對數寬高增量 `dw, dh`、分數斜率增量 `rho`。每邊的預測距離是 16 個 bin 的 softmax 加權平均。令 bin 編號為 k，期望距離為 d。加上小幅偏置 h(k) 時，距離的一階變化量為 Cov(k, h(k))，當偏置在主要機率區域接近線性，約等於 Var(k) × h′(d)。

以預先設定的參考方差 `v(d)=1/2+d²/16`，令曲線導數為 `d/v(d)`，積分得到 `8 log(1+k²/8)`。減去曲線在 16 個 bin 上的平均值，再依左右兩邊分別乘以 `exp(dw)−1−2dx` 和 `exp(dw)−1+2dx`，上下同理。結果直接加進三層共 192 個邊距偏置。參考方差為解析近似的假設，沒有以目標權重或資料估計。

當錨點偏離框中心或實際方差偏離參考值時，達成的位移及尺度會有誤差。分數則可精確做仿射合併。令 `c=logit(0.05)`，將分類卷積 `W,b` 改為 `(1+rho)W, (1+rho)b−rho×c`。只要斜率為正，實數運算下的 0.05 分界不變，浮點近界情況還需比較實際提案量。

## 驗證結果與限制

驗證只用過去 WIDER train fit 前兩張和 UFDD dev 第一張。採用獨立的非零數值壓力測試參數，部分分數斜率超出主實驗的搜尋範圍，沒有用於調參或 AP 評測。每個模型各跑一次原圖、收集診斷快取的圖和編譯後的部署圖。診斷圖多匯出 3 處回歸 logits。部署圖完全沿用原節點、運算屬性、輸出、張量形狀和資料類型，僅有 3 個回歸偏置、3 個分類權重和 3 個分類偏置張量變動。將這 9 個張量換回原值後，整個 ONNX protobuf 與原始模型相同。

| 後端 | 原圖與診斷圖候選最大差 | 部署與回放候選框最大差，像素 | 分數最大差 |
|---|---:|---:|---:|
| CPU | 0 | 0.00018311 | 1.252×10⁻⁶ |
| Core ML，允許 CPU 回退 | 0 | 0.00018311 | 1.073×10⁻⁶ |

數值吻合只驗證 DFL 偏置編譯與回放一致。六組的水平位移中位絕對殘差為框寬的約 1.26% 至 1.28%，不可假定各架構實現了相同幅度的位移。這批樣本的 stride 32 提案只占極少數，請勿將此誤差視為全資料保證。跨權重比較仍以獨立評測為準。

## 重現

從專案根目錄執行。本機已釘選的 YOLOv8n、YOLO11s/m、YOLO12s 需先備妥，[來源清單](sources.json) 提供各原檔的 URL 和 SHA-256。新增的 YOLO11n、YOLO12m 若不存在，驗證腳本會自動下載並核對雜湊。

```sh
.venv/bin/python -m unittest experiments.l4.test_distribution
.venv/bin/python -m experiments.l4.test_distribution --audit
.venv/bin/python -m experiments.l4.test_distribution --audit --coreml
```
