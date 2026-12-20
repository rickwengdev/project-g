# SCRFD 邊距式偵測頭的原位折疊

[編譯器](../../../experiments/l4/distance.py)　[數值驗證](../../../experiments/l4/test_distance.py)　[CPU](cpu.json)　[Core ML](coreml.json)

## 等價條件

原始偵測頭在同一格點預測距離 \((l,t,r,b)\)。令 \(w=l+r\)、\(h=t+b\)，以框寬高為單位的中心偏移為 \(d_x,d_y\)，對數尺度變化為 \(d_w,d_h\)。取 \(u=(\exp(d_w)-1)/2\)、\(v=(\exp(d_h)-1)/2\)，則

\[
l'=l+(u-d_x)w,\quad r'=r+(u+d_x)w,\qquad
t'=t+(v-d_y)h,\quad b'=b+(v+d_y)h .
\]

這是線性映射 \(M\)，與原偵測頭每層的純量縮放可交換。離線寫入 \(W'=MW,\ b'=Mb\) 即可保留原有層數與計算量。關鍵點輸出完全不改動。

分類輸出以 \(q=\operatorname{logit}(0.05)\) 為固定點，將 \(z'=q+(1+\rho)(z-q)\) 直接寫入原分類卷積。在 \(\rho>-1\) 的實數運算下，\(z'>q\) 與 \(z>q\) 等價。浮點運算在臨界位置仍可能改變入選或 NMS 結果。

| 模型 | 原圖輸出數 | 參數共用 | 幾何及分數係數 |
|---|---:|---|---|
| scrfd05、scrfd25、scrfd10 | 9 | 各層獨立 | 依步幅 8、16、32 逐層套用 |
| scrfd34 | 9 | 跨層共用 | 幾何取三層平均，兩錨點採第一及第三層的分數係數 |
| scrfd34plain、scrfd1g、scrfd05plain | 6 | 跨層共用 | 同上，保留原六個輸出 |

七組權重中移除輸出頭後，逐個比較卷積核的原始位元組，21 對模型均無完全相同的卷積核張量。這只能排除直接共用相同卷積核，不能證明訓練資料、種子或初始化獨立。兩個新增模型取自[固定上游版本](https://huggingface.co/RuteNL/SCRFD-face-detection-ONNX/tree/3d9a1b3bc9f8a50635817929118fb9184f5bc30b)。

## 部署核對

每個模型只取 WIDER train 與 UFDD 舊 fit、dev 各自第一張圖，共四張。測試使用固定人工係數，同時涵蓋正負方向、縮放與斜率，無目標資料調參。每個原圖與折疊圖均先在同後端執行，折疊輸出再與原圖的解析變換逐列比較。所有張量形狀與節點一致，還原更動的 4 或 12 個分類及定位張量後，整張圖與原始模型相等。

| 後端 | 原始入選框 | 折疊入選框 | 最大座標誤差，原圖像素 | 最大分數誤差 |
|---|---:|---:|---:|---:|
| CPU | 4,850 | 4,850 | 0.000123 以下 | 2.69 × 10⁻⁷ 以下 |
| Core ML，允許 CPU 回退 | 4,849 | 4,849 | 0.000153 以下 | 4.18 × 10⁻⁷ 以下 |

兩後端在 scrfd05 上相差一個入選框。比較時應保留相同後端。此處只核對算術等價，不使用任何外部面板計分。

```sh
.venv/bin/python -m experiments.l4.distance
.venv/bin/python -m unittest experiments.l4.test_distance
.venv/bin/python -m experiments.l4.test_distance
.venv/bin/python -m experiments.l4.test_distance --coreml
```
