# YOLOv5-face 與 YOLOv7-face 的無校準權重轉換

[編譯器](../../../experiments/l4/anchors.py)　[單元測試與核對](../../../experiments/l4/test_anchors.py)　[CPU 數值紀錄與來源 SHA-256](cpu.json)　[理想幾何與局部近似偏差](projection.json)

每張影像只做一次 640×640 前向。轉換只讀原權重、分層修正係數與公開模型定義。推論時仍用原始解碼與 NMS。快取重放只用來做離線消融。

| 代號 | 來源 | 原圖與折疊圖的卷積 G MAC | 修改張量數 | 測試候選框數 |
|---|---|---:|---:|---:|
| y5n | [YOLOv5n-face](https://huggingface.co/mobilint/YOLOv5n-face/tree/6c66b28af296a64f582a094f5cc3765ddf4830e1) | 2.770522 | 6 | 189 |
| y5s | [YOLOv5s-face](https://huggingface.co/mobilint/YOLOv5s-face/tree/3ababecb6e3e63b636062b2fd6da7334382d8fa9) | 7.622541 | 6 | 163 |
| yolo5m | [YOLOv5m-face](https://huggingface.co/mobilint/YOLOv5m-face/tree/8597d3360f935fb06c6a8b9cf19a5a14d3294396) | 24.101568 | 6 | 191 |
| y5p | [yolo5m 的既有剪枝版](../../budget/yolo/README.md) | 23.999386 | 6 | 191 |
| y7s | [YOLOv7s-face](https://huggingface.co/mobilint/YOLOv7s-face/tree/ed43b16959f7ad1ba5fc595b248ed56eb2902309) | 8.264591 | 12 | 128 |
| y7 | [YOLOv7-face](https://huggingface.co/mobilint/YOLOv7-face/tree/4b1d7bb5ef5922786ae875fce06f58ca93b41aa5) | 51.714562 | 12 | 170 |

上述六份模型只有五個公開來源。y5p 與 yolo5m 為同一訓練來源。跨架構分析應排除整個 YOLOv5 家族。原始 yolo5m 及 y7 超過 24G，僅供同權重改動前後的研究對照。

## 如何將幾何規則寫進權重

單軸解碼為 $c=s(2σ(z_c)-1/2+i)$ 和 $w=a(2σ(z_w))^2$，其中 $s$ 為步幅，$a$ 為錨框邊長，$i$ 為格點索引。希望得到 $c'=c+dw$、$w'=w\exp(h)$，這裡 $d$ 是相對中心位移，$h$ 是對數尺度增量。

令 $q=ad/s$、$f=\exp(h/2)$。將解碼、理想框位移、反解碼組成的函數在兩個原始 logit 都為 0 的位置取一階展開，得到下列仿射式。

$$
z'_c \simeq \log\frac{1+q}{1-q}+\frac{z_c+2qz_w}{1-q^2},\qquad
z'_w \simeq \log\frac{f}{2-f}+\frac{z_w}{2-f}.
$$

在 $|q|<1$ 和 $0<f<2$ 內，這個近似的函數值與導數在展開點都與理想式相等。水平與垂直軸分別計算。實作以各模型公開的 [YOLOv5 錨點](https://github.com/mobilint/mblt-model-arxiv/blob/5cc9c55c4085e53d954c54afca84b1cc6be6f9ba/models/face_detection/YOLOv5m_face/model_contract.json)和 [YOLOv7 錨點](https://github.com/mobilint/mblt-model-arxiv/blob/5cc9c55c4085e53d954c54afca84b1cc6be6f9ba/models/face_detection/YOLOv7s_face/model_contract.json)作為常數。

物件分數的 logit 以 $\operatorname{logit}(0.05)$ 為固定點作斜率變換。最終分數仍是物件機率乘上類別機率。斜率在 0 與 1 之間時，原先未達門檻的最終分數無法越過門檻，原有候選仍可能被移除。NMS 可能因此改選框。

[YOLOv7 的匯出器](https://github.com/mobilint/mblt-model-arxiv/blob/5cc9c55c4085e53d954c54afca84b1cc6be6f9ba/models/face_detection/YOLOv7s_face/exporter.py)在 18 欄及 45 欄兩支輸出串接後，依 21 欄一組取出每組前 6 欄。第一個錨框位於 m 卷積，另外兩個落在 m_kpt 卷積。對於卷積後原本有逐通道乘數 $D$ 的分支，將 $Az+b$ 寫成 $D^{-1}AD$ 乘上原卷積，偏移項為 $D^{-1}b$。保留選擇卷積、原始張量形狀與所有節點。

## 兩類誤差

1. **數值折疊誤差**。測試參數為固定的非零探針，見 cpu.json。每個模型各用舊 WIDER train 開發組和 UFDD 開發組的第一張影像。直接編譯和快取重放共 1,032 個通過分數門檻的框，三個尺度均有涵蓋。所有模型的框數均相同，最大座標或邊長偏差 0.000214 像素，最大分數偏差 0.00000120。全零參數重建與來源檔案的 SHA-256 相同。這些測試只驗證數值及結構。
2. **幾何近似誤差**。對已訓練的來源規則，僅用 y5p 原始 fit 快取、固定原始提案 ID 比較實際轉換和理想位移，未做二次擬合。步幅 16 的垂直目標位移為框高的 +2.137%。WIDER fit 上垂直位移絕對誤差的中位數為框高的 1.048%，95 分位為 2.418%。因此，將仿射修正精確折入卷積，仍不能保證所有框都符合預期的非線性幾何轉換。

## 重現

需要專案已存在的 YOLOv5m 原版、剪枝版、先前兩個來源 fit 快取和訓練規則。第一行只下載其餘四份缺少的公開 ONNX 並驗證雜湊。

```sh
.venv/bin/python -m experiments.l4.anchors
.venv/bin/python -m unittest experiments.l4.test_anchors
.venv/bin/python -m experiments.l4.test_anchors --audit cpu
.venv/bin/python -m experiments.l4.test_anchors --audit projection
```
