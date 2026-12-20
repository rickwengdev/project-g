# 路線 A 的 24G 人臉偵測實驗

已鎖定 `half_geometry_temperature_1`。模型沿用 YOLOv5m-face 的單骨幹、640×640 輸入、一次前向與原始解碼。靜態形狀推導與 ONNX Runtime 實際張量形狀均得出 **23,999,385,600 個卷積 MAC**。這個數字不含啟用函數、縮放、解碼與 NMS。額外候選框會增加後處理工作，僅憑卷積預算無法推論實測延遲。

## 開發集結論

表中為全體有效框 AP50 百分比。WIDER 取自訓練集既有 dev 的 1,024 張，UFDD 取自既有 dev 的 628 張。兩組都參與選擇，無法作為獨立盲測或官方 Easy、Medium、Hard 的證據。

| 方法 | WIDER dev | UFDD dev | UFDD 空圖誤報張數，閾值 0.5 |
|---|---:|---:|---:|
| 原始模型 | 81.3746 | 79.5375 | 19 / 334 |
| 合併與剪枝 | 81.3746 | 79.5363 | 19 / 334 |
| 再加半強度幾何修正，回放 | 82.0033 | 79.9193 | 19 / 334 |
| 只加溫度縮放，回放 | 81.6733 | 80.1583 | 19 / 334 |
| 幾何與溫度合併，最終 ONNX | **82.3510** | **80.5023** | **19 / 334** |

原版、剪枝版和最終 ONNX 都已用 ONNX Runtime Core ML 加 CPU fallback 完成兩個開發集的完整推論。[部署測量](deployed.json) 記錄各個高度代理指標與候選框量。[全部消融](selection.json) 保留 28 組開發設定，包含失敗結果。

第一輪比較 16 組設定。自由截距的排序修正提高 AP，但使 UFDD 空圖誤報從 19 張增加至 27、36、54 張。因此第二輪額外比較 12 組零截距與單純溫度縮放設定。兩輪採用同一選擇準則，分別限制 WIDER 整體、三個高度代理與 UFDD 整體相對剪枝版的下降在 0.02 個百分點內，並要求 UFDD 空圖誤報張數不增加。通過後，以 50% WIDER 四指標平均增量、35% UFDD 整體增量、15% 最差一項增量排序。

### 哪部分真的有效

[固定 NMS 前候選框 ID 的消融](fixed_proposals.json) 在選擇結束後執行。相對剪枝版，幾何修正本身在 WIDER、UFDD 分別提高 **0.6287、0.3830 個百分點**。固定候選集合時，純溫度縮放僅提高 0.0002、0.0041 個百分點。這個變化包含評估分箱與物件分數乘上類別分數後的次序差異。

所有錨點的物件 logit 都乘上 0.7。雖然仍用相同的 0.05 分數門檻，它讓更多原先低分的框進入候選集合。WIDER 的 NMS 前候選總數由 213,157 增至 279,714，UFDD 由 29,503 增至 43,589。現有結果支持幾何修正與提案覆蓋率帶來增益，尚不足以主張置信度排序更好。比較其他檢測器時，應另列同提案預算及端到端延遲的結果。

## 運算與權重

1. 三個 1×1 選擇卷積各取 48 欄中的 18 欄。代數合併進相鄰偵測卷積，移除 30 個最終未輸出的地標通道，節省 71,769,600 MAC。
2. 僅在 P5 最後一個 3×3 瓶頸移除 18 個通道，連帶縮減其下游 1×1 混合卷積。每個通道節省 `(384 × 9 + 768) × 20 × 20` MAC，合計 30,412,800 MAC。
3. 從兩個 fit 面板各取 96 張估計加權二階矩。對每張圖最高分的八個 P5 格子估計 SiLU 與偵測頭的聯合 Jacobian。估計移除通道引起的輸出擾動時，先扣除剩餘通道可線性解釋的部分。逐一選取代價最低的通道，最後用聯合最小平方法將 18 個通道可預測的貢獻寫回混合卷積與偏置。
4. 兩個 fit 面板各用 1,024 張估計幾何與分數修正。幾何項使用同格三個錨點的中心、寬高及物件 logits，以 YOLO 解碼的局部導數估計中心偏移與對數尺度殘差。對 IoU 至少 0.4 的匹配以穩健迴歸擬合。物件分數使用非負權重的邏輯迴歸，再分別消融截距與跨錨點證據。全部修正直接寫回既有 1×1 卷積權重與偏置。
5. [CPU 實圖測試](checks.json) 涵蓋兩個開發面板各四張。選擇卷積合併的原始輸出最大絕對差為零。剪枝在 P3、P4 差為零，P5 最大差約 0.02025。校正折回後的最大絕對差約 0.0000153。稀疏回放與原版 Rival 解碼逐值相同。

## 重建與複驗

從專案根目錄執行。原始模型位於 `data/direction/yolo5m.onnx`。本機已驗證利用 [係數](coefficients.json) 和原始模型逐位元重建。第一行只驗證兩個 SHA-256 值，第二行僅在候選檔缺失時使用，拒絕覆寫現有檔案。

```sh
.venv/bin/python -m experiments.budget.yolo.rebuild
.venv/bin/python -m experiments.budget.yolo.rebuild --restore
```

```python
from experiments.budget.yolo.common import ROOT, detector

detect = detector(ROOT / "candidate.onnx", coreml=True)
rows = detect(image_bgr)[:, [0, 1, 2, 3, -1]]
```

如需重跑訓練，請使用獨立工作副本以保留已鎖定的模型與開發報告。Core ML 需要支援的 macOS 裝置。其他裝置可在每條 capture 命令附加 `--cpu`，不同後端的浮點差異可能影響重新選擇。

```sh
.venv/bin/python -m experiments.budget.yolo.capture --model yolo5m --parts dev
.venv/bin/python -m experiments.budget.yolo.reduce
.venv/bin/python -m experiments.budget.yolo.capture --model pruned --parts dev fit
.venv/bin/python -m experiments.budget.yolo.learn
.venv/bin/python -m experiments.budget.yolo.select
.venv/bin/python -m experiments.budget.yolo.check
.venv/bin/python -m experiments.budget.yolo.capture --model candidate --parts dev
.venv/bin/python -m experiments.budget.yolo.deployed
.venv/bin/python -m experiments.budget.yolo.isolate
.venv/bin/python -m experiments.budget.yolo.rebuild --record
```
