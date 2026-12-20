# 單骨幹 24G 人臉偵測

[預先規則](protocol.json)　[結果與限制](../../reports/budget/README.md)　[離線互動比較](../../reports/budget/comparison.html)　[模型及評估雜湊](../../reports/budget/freeze.json)

## 本機使用

從專案根目錄執行。以下指令一次處理一張圖或一幀，會輸出所有通過顯示門檻的臉框。預設顯示門檻 0.5，由 `--threshold` 設定。省略 `--coreml` 會使用 ONNX Runtime CPU。這個入口不載入名單、身分向量或估齡網路。

```sh
./face --coreml detect ~/Pictures/group.jpg --backbone yolo5m --variant budget
./face --coreml detect --camera 0 --backbone yolo5m --variant budget
```

| 路線 | `--backbone` | `--variant budget` 採用的方法 | 重建依據 |
|---|---|---|---|
| A | `yolo5m` | 合併輸出、P5 通道剪枝、方向修正和分數溫度 | [係數與消融](../../reports/budget/yolo/README.md) |
| B | `scrfd10` | 小錨點對邊修正和方向特徵排序 | [方法](light/README.md) |
| C | `yolo11s` | 對四邊距離分布校正 192 個偏置 | [方法](../../reports/budget/other/README.md) |
| D | `scrfd34plain` | 縮窄內層通道並用原模型蒸餾 | [訓練紀錄](../../reports/budget/compact.json) |

原始權重和資料沿用本機研究環境，未放入 Git。使用 `--variant original` 可以載入原始骨幹，其中 D 的蒸餾教師另用 `--variant motion`。A 的幾何修正和溫度消融不改變部署程式碼。保留既有 `./face` 預設。

## 還原原始實驗

A 需有已釘選的 `data/direction/yolo5m.onnx`，B 需有 `data/frontier/scrfd10.onnx`，C 使用 [原始權重及雜湊](other/detector.py)，若缺少會由公開來源下載。D 全模型有更新，還原需本機 `data/budget/latest` 指向的 Colab 下載檔。以下程序遇到不同雜湊會拒絕覆寫。

```sh
.venv/bin/python -m experiments.budget.restore yolo light other compact
.venv/bin/python -m unittest -v experiments.budget.test_results experiments.budget.test_budget experiments.budget.other.test_fit test_project test_native test_portrait
```

要複核記錄，需保留四條候選、原版、A 的剪枝與單項消融權重、外部面板、舊驗證快取，以及照片與標註。A 的三個中間圖由 [結構壓縮](yolo/reduce.py) 和 [二因子拆分](factorial.py) 產生。完整性檢查包含舊基準快取、評估器和所有模型。驗證命令會重算結果。量測延遲時應避免其他推論、訓練或大型負載。

```sh
.venv/bin/python -m experiments.budget.study inspect
.venv/bin/python -m experiments.budget.study score
.venv/bin/python -m experiments.budget.mechanism
.venv/bin/python -m experiments.budget.timing
.venv/bin/python -m experiments.budget.report
node experiments/budget/check_view.mjs
```

完整新實驗另用乾淨工作目錄，依各路線的開發步驟訓練。先固定規則並用 `python -m experiments.budget.panels` 建立面板。面板選取沿用上一輪的排序種子 931247，資料庫會扣掉本專案此前已知影像。舊面板已計分，後續研究需要重新留出。已用過的資料不得改稱新盲測。預測前執行 `python -m experiments.budget.study freeze`，再執行下列指令。外部面板只在四個候選及對照全部鎖定後擷取。WIDER 官方驗證圖中，原有四個對照使用舊預測，其餘重新推論。既有預測若通過權重和檔案雜湊核對就會跳過。

```sh
.venv/bin/python -m experiments.budget.run yolo light other compact yolo5m yolo11m motion scrfd10 yolo11s pruned geometry temperature
```

## Colab 路線 D

僅在**另一份實驗工作目錄**重訓，避免改寫當前下載的模型。需要 Colab CLI、可使用 T4 的登入、公開訓練資料與先前的 [Colab 研究環境](../colab/README.md)。準備階段沿用 `experiments.colab.prepare`，在新工作目錄僅執行其 `prepare()` 產生 `head.npz` 及 `inputs.json`，再用 `restore pack` 還原已釘選 ZIP 的時間戳與內容。以下最後一行會啟動一台付費額度的 T4，下載結果後停止該執行階段。

```sh
.venv/bin/python -c 'from experiments.colab.prepare import prepare; prepare()'
.venv/bin/python -m experiments.budget.restore pack
.venv/bin/python -m experiments.budget.cloud
```

教師是已訓練的純定位版 SCRFD-34G。學生在四個解析度保留所有殘差分支和空間位置，43 個瓶頸內的兩層通道寬度分別改為 24、24、112、144。先用兩域合計 32 張 fit 影像估計 ReLU 後的二階矩，再依下游卷積能量選出通道，用帶正則化的最小平方回歸把被移除通道的可預測部分補到下一層。沒有在推論時計算遮罩或執行教師。

混合精度 AdamW 訓練 512 步，每步 WIDER train 和 UFDD 各兩張。損失由十處特徵的歸一化誤差、教師物件分數加權的 logit 和相對邊距誤差組成。只做蒸餾，未直接對真值計算監督損失。開發診斷使用相同的 32 張圖測量教師與學生的誤差。固定種子 240595，未驗證不同 GPU 及軟體版本的逐位元可重現性。

## 計分邊界

- 每圖 640×640 單次推論，無翻轉、多尺度、切片、模型集成或第二個神經重打分器。每個 Conv 的 MAC 來自實際執行的形狀。MatMul 另列。運算量不含活化、池化、解碼及 NMS。
- 各模型沿用自己的正常化、補邊及解碼。候選分數下限 0.05，NMS 前最多 5,000 個，最終最多 750 個。溫度會改變有效提案門檻。實測端到端延遲包含這段成本。
- WIDER 採 1,000 個門檻與 Easy、Medium、Hard 遮罩。兩外部面板使用原圖像素框、含端點 IoU 及全體有效框 AP50。重抽單位分別為事件類別和影像。只在預先指定的外部 16 個對比上使用單側聯合下界，其餘區間供分析。
- 外部面板只排除已知影像 ID 和完全相同檔案。沒有檢查近似照片、相同人物或第三方完整預訓練資料。這是自建留出實驗，不等於 [WIDER 官方隱藏測試](https://shuoyang1213.me/WIDERFACE/index.html)。
