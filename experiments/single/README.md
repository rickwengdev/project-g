# 單骨幹人臉偵測實驗

[實測結論](../../reports/single/README.md) · [完整消融表](../../reports/single/tables.md) · [事先固定的主實驗](protocol.json) · [來源與 SHA-256](../frontier/assets.json)

這裡只做多人臉框偵測。輸入為一張影像或相機的一幀，每幀只執行一次 640×640 的 SCRFD。操作不讀取名單、建立人臉向量或推論年齡。既有辨識模式保持不變。請只用有權處理的影像。

## 直接執行

已建置原生解碼器並有本機權重時，在專案根目錄執行下列指令。只有明確傳入相機編號才會啟動鏡頭。

```sh
./face --coreml detect ~/Pictures/group.jpg --backbone scrfd34 --out ~/Pictures/detected.jpg
./face --coreml detect ~/Pictures/group.jpg --backbone scrfd34 --variant original
./face --coreml detect ~/Pictures/group.jpg --backbone scrfd34plain
./face --coreml detect --camera 0 --backbone scrfd10
```

- `scrfd34` 是有五點定位的 34G，`scrfd10` 是較輕的 10G。兩者都支援 `center`、`original`、`folded` 和 `margin`。預設為 `scrfd34` 和 `center`。無關鍵點的 `scrfd34plain` 僅支援 `original`、`center`。預設選擇來自本輪研究方向，非自動以驗證成績擇優。
- `--threshold` 控制顯示分數，預設 0.5。輸出是原圖上的整數 `box_xyxy` 和 `detection`。評分使用未裁切的浮點座標與完整分數。修改顯示門檻不會改變 WIDER 結果。
- `--coreml` 使用 ONNX Runtime 的 Core ML MLProgram 與 CPU 回退。省略時僅用 CPU。首次載入與編譯另計。輸出照片會拒絕覆寫既有檔案。

## 重建

支援 Apple Silicon Mac，需 Python 3.12、Xcode Command Line Tools、curl 及約 15 GB 的額外可用空間。請先確認可使用 [WIDER FACE](https://arxiv.org/abs/1511.06523) 研究影像與 [InsightFace 預訓練權重](https://github.com/deepinsight/insightface/tree/master/python-package)。指令將下載指定資產並在本機訓練，外部權重、影像及逐張預測不隨 Git 提交。為保留已有結果，重跑請使用獨立工作目錄。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
./experiments/single/reproduce.sh
```

[重跑腳本](reproduce.sh) 包含下載驗證、去重、擬合、消融、全量匯出驗證、補充對照、測速與表格產生。重跑會覆寫本輪彙總檔。快取以來源模型、切分雜湊、輸入配置和快取版本區分，若修改前處理或執行後端，須換用乾淨目錄。完整流程不要求 v1.2 的身分或估齡資料。已有本機快取時可以獨立檢查。

```sh
.venv/bin/python -m unittest -v experiments.single.checks
.venv/bin/python -m experiments.single.ablation scrfd34 scrfd10 --tag center
.venv/bin/python -m experiments.single.audit scrfd34 scrfd10 --tag center
.venv/bin/python -m experiments.single.tables
```

主要程式與結果均保留原有設定。補做的實驗 B、C、D、E 已看過較早的驗證結果，屬探索性分析。

## 算子與計算量

[SCRFD](https://github.com/deepinsight/insightface/tree/master/detection/scrfd) 在每層特徵圖的每個位置有兩個候選框。分類、距離及五點定位分支共用同一輸入張量和 3×3 卷積幾何。[head.py](head.py) 驗證模型雜湊、共享關係、特徵通道、卷積屬性和層級縮放值。將分類的兩個 logit、八個縮放前的邊距及二十個定位偏移串成向量 z。無關鍵點模型僅使用前十個通道。訓練端的空欄位不會進入 ONNX。

以列向量寫出原始輸出 z = Wf + b，校正後的十個通道為 Mᵀz + c。離線合成後的新卷積為 W′ = MᵀW，b′ = Mᵀb + c。合成使用 FP64，存回原本的 FP32 權重。與[結構重參數化](https://arxiv.org/abs/2101.03697)有關。本專案設計的是預測中心誤差的投影和訓練方式，沒有主張先發明線性摺疊。

[center.py](center.py) 用左上右下四個邊距的殘差 e 計算修正目標 d = ((e右−e左)/2, (e下−e上)/2)。先投影到左右鏡像下保持不變的輸入特徵，再用三輪相對誤差加權的穩健迴歸擬合。水平與垂直位移分別乘上開發集選定的增益。對四邊距的修正為 (−dx, −dy, +dx, +dy)。這樣原始分數、寬高和定位點保留，動到的是框的中心。檢驗時仍要考慮浮點誤差與 NMS 取捨。34G 的三個特徵層共享卷積，禁止分開設定三份權重。10G 按原圖的三組卷積分別學習。

[audit.py](audit.py) 將修改過的初始化張量換回原值後，要求整個模型序列化位元組與來源一致。另比對節點、卷積、初始化元素數、模型大小與每圖卷積 MAC。每層 MAC 取卷積核權重元素數乘輸出空間大小，分組卷積的單組輸入深度已包含在權重形狀中。這是每張圖的推論預算。訓練、資料準備及依候選框改變的 CPU 後處理另計。

## 實驗與消融名稱

| 組別 | 重點 | 可追溯設定 |
|---|---|---|
| A `folded` | 分類與距離一起擬合，依訓練開發集全部有效框 AP 選兩個增益 | [事先設定](protocol.json) · [擬合](learn.py) · [選擇](sweep.py) |
| B `margin` | 以平滑 IoU 門檻、條件分數及固定 logit 偏移，檢查不同尺寸的取捨 | [規則](exploratory.json) · [程式](margin.py) |
| C `center` | 保持分數和尺寸，只預測中心位移。依高度至少 10 像素的 AP 增益扣除另外兩組的損失選增益 | [規則](center.json) · [程式](center.py) |
| D `directional` | 以有方向的特徵直接最佳化跨過 IoU 0.5 的機率，另讓常數基準獨立選增益 | [規則](directional.json) · [程式](directional.py) |
| E 無關鍵點 | 在六輸出 34G 以開發集選有方向或鏡像不變的中心修正，另調常數基準 | [規則](plain.json) · [程式](plain.py) |

- `original` 是來源權重。`selected` 是該組開發集凍結的版本。`score_only`、`box_only` 各保留一項。`unshrunk` 與 `unit` 使用單位增益。`full_*` 保留單位增益以防開發集選到零。
- `own` 只看自己的通道。`without_neighbor_logit` 拿掉同位置另一個框的分類值。`without_neighbor_geometry` 拿掉它的邊距和定位點。`without_landmarks` 移除兩組定位點。`without_robust` 移除穩健再加權。`diagonal` 在 A 僅以自身 logit 擬合，在 B 只取各回歸通道的對角係數。
- `without_symmetry`、`unrestricted` 保留完整方向資訊。`equivariant` 對左右鏡像資料連同目標一起反射。`bias` 只學每個共享組和候選框的常數偏移。`tuned_bias` 還能獨立選增益。`original_nms` 固定原版去重保留的候選框，再更新位置。
- [進一步的定位檢查](mechanism.py) 沿用 WIDER 難度標記，僅在診斷時提高 IoU。0.6、0.75 不用於與公開 AP50 排名比較。另以顯示門檻 0.5 統計命中數，避免把 AP 增益誤讀為固定門檻多抓到同等比例的人臉。

## 無關鍵點模型的驗證

E 取最初 4,096 張已有順序的前 1,024 張做擬合，選參數仍用原本的 1,024 張開發集。原版與匯出版各自用 ONNX 在完整驗證集跑一次。額外消融只重算位置。所有版本的分類分數和神經網路輸出數保持不變。

為避免再跑多次相同骨幹，[plain.py](plain.py) 先對有機會超過 0.05 的格點，利用已知的可逆仿射映射從匯出版回推原始十通道訊號，再套用各種消融投影。程式驗證條件數，另核對原版、選定版本的實際 AP 與重算 AP 的誤差。任一項相差超過 0.003 個百分點即中止。這些反算只用於消融，部署圖和計時不含這項工作。匯出圖的六個輸出依序是三個分類張量及三個框張量，程式僅以預留欄位相容既有解碼器，不提供關鍵點給身分辨識。
