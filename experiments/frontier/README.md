# Project G 強基準評測與選用精度模式

[本機實測報告](../../reports/frontier/README.md) · [評估設計](protocol.json) · [資產清單與雜湊](assets.json)

## 直接使用

本機已有完整的 v1.2、精度模式權重與資料，可以從根目錄執行下列指令。僅支援 Apple Silicon Mac。第一次載入模型、編譯 Core ML 計畫或第一次觸發 R100 會額外等待，未納入暖機後的速度統計。

```sh
./face --frontier --coreml demo
./face --frontier --coreml --precise-age demo
./face --frontier --coreml --precise-age scan ~/Pictures/group.jpg --crowd
./face --frontier --coreml live
```

精度模式同樣支援 `enroll`、`forget` 和 `--db`。每張登錄照只包含一張清楚人臉。名單使用獨立的 1,025 維模板，包含原生特徵、品質值和 R100 特徵。名單僅留在本機，未加密。僅使用已取得同意的資料。`--frontier` 不可與其他辨識模式合併。既有的 `--native`、`--portrait`、`--fp32` 與預設模式保持原狀。

- 使用輕量定位與鏡像 MobileFaceNet 特徵。當第一名分數低於 0.45，或前兩名差距低於 0.15，才加算 R100。重新計分的權重固定為 25% 原生、75% R100。開放名單門檻從獨立校準組取得。`r100_used` 顯示本次查詢是否複核。單次 R100 是看過鏡像版結果後增加的探索性消融。
- `--crowd` 使用 SCRFD-34G 640 和 SCRFD-10G 1280 的加權框與關鍵點，適合多人照片。WIDER AP 使用掃描門檻，應用介面另以 0.5 篩框，太小的臉不做身分推論。多人偵測與身分查詢是兩個獨立測試。沒有正式評估遠距離人群的身分正確率。
- `--precise-age` 在 v1.2 上加算只用臉的 MiVOLO v2，並使用另行擬合的混合及校正係數。無此旗標時仍用 v1.2。相機與年齡估計不應單獨用於高風險決策。
- `--coreml` 讓 ONNX Runtime 使用 Core ML ALL，未支援的運算可能回退至 CPU，無法保證全部在神經引擎執行。純 CPU 的外部權重路徑速度不同。

## 重建

以 Python 3.12 和已建置的 v1.2 為基礎。僅需要使用精度模式，且原生權重和本次雜湊完全一致時，可從彙總報告還原純量，不需要下載全部驗證資料。

```sh
.venv/bin/python -m experiments.frontier.assets r100 scrfd34 scrfd10 mivolo
.venv/bin/python -m experiments.frontier.restore
.venv/bin/python -m unittest -v experiments.frontier.checks
```

若要完整重跑，先依根目錄說明完成 `./reproduce_native.sh full` 並建置 [aeon 隔離環境](../phase2/README.md)。確認有權使用研究資料，接著執行 `./experiments/frontier/reproduce.sh`。程式使用既有的輕量對照快取。臉部照片、向量及逐筆預測只寫入本機 `data/frontier`。若原始權重、推論設定或解碼邏輯有變，需使用乾淨工作區重新計算，避免沿用舊快取。以下指令使用現有快取進行局部回測。

```sh
.venv/bin/python -m experiments.frontier.identity
.venv/bin/python -m experiments.frontier.paired
.venv/bin/python -m experiments.frontier.age --cached
.venv/bin/python -m experiments.frontier.age_fusion --cached
.venv/bin/python -m experiments.frontier.smoke --coreml
.venv/bin/python -m experiments.frontier.report
```

時間序列比較使用 [另選十組 UCR 訊號](transfer_sources.json) 與 [分類選權規則](transfer_protocol.json)。每個模型各在三折訓練資料上重擬特徵與分類器，以折外分數擬合整個資料集共用的權重。資料實作和分割例外見 [series.py](series.py)。不將這批成績混入上輪結果。

## 資產與解讀

- [InsightFace 模型庫](https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md) 和 [預訓練資料使用限制](https://github.com/deepinsight/insightface/tree/master/python-package) 適用。R50 來自 buffalo_l，R100 來自 antelopev2。比較採相同的原生定位及對齊，沒有任何 IJB-C 或隱藏測試榜宣稱。
- [SCRFD](https://github.com/deepinsight/insightface/tree/master/detection/scrfd) 與 [RetinaFace](https://github.com/biubug6/Pytorch_Retinaface) 採清單中的 ONNX 匯出。WIDER 驗證框與本地資料包的 SHA-256 一致，難度索引來自公開鏡像。這是[公開 Python 評分規則](https://github.com/biubug6/Pytorch_Retinaface/blob/master/widerface_evaluate/evaluation.py)的本機重現，非伺服器認證。
- LFW 原圖和配對取自 [scikit-learn LFW 資料來源](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/_lfw.py)，使用原始 10 折配對和本機人臉對齊，預訓練身分重疊無法排除。[MiVOLO v2](https://huggingface.co/iitolstykh/mivolo_v2) 使用[僅輸出年齡的 ONNX 匯出](https://huggingface.co/Sam-Apostel/mivolo-v2-age-onnx)，缺少身體圖時以正規化黑圖替代。
