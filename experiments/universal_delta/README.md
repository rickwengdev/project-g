# Project G 共用 δ 實驗重現

數值解、偵測器變換、結構剪枝、影像分類與盲測各有獨立的來源鎖。[總結](../../reports/universal_delta/README.md) · [互動資料表](../../reports/universal_delta/index.html) · [數學定義](../../reports/universal_delta/theory.md) · [校準檔格式](face/BOX.md)

## 不跑訓練即可重現的部分

數值模組用 NumPy、SciPy。PyTorch 範例另需 PyTorch。模型、實驗資料和名單均沒有裝進離線套件。使用者需遵循各來源授權。三個獨立 ZIP 可在新目錄解壓。

| 套件 | 可操作內容 | 範例 |
|---|---|---|
| [project-g-delta.zip](../../output/universal_delta/project-g-delta.zip) | 最大最小二次解、不確定度、子集限制、PyTorch 模組、AP 事件掃描與 28 份偵測器讀出 | `python3 example.py`、`python3 example_torch.py`、`python3 example_ranking.py` |
| [coordinate-delta.zip](../../output/universal_delta/coordinate-delta.zip) | 26 份固定 640 的座標變換與對應解碼 | `python3 coordinate.py list`，詳見 [COORDINATE.md](face/coordinate/COORDINATE.md) |
| [weight-only.zip](../../output/universal_delta/weight-only.zip) | 八份 torchvision 檢查點的單處通道裁切與讀出重建 | `python3 compress.py list`，詳見 [PORTABLE.md](vision/analytic/PORTABLE.md) |

模型 SHA-256、覆寫保護和輸出核對用於防止錯用版本。座標版部分需要改動既有解碼器，不能只換 ONNX。校準來源在新應用中不一定適合。新模型應在本機持有獨立驗收集。

## 本機命令列

從專案根目錄執行，下列命令沿用既有的模型目錄。偵測模式不進入辨識、名單或年齡流程。指定 `--coreml` 需要支援 Core ML 的設備與 ONNX Runtime。

~~~sh
./face detect image.jpg --backbone y7 --variant delta-base
./face detect image.jpg --backbone y7 --variant delta-plain
./face detect image.jpg --backbone y7 --variant delta-minimax
./face detect image.jpg --backbone y7 --variant delta-folded
./face --coreml detect image.jpg --backbone yolo8n --variant delta-grid
./face calibrate-boxes local.jsonl --backbone y7 --method direct --out rule.json
./face detect another.jpg --box-rule rule.json
./face --coreml detect --camera 0 --box-rule rule.json
~~~

前三個變體依序為原版、固定四參數及多情境四參數。後兩個變體改寫讀出權重或解碼座標。只有最後一條命令打開相機，按 Esc 結束。`--box-rule` 自動選擇當初校準用的原版骨幹，與其他變換不疊加。輸入 JSONL 必須由使用者指定，輸出只寫規則和彙總支持數。

## 版本與環境

- 本機使用 Python 3.12、NumPy 2.2.6、SciPy 1.18.1、PyTorch 2.16.0。權重和推論環境請見各報表的來源與執行回執。另需 scikit-learn、Pillow、OpenCV、ONNX、ONNX Runtime。影像結構測試需 torchvision，請使用與 PyTorch 相容的組合。
- Colab 的 ImageNet 評估使用官方發布檔與 `torch.load(weights_only=True)`。公開 WIDER 工作使用 ONNX 1.24.0、ONNX Runtime GPU 1.32.0、FP32，停用 TF32。裝置、模型與封包都有獨立雜湊。外部照片不送往 Colab。
- 檔案規模較大，完整重跑需要原有的 Project G 資料檔、來源存取權和模型。未附原始圖片、個別臉部標註、身分資料、名單或 Colab 憑證。無須額外下載資料即可執行通用數值測試。
- 每組結果保留原始設定。`seal` 僅用於尚未評分的全新實驗副本，重跑前先決定版本。不要刪掉既有鎖去覆寫結果。固定研究設定是本機追溯機制，沒有外部預註冊的含義。

~~~sh
.venv/bin/python -B -m unittest experiments.universal_delta.test_solver experiments.universal_delta.test_trust experiments.universal_delta.test_ambiguity experiments.universal_delta.test_subsets experiments.universal_delta.test_median
.venv/bin/python -B -m unittest experiments.universal_delta.ranking.test_events experiments.universal_delta.ranking.test_optimize
.venv/bin/python -B -m unittest discover -s experiments/universal_delta -t .
~~~

最後一行需要已備妥模型、依賴和測試資產的完整環境。C++ 核對程式使用 C++17。原生推論回放會檢查現有的前處理、NMS、分桶與輸出雜湊。

## 研究順序與依賴

下表的模組相對於 `experiments.universal_delta`。在根目錄使用 `.venv/bin/python -Bu -m experiments.universal_delta.<模組> <參數>`。原始專案的若干研究資料需在執行前先備妥。

| 子研究 | 主要模組和順序 | 需留意的設定 |
|---|---|---|
| 小模型第一輪 | `bench`、`bench_report` | 35 個原 UCR 任務與 5 個既有任務。判讀時分開分類與回歸。 |
| 新增 20 任務 | `fetch_series`、`projection`、`projection_report`、`recover`、`recovery_report` | 正規化與重取樣只用訓練側統計，受限解為看過結果後的分析。 |
| 第三批 24 任務 | `unseen`、`robust`、`robust_report`、`frontier`、`frontier_report` | 12+12 個單變量和多變量任務。重用 24 任務的額度掃描為事後研究。 |
| WIDER 偵測 | `face.build`、`face.wider`、`face.public_report`、`face.compare_physical` | 先備妥 `experiments.selective.public` 的公開盒資料，並核對前後輸入。 |
| 17 分箱 | `face.heavier prepare`、`face.large_run prepare` | 共用讀出變換的兩個額外 Meituan 模型，分開報告。 |
| 座標消融 | `face.coordinate.prepare`、`face.coordinate.smoke`、`face.coordinate.launch` | 四個實際部署變體、三個反事實名單與時點。逐項重算 AP。 |
| 外部測試 | `face.harvest primary`、`face.score primary`、`face.harvest confirm`、`face.score confirm` | 使用前一研究的 finalset 兩個資料來源鎖。分程序載入以隔離原生引擎，完成融合檔再評分。 |
| 標註診斷 | `face.policy`、`face.supplement`、`face.repeats`、`face.guard`、`face.presence` | 補充規則先在初測擬合，再到複驗表對照，最後三項為明示的重用分析。 |
| 連續 AP | `ranking.study`、`ranking.report`、`ranking.diagnostic`、`ranking.simultaneous` | 整段單軸區間掃描。有理數頂點與開區間均保留，AP 仍按全體 1,000 個分數桶計算。 |
| 歷史標註比較 | `ranking.revision`、`ranking.retrace` | AFW 和 PASCAL-Faces 同一批照片的新舊標註。保留原有忽略旗標和所有未匹配框。 |
| 少量分類標註 | `vision.head`、`vision.generalization.transfer`、`vision.generalization.report` | 四教師來源中排除目標本身，測試僅使用一個頭。三網路集成成本不同。 |
| 原始 1,000 類 | `vision.internal.launch`、`vision.internal.report`、`vision.spectrum.run` | 原四模型主確認之後，才回頭診斷最失敗的 MobileNet。 |
| 只讀權重 | `vision.analytic.launch`、`vision.analytic.extended`、`vision.analytic.directed` | 原始公式、方程級 UDFC 對照與類別方向三個各自固定的方案，共用影像、配對樣本和遮罩。 |

完整 Colab 工作使用用戶已授權的 CLI。只有明確選擇執行工作才會申請 GPU。本機查看結果、重建 PDF、數值算例與校準應用不需 Colab。工作程式檢查無其他執行個體、驗證輸入、下載回執，最後釋放租用的工作階段。例行驗證無須重新啟動付費工作。

## 可追溯性

- [ec6bfbe](../../reports/universal_delta/face/head_lock.json) 固定 26 份實體讀出及外部評估。
- [0475d13](../../reports/universal_delta/subset_lock.json) 保存子集限制證據與初版 1,000 類測試規則。
- [234f6c3](../../reports/universal_delta/vision/analytic/lock.json) 保存八份權重的主方案及 640 座標控制。
- [3baad13](../../reports/universal_delta/face/outside/policy_fit.json) 保存外部初測與補充條件式估計，發生在複驗成績彙總之前。
- [a964a03](../../reports/universal_delta/vision/analytic/controls_lock.json) 保存臉部外部複驗及方程對照。第三組另見 [directions](../../reports/universal_delta/vision/analytic/directed_lock.json)。

版本標籤用來查閱當時的程式，實際的擬合與推論鎖另外包含 SHA-256。補充檢驗不會重設原先主檢驗的結果。
