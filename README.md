# Project G｜本機人臉辨識與外觀年齡估計

[研究筆記總索引](research_notes/notebook/README.md)：所有研究線的公式、數據、結論與未完成事項，供人與 AI 接手。

## 2026-12-23 研究整合

[中文研究總結](reports/RESEARCH_STATUS_ZH.md) · [COCO 評測與消融](reports/paired_coco/README.md) · [第三套標註驗證](reports/paired_coco/triangle/README.md) · [算子與剪枝稽核](reports/operator_routes/README.md) · [GPT-2 機制式估計](reports/mech_estimate/README.md)

- **人臉定位**　WIDER 的 26 份權重在座標校準後 Hard AP75 平均提高 2.662 點，對原圖四參數基準只高 0.013 點，區間跨零。兩批外部零目標標註檢驗均未通過。
- **標註偏差**　原 COCO 與 Sama 間有 3/10 個小更新重現勝負翻轉，0/10 達到實質門檻。在 118,287 張不同影像的標註上，以第三套標註檢驗中點，12 個差值有 10 個下界達標，未達全面改善條件。
- **剪枝修復**　對照組補上截距後，原先 +0.238 點變成 −0.029 點。另有 [384 筆剪枝與校準量消融](reports/operator_routes/pruning_ablation/README.md)。
- **機制式估計**　GPT-2 的誤差定位通過第一道檢驗，閉式修正未達第二道門檻。以上研究均未更改應用的預設行為。

下載[離線互動報告](reports/paired_coco/index.html)即可在本機檢查逐對結果。從儲存庫根目錄執行 `python3 -B experiments/verify_release.py` 可用 NumPy 重算主要表格與判定，不需要照片或模型。

## 共用 δ 與可驗證的拒絕條件

[中文研究總結](reports/universal_delta/README.md)　[離線互動報告](reports/universal_delta/index.html)　[數學推導](reports/universal_delta/theory.md)　[程式與重現](experiments/universal_delta/README.md)

共用求解器支援既有線性層、卷積、注意力與多種人臉偵測讀出。WIDER 公開驗證的 26 份權重在 Hard AP50、Hard AP75 都比原版改善。改寫網格或配套解碼能補回非線性投影的誤差。兩批外部測試中，零目標標註的主判定都沒有通過。請按使用場景另行驗證。預設的辨識、估齡與相機行為維持原設定。

```sh
./face detect photo.jpg --backbone y7 --variant delta-base
./face detect photo.jpg --backbone y7 --variant delta-folded
./face --coreml detect photo.jpg --backbone yolo8n --variant delta-grid
./face calibrate-boxes examples.jsonl --backbone y7 --out local-rule.json
./face detect photo.jpg --box-rule local-rule.json
```

[校準格式與相機使用](experiments/universal_delta/face/BOX.md)　[28 份偵測器權重變換與通用求解器](output/universal_delta/project-g-delta.zip)　[26 份固定座標方案](output/universal_delta/coordinate-delta.zip)　[八份影像模型的只讀權重壓縮器](output/universal_delta/weight-only.zip)

## 只讀權重的人臉偵測自適應

[研究結果](reports/adapt/README.md)　[八個架構系列互動比較](reports/adapt/comparison.html)　[離線轉換器](output/adapt/weight-transfer.zip)　[方法與重現](experiments/adapt/README.md)

兩個版本都不需要目標校準照片。A 只依預訓練權重推導校正，B 向其他家族的舊標註學習，按目標權重統計決定修正量。22 份模型轉換前後的網路運算量相等。A 沒有穩定的跨域收益，B 在 UFDD 與 Make ML 有改善，但未能證實比來源等權平均更好。保留原有預設，只透過以下研究選項啟用。

```sh
./face --coreml detect ~/Pictures/group.jpg --backbone y7s --variant weight-base
./face --coreml detect ~/Pictures/group.jpg --backbone y7s --variant weight-only
./face --coreml detect ~/Pictures/group.jpg --backbone y7s --variant weight-transfer
```

## 不用目標影像擬合的跨架構偵測實驗

[研究結果](reports/l4/README.md)　[跨架構互動比較](reports/l4/comparison.html)　[單獨使用的轉換工具](output/l4/project-g-transfer.zip)　[方法與重現](experiments/l4/README.md)

把 15 個共同的定位和置信度參數寫進八個架構系列的 21 份既有模型，逐組確認圖結構和卷積算量不變。七個未參與擬合的架構家族在 UFDD、Open Images、附加 FDDB 矩形實驗的平均 AP50 分別變動 +0.314、+0.099、−0.818 個百分點。尚未通過全域驗收。另有停用縮放和分數的中心版，僅供研究比較。下列指令沿用既有權重，不會開啟 Colab。

```sh
./face --coreml detect ~/Pictures/group.jpg --backbone y7s --variant l4-base
./face --coreml detect ~/Pictures/group.jpg --backbone y7s --variant l4
./face --coreml detect ~/Pictures/group.jpg --backbone y7s --variant l4-shift
```

## 單骨幹 24G 偵測實驗

[四條路線與統計結果](reports/budget/README.md)　[互動比較](reports/budget/comparison.html)　[模型重建與執行](experiments/budget/README.md)

固定一次 640×640 推論。YOLOv5m-face 改版使用 23.9994G 卷積 MAC，WIDER 公開驗證的 Easy、Medium、Hard AP50 為 95.544%、94.026%、86.573%。其中等算量、固定分數的幾何修正讓 Hard 提高 0.410 個百分點。兩個新外部面板相對原版的增益區間都跨零，仍未通過全部目標。實驗入口只輸出臉框和分數，既有預設不變。

```sh
./face --coreml detect ~/Pictures/group.jpg --backbone yolo5m --variant budget
./face --coreml detect --camera 0 --backbone yolo5m --variant budget
```

## Colab 聯合訓練與感受野診斷

[實驗結果](reports/colab/README.md)　[完整消融](reports/colab/diagnosis.md)　[互動圖表](reports/colab/comparison.html)　[實作與重建](experiments/colab/README.md)

固定 640×640、單次推論與相同的卷積乘加次數，原始感受野重新微調使 WIDER Hard 由首輪的 84.723% 回升至 85.317%。純定位版仍為 85.595%。外部兩組額外驗收中，固定原始感受野的全量微調均高於純定位版。分層更新未通過開發確認，未切換原有預設。以下指令僅讀取本機模型，不會開啟 Colab 工作階段。

```sh
./face --coreml detect ~/Pictures/group.jpg --backbone scrfd34plain --variant motion
./face --coreml detect ~/Pictures/group.jpg --backbone scrfd34plain --variant fixed
```

## 固定定位權重與跨域排序

[實驗結果](reports/robust/README.md)　[互動消融](reports/robust/comparison.html)　[中文論文草稿](research_notes/robust_ranking_zh.md)　[執行與重建](experiments/robust/README.md)

主模型在 WIDER 驗證集的 Hard AP50 為 85.6226%，較純幾何版提高 0.0279 個百分點。兩批主要留出影像的結果方向相反。UFDD 有進步，Open Images 的無臉誤報減少但整體 AP 下降。保留原有預設值。以下選項只做多人臉框偵測，需已建立本機研究權重。

```sh
./face --coreml detect ~/Pictures/group.jpg --backbone scrfd34plain --variant motion
./face --coreml detect ~/Pictures/group.jpg --backbone scrfd34plain --variant robust
./face --coreml detect ~/Pictures/group.jpg --backbone scrfd34plain --variant protected
```

## 方向敏感定位與盲測

[本輪結果](reports/direction/README.md) · [互動比較](reports/direction/comparison.html) · [全部消融](reports/direction/tables.md) · [使用與重建](experiments/direction/README.md)

同一個 SCRFD-34G 無關鍵點骨幹、一次 640×640 前向推論。第二版在 WIDER 公開驗證集的 Easy、Medium、Hard 為 96.0586%、94.8524%、85.5822%。相對前輪起點三個差值的信賴區間都含零，獨立 UFDD 留出集落後原版。第二版中位延遲為 53.183 ms，保留原有預設值。以下兩個指令適用於本機已有模型的情況。

```sh
./face --coreml detect ~/Pictures/group.jpg --backbone scrfd34plain --variant start
./face --coreml detect ~/Pictures/group.jpg --backbone scrfd34plain --variant balanced
```

## 單骨幹 640×640 偵測

[實測結果與限制](reports/single/README.md) · [互動圖表](reports/single/ablation.html) · [逐項消融和信賴區間](reports/single/tables.md) · [算子設計與重建](experiments/single/README.md)

新增只做多人臉框偵測的 `detect`。訓練時估計中心偏移，匯出時寫回原有卷積權重。比較時各版本都只跑一次所選的骨幹。支援 `scrfd10`、`scrfd34` 及無關鍵點的 `scrfd34plain`。既有辨識、名單及年齡模式保持原樣。以下指令假設本機已依說明取得模型。

```sh
./face --coreml detect ~/Pictures/group.jpg --backbone scrfd34 --out ~/Pictures/boxes.jpg
./face --coreml detect ~/Pictures/group.jpg --backbone scrfd34 --variant original
./face --coreml detect --camera 0 --backbone scrfd10
```

## 強模型對照與精度模式

[最新評估與成本](reports/frontier/README.md) · [完整來源與重建方式](experiments/frontier/README.md)

此分支在原版之外增加選用的 `--frontier`。一般查詢先用 v1.2，需要複核時才執行 R100。加上 `--crowd` 時使用雙尺度、雙骨幹投票。加上 `--precise-age` 時會融合 MiVOLO v2，會顯著增加每張臉的延遲。此模式不適合作為身分核實、門禁或年齡核驗的唯一依據。

```sh
./face --frontier --coreml demo
./face --frontier --coreml enroll "小林" ~/Pictures/a.jpg ~/Pictures/b.jpg ~/Pictures/c.jpg
./face --frontier --coreml scan ~/Pictures/test.jpg
./face --frontier --coreml --precise-age scan ~/Pictures/group.jpg --crowd
./face --frontier --coreml live
./face --frontier --coreml forget "小林"
```

上述指令假設已取得本機模型。省略 `--coreml` 會以較慢的 CPU 執行外部模型。首次啟用可能需要較長的編譯和載入時間。精度模式名單另存於 `private/gallery_frontier.npz`，原名單不會自動移轉。若需多人即時畫面，請優先選用較輕量的 `./face --native live`。

## CVRM 第二輪｜30 組資料與原生加速

[研究摘要](reports/phase2/README.md) · [七頁英文初稿](output/pdf/cvrm-transfer-study.pdf) · [重跑實驗](experiments/phase2/README.md)

在新選的 15 組時間序列上，加入可學習係數未呈現穩定精度增益。固定混合核心在 M1 Pro 的單執行緒長序列測試中將延遲由 504.3 降至 202.6 微秒。另有 10 組後續測試和 5 組舊任務回測，三個面板分開報告。正式版仍使用 v1.2。

## 研究分支｜跨領域辨識算子

[80 篇文獻與算子設計](reports/跨領域%20辨識%20算子設計.md) · [五個任務的 90 次訓練](reports/CVRM.md) · [PyTorch 與 C++ 使用方式](experiments/cvrm/README.md) · [互動示範原始檔](experiments/cvrm/demo.html)

這個分支把近域和遠域的仿射預測拆開，再用區塊內另一半的位置決定是否採用。實測中，固定各半的簡化版在 FordA 引擎訊號分類表現最好，交叉決策仍有精度瓶頸。此實驗尚未接入下方 v1.2 推論流程。下載後用瀏覽器開啟本機 `experiments/cvrm/demo.html` 可直接調整特徵，無需安裝機器學習套件。

## 正式版使用方式

倉庫包含程式、重建腳本及彙總評測。照片、私人名單、特徵快取和權重均留在本機。首次取得原始碼時，請先依下方步驟建立環境和重建權重。環境就緒後可在專案根目錄執行不需要相機的示範。

```sh
./face demo
```

示範會從測試集取三張照片暫時登錄為 Demo，再用另一張本人照片和一張陌生人的照片查詢。示範結束就釋放臨時名單。平常只辨識自行登錄的人，研究資料集不會成為預設名單。

## Apple Silicon 原生模式 v1.2

[原生版精度、速度與雙人模擬串流驗收](reports/NATIVE.md) · [訓練紀錄](reports/silicon_train.json) · [原生模型校驗碼](reports/SHA256SUMS.native)

原生版在 Apple Silicon Mac 上使用 FP32、NEON 及 Accelerate。近距離偵測配合原圖和鏡像比對。人群模式依比例分配像素，另用學得的定位修正與分數校正。兩者共用一份獨立的原生名單。舊模式和名單均保留，需明確加上 `--native` 才切換。請使用取得本人同意的照片。

```sh
./face --native demo
./face --native enroll "小林" ~/Pictures/a.jpg ~/Pictures/b.jpg ~/Pictures/c.jpg
./face --native scan ~/Pictures/test.jpg
./face --native scan ~/Pictures/group.jpg --crowd --out ~/Pictures/group-result.jpg
./face --native live
./face --native live --crowd
./face --native forget "小林"
```

一般相機近距離多人畫面先用 `live`。小臉多時用 `live --crowd`。未登錄者會以未知狀態顯示。低於尺寸要求的臉只有方框。每張可辨識的臉都需要額外運算，單人計時不能直接換算為多人影片幀率。原生名單預設存於 `private/gallery_silicon.npz`，只有使用原生模式登錄的資料才會出現在此名單。

### 建置和回測

僅適用 macOS arm64。需要 Xcode Command Line Tools 提供的 clang++、Accelerate framework、Python 3.12 及下方列出的依賴。請先確認下方的非商業研究條款。

- 此工作區已編譯並訓練完成。只要重編算子可執行 `./build_native.sh`。動態函式庫位於本機 `.native/`。程式以雜湊值確認輸入為已驗證的兩個 ONNX 圖，無法直接替換為任意模型。
- 首次從 GitHub 取得程式後，建立虛擬環境並安裝 `requirements.lock`，再執行 `./reproduce_native.sh full`。這會重建所有版本和對照資料，改寫本機權重和評測報告。新權重可能需要重新登錄，請保存既有權重及名單。
- 具備本機 v1.1 的完整資料、特徵與對照快取時可用 `./reproduce_native.sh cached`，只重建原生版。若只需驗收，設定 `VECLIB_MAXIMUM_THREADS=1`、`OMP_NUM_THREADS=1` 及 `OPENBLAS_NUM_THREADS=1`，依序用 `.venv/bin/python` 執行 `bench_silicon.py`、`check_live.py`、`report_native.py`。
- 原生版執行所需的本機權重為 `models/det_500m.onnx`、`models/w600k_mbf.onnx`、`models/project_g_silicon.npz`，人群模式另需 `models/wide.npz`。未上傳任何模型、原圖、名單及個人特徵。
- `kernels.cpp` 負責相鄰步幅視窗合併、分組與逐通道卷積、融合啟用函數、空間索引 NMS、相鄰框統計。`native.py` 載入並重排權重，合併共用輸入的分類、框與定位點卷積。`silicon.py` 串接近照及人群路徑。`wide_bench.py` 實作 WIDER 交叉校準，`audit_wide.py` 另測固定解析度及配對重抽樣。

新算子的邊界測試可在專案根目錄獨立執行。它使用人工輸入，不需要研究照片或模型。

```sh
mkdir -p .native
clang++ -std=c++17 -O1 -mcpu=native -fsanitize=address,undefined tests/native_bounds.cpp -framework Accelerate -o .native/bounds
.native/bounds
```

## 近照模式 v1.1

用 `./face --portrait demo` 試用。近照模式將臉部偵測輸入縮到 160×160，身分和年齡共用一次 MobileFaceNet 推論。適合近距離單人畫面。小臉、遠景和人群仍建議用原有模式。第一版快速模式仍是預設。

| AgeDB 同批近照 | 快速版 | 全精度版 | 近照模式 |
| --- | ---: | ---: | ---: |
| 年齡平均絕對誤差 | 7.28 歲 | 7.30 歲 | **5.86 歲** |
| 辨識與年齡中位延遲 | 17.88 ms | 21.13 ms | **14.15 ms** |
| 已登錄者正確接受率 | 94.79% | **96.20%** | 95.77% |
| 陌生人誤認次數 | **2 / 410** | 4 / 410 | 4 / 410 |

比較採用各版都能估齡的 3,265 張照片、156 張共同比速樣本和原有身分測試。測試集與第一版相同。詳見 [資料清理、訓練和驗收](reports/PORTRAIT.md)。年齡是照片外觀估計，不能用來判斷是否成年。

已有這台 Mac 的環境與權重可直接執行下列指令。新環境可先建立下方的 Python 3.12 虛擬環境，再用 `./build_portrait.sh` 單獨建置近照模式。下載資料及模型原始壓縮檔約 661 MB，使用前請先確認下方條款。只建置此版本時，指令需附上 `--portrait`。

```sh
./face --portrait demo
./face --portrait enroll "小林" ~/Pictures/a.jpg ~/Pictures/b.jpg ~/Pictures/c.jpg
./face --portrait scan ~/Pictures/test.jpg
./face --portrait live
./face --portrait forget "小林"
```

近照名單保存在 `private/gallery_portrait.npz`，與第一版分開。訓練後推論只需 `det_int8.onnx`、`portrait_encoder.onnx`、`project_g_portrait.npz`。重跑完整對照請執行 `./reproduce.sh`，已有三組特徵快取和模型時，可用 `.venv/bin/python compare_portrait.py` 更新 [機器可讀的對照結果](reports/portrait.json)。

## 自己的照片與相機

請使用已取得同意的照片。每張登錄照只放一張清楚的臉，三張照可用不同角度及光線。把下列路徑換成實際照片路徑。

```sh
./face enroll "小林" ~/Pictures/a.jpg ~/Pictures/b.jpg ~/Pictures/c.jpg
./face scan ~/Pictures/test.jpg --out ~/Pictures/result.jpg
./face scan ~/Pictures/group.jpg --crowd
./face live
./face forget "小林"
```

- 只有 `live` 會開啟相機。按 Esc 或 Q 離開。程式不錄影。預設相機編號為 0，可用 `--camera 1` 更換。
- `scan` 不需要先登錄。它輸出 JSON，`--out` 另存標註圖，拒絕覆蓋既有檔案。人群模式會多做一次高解析度偵測。
- `matched` 表示最高分達門檻，`unknown` 表示未通過，`no_gallery` 表示沒有名單。小於 48 像素或雙眼間距小於 15 像素的臉只回傳位置和 `insufficient_detail`。
- `detection` 是偵測分數，不能解讀為身分正確機率。`estimated_age` 估計照片當時的年齡，`age_interval` 用校準資料的絕對誤差第 90 百分位給出範圍，不能保證個人的真實年齡。`eye_distance_px` 以圖片像素表示兩眼定位點的距離，沒有換算實際長度。
- 名單在 `private/gallery.npz`，只存名稱、彙整特徵與模型版本，檔案權限為 0600，未加密。可用 `./face --db 路徑 scan 照片` 指定其他名單。模型更新後需要另建相容名單。模型特徵也屬敏感資料，請勿分享名單及 `data/`。應用本機推論，不上傳照片。
- 適用於非商業研究。無活體檢測。請勿單獨用於門禁、身分核實、年齡限制、健康或醫療判斷。

## 第一版模型內容

| 檔案 | 任務 |
| --- | --- |
| `models/det_int8.onnx` | 用 64 張 WIDER 校準照量化 SCRFD-500M 卷積，輸出框與五個定位點 |
| `models/w600k_mbf.onnx` | 凍結的 MobileFaceNet，將對齊的 112×112 人臉轉為 512 維特徵 |
| `models/age_features.onnx` | 從預訓練模型取出年齡分支，輸出 256 維特徵和初估值，移除性別分支 |
| `models/project_g.npz` | 本機學得的身分投影、配對權重、年齡迴歸係數、拒認門檻和誤差範圍 |

單次推論需要這四個檔案。訓練以同一個人不同照片的特徵殘差估計共變異數，透過正則化白化降低這些變化在比對中的影響。再用同人與異人配對訓練邏輯迴歸，學習如何根據兩張照片的特徵範數修正餘弦分數。年齡模型結合已有的身分特徵、年齡分支的中間特徵和初估值，以嶺迴歸學習連續歲數。這次訓練沒有加大骨幹或從零開始預訓練。

若要優先降低漏檢，使用 `./face --fp32 demo` 試全精度版。這個版本將偵測器和本機訓練權重換成 `det_500m.onnx`、`project_g_fp32.npz`。登錄、查詢、即時畫面和刪除都在指令前加上 `--fp32`，預設名單為 `private/gallery_fp32.npz`，與快速版分開。雙尺寸人群偵測使用快速版的名單。

## 第一版測試方式

詳見 [實測報告](reports/RESULTS.md)。完整資料包含 [訓練紀錄](reports/training.json)、[全精度訓練紀錄](reports/training_fp32.json)、[辨識與年齡](reports/heldout.json)、[單人延遲](reports/latency.json)、[多人偵測](reports/detection.json) 和 [偵測延遲](reports/detector_latency.json)。

- AgeDB 每個人只出現在一個分割，檔案內容完全相同的照片只保留一次。採用 341 人訓練、56 人選參數、57 人校準、113 人驗收。種子為 1729。這無法排除預訓練模型曾見過相同人物或近似照片。測試照多為名人近照，實際鏡頭、側臉、遮擋及不同人群的表現可能不同。
- 每輪 36 人，每人 3 張登錄照，另取每人最多 10 張查詢照。校準一輪，測試兩輪，各輪名單及陌生人獨立。所有方法拿到相同的照片。校準集用 207 次陌生人查詢，選擇誤認不超過 1% 的最低可用門檻。這個門檻只適用於相近的名單規模及取樣方式。
- 身分測試在每張圖選主要人臉，漏檢算失敗。模型基準直接用可偵測的臉，實際 App 另有最小臉部尺寸與登錄一致性檢查。多人照片只單獨驗證偵測指標。
- YuNet 及 SCRFD 的近照輸入為 320，YOLOv8n-face 的 ONNX 固定為 640。YOLO 只有偵測和定位功能，接上與 OpenCV 組相同的 SFace 作身分對照。LBPH 另用 YuNet 對齊的灰階臉訓練。
- WIDER FACE 驗證集打散後切出 645 張作校準，剩餘 2,581 張計分，以 IoU ≥ 0.5 一對一配對。忽略只有無效框對應的預測。模型預篩分數為 0.05，NMS 門檻 0.4，F1 門檻各自在校準集決定。採用全體有效框的 AP50，與官方 Easy、Medium、Hard 排行榜規則不同。
- 延遲在 M1 Pro、16 GB、CPU 單執行緒、batch 1 下量測。每個方法暖機 10 張，輪流依隨機順序跑 160 張，計入前處理、推論、比對與後處理，排除檔案解碼、鏡頭讀取與繪圖。偵測延遲採獨立重測的 `detector_latency.json`，原始 `detection.json` 的時間來自同時進行其他工作時的整批抽取。

## 重新訓練與驗證

使用 Python 3.12，確保可用 curl，並先確認資料與模型使用條款。完整重跑會更新權重和快取，舊名單可能無法沿用。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
./reproduce.sh
```

使用本機快取可直接執行下列測試。每次訓練及驗證均讀取同一組已切分的快取。

```sh
.venv/bin/python -m unittest -v
.venv/bin/python evaluate.py
.venv/bin/python wider.py --cached
```

## 來源與使用限制

參考 [shsarv 的八段年齡分類](https://github.com/shsarv/Machine-Learning-Projects/blob/main/Gender%20and%20age%20detection%20using%20deep%20learning/gad.py)、[medsriha 的 LBPH 登錄流程](https://github.com/medsriha/realtime-face-recognition/blob/master/src/face_trainer.py)、[s90210jacklen 的特徵庫比對](https://github.com/s90210jacklen/Real-time-Face-recognition)。本機程式重新實作，保留第一個專案的 Caffe 年齡網路作比較。

- [InsightFace 預訓練模型條款](https://github.com/deepinsight/insightface/tree/master/python-package) 限非商業研究。使用 [buffalo_sc](https://github.com/deepinsight/insightface/releases/tag/v0.7) 和 [年齡權重鏡像](https://huggingface.co/maze/faceX/tree/main)。
- [AgeDB 224](https://huggingface.co/datasets/lhx05/agedb-224-by-identity) 和 [WIDER FACE](https://huggingface.co/datasets/CUHK-CSE/wider_face) 作本機研究，請依原始規範使用。不要再散布照片或特徵資料。
- [OpenCV Zoo](https://github.com/opencv/opencv_zoo) 提供 YuNet 2023mar 和 SFace 2021dec。[YOLOFace 8n](https://huggingface.co/facefusion/models-3.0.0/blob/main/yoloface_8n.onnx) 檔案內標示為在 WIDER FACE 訓練的 YOLOv8n-pose，授權標為 AGPL-3.0。來源和校驗碼在 `fetch.py`。
