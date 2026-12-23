# Project G ｜ 深度學習期末專題

## 六視角融合與獨立驗證（目前版本）

[八頁 PDF](final/Project-G.pdf)　[Word](final/Project-G.docx)　[FDDB 回測](reports/course/cnn_v2/consensus/fddb.json)　[COCO 獨立測試](reports/course/cnn_v2/consensus/independent.json)

執行 Demo.cmd。介面保留舊的四種模式，新增「六視角融合」和「16 輪近照」。一般影像或多人照請選融合模式，門檻 0.491。這會一起使用 full.pt 和 long.pt，單張推論中位耗時約 18.67 毫秒。需要較低延遲時可用「固定 0.50」比較。置中近照使用「CNN 2 近照」，自然取景可比較「16 輪近照」。下方各節為歷次實驗紀錄。

在本機既有課程環境和快取上執行 Consensus.cmd 會重做回測、獨立驗證、速度測試及單元測試，並更新同名報告。需要兩份模型、AgeDB、WIDER、FDDB 和 COCO 影像快取。COCO 與標註若缺少，由批次檔下載至 data/transfer，程式驗證雜湊後才評估。frozen.json 保存首次驗證的配置，不得依 COCO 的結果調整後再宣稱未見。對同一份原始輸出重跑不構成新的獨立驗證。

FDDB 使用 852 張參與選門檻，其他 1,986 張結果見 fddb_remaining.json。各模型的候選分數下限不同，單模型 0.05，融合每視角 0.10、最多保留 350 個候選，融合後下限 0.05。數字比較的是完整推論配置，不是只切換融合權重的消融。COCO 使用 [WholeBody 1.0 標註](https://github.com/jin-s13/COCO-WholeBody) 的 face_valid 與 face_box，按像素及近似指紋對照 WIDER、FDDB、AgeDB 與同批圖片。外部資料只供本機研究驗證，不納入 Git。獨立近照樣本不多，請同時參照裁切與未裁切結果。

## 期末交付版（第 112 輪）

[更新版報告 PDF](final/Project-G.pdf)　[可編輯 Word](final/Project-G.docx)　[跨資料集結果](reports/course/cnn_v2/long/eval.json)　[追加近照分析](reports/course/cnn_v2/long/portrait.json)

本節記錄融合前的操作方式。雙擊 Demo.cmd，以同一張照片切換四種模式。單人多尺度近照為預設，適合居中大頭照，只保留一張臉。多人合照請用「CNN 2 原圖」的 0.52 門檻或「高召回 0.50」。原版 INT8 供比較。展示時可先看已登錄者，再切換陌生人，最後比較原圖和近照的差別。狀態列分數是人臉偵測分數。

Train112.cmd 依賴既有的第 16 輪完整模型 full.pt、訓練快取與原始資料。從 full.pt 的 EMA 權重開始，另建 AdamW 狀態，續訓至 112 輪。每輪保存 data/course_cnn/v2/long.pt 以及 resume112.pt。若後者已到 112 輪，重跑只重新評估。保留 full.pt 作近照備援，請勿先重跑 TrainCNN2.cmd 覆蓋它。程式會檢查來源雜湊。

結果檔均在 reports/course/cnn_v2/long。先用保留集決定分數門檻，再到 WIDER 與 FDDB 評估。近照額外使用 160、256、384 三種長邊與 0.40 門檻，採用中心位於兩軸 18% 至 82%、框長邊約佔影像長邊 25% 至 130% 的最高分候選。無符合條件的候選才使用第 16 輪輸出。近照方案經舊樣本探索，仍需獨立複驗。執行 paper.py 重建報告需要 python-docx、reportlab、pypdfium2 及 Windows 微軟正黑體。

## 展示

Windows 雙擊 Demo.cmd。兩個內建按鈕各自恢復 AgeDB 三張照片建立的臨時名單。選「替換登錄照片」會用一張單人照替換範例名單，接著選「分析照片」。關閉後清除名單。單張登錄與正式的三張登錄評估條件不同。請只使用已同意的照片。命令列 enroll 會另外持久保存名單，與本展示無關。

開啟 [實驗報告](reports/course/index.html) 看曲線、七組辨識比較、三組估齡比較。示範採 INT8 偵測加殘差 MLP，因為這是 MLP 訓練時的配置。FP32 版本的辨識 DIR 較高，但本次測試也有較多誤接受。估齡為照片上外觀對資料集年齡標籤的迴歸，不能當作真實身分或年齡證明。

## 重現

本機已建好 .venv。新電腦需 Windows x64、Python 3.12、curl、相容的 NVIDIA 驅動與網路。從專案根目錄執行 Train.cmd 可安裝依賴並重建模型、資料快取和 reports/course。會覆寫本機訓練權重，重訓後原 CLI 名單可能需重新登錄。遵守 README.md 的資料與權重研究使用限制。模型、原始照片和特徵不納入 Git。

僅重跑分類與估齡時，可使用既有特徵與 references.npz，在 PowerShell 依序執行下列指令。

~~~powershell
.\.venv\Scripts\python.exe course_train.py
.\.venv\Scripts\python.exe deep_age.py
.\.venv\Scripts\python.exe course_report.py
.\.venv\Scripts\python.exe -m unittest test_project test_course test_portrait.DatasetChecks
.\.venv\Scripts\python.exe -X utf8 app.py --deep-age demo
~~~

訓練使用凍結的預訓練特徵。course_train.py 透過 CPU 提取特徵和擬合辨識與 Ridge 模型。deep_age.py 以 PyTorch 2.11.0+cu128 訓練殘差 MLP，依調參 MAE 選模，連續 8 輪未改善即停止。輸出 models/deep_age.npz，並驗證 NumPy 和 PyTorch 預測一致。以校準集絕對誤差的第 ceil(0.9 × (n+1)) 個順序統計量定區間。種子 1729，GPU 重跑可能有微小差異。

本次初次特徵擷取使用 OpenCV 5.1，之後回到 requirements.lock 指定的 OpenCV 4.14 和 scikit-learn 1.8，重新擬合兩套原版模型。對照模型和展示使用 4.14。Train.cmd 從頭就使用鎖定版本，未驗證整批重跑能逐位元一致。

## 測試範圍與後續研究

課程版 13 項通過。Apple Silicon 與額外近照模型的 8 項跳過。全庫 297 項有 72 個錯誤與 1 個斷言失敗，涉及外部實驗資料、Unix 模組、C++ 工具與研究鎖。已驗證 cohorts/lock.json 將 CRLF 還原 LF 後符合預期雜湊，未改寫原始鎖。

跨域偵測與估齡是不同任務。針對先前未完成的同圖雙標註，建議先在非封存開發樣本做以下試驗，尚未執行或凍結。

1. 先核對 COCO-WholeBody 使用條件與影像重複性。關鍵點外接框只能當其中一種框規則，不能充當獨立人工重標。若無法取得合法原圖或第二組盲標，停止確認性比較。
2. 固定影像清單、抽樣種子與排除條件。兩位標註者各依可見臉框及含遮擋的完整臉框規範，交叉平衡規則順序，隱藏模型輸出。事先約定截斷、忽略區域與無法判斷的標記。
3. 在相同影像上固定原版及修正模型輸出，分別計算兩套標註下的 AP50、AP75 差值，按影像成對重抽樣。若排名翻轉，分規則報告。正式驗證另需未用於調參的資料，不能把本開發集稱為盲測。

## RTX 4080 從零訓練的人臉偵測實驗

[跨資料集實驗報告](reports/course/cnn/index.html) · [原始結果](reports/course/cnn/eval.json) · [訓練歷程](reports/course/cnn/training.json)

這是一項獨立的課程實驗，沒有改動原本 Demo.cmd 的辨識及估齡管線，也沒有續接 clean01 權重。從專案根目錄執行 TrainCNN.cmd 可下載、核對資料，重建快取，從隨機初始化重訓 112 輪並評估。會覆寫 data/course_cnn 和 reports/course/cnn 的同名實驗產物。原始資料與模型不進 Git。只要重跑評估，可用 PowerShell 執行以下指令。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 cnn_eval.py
.\.venv\Scripts\python.exe -X utf8 cnn_report.py
.\.venv\Scripts\python.exe -X utf8 cnn_scan.py "照片.jpg" --out "偵測結果.png"
~~~

- 資料切分沿用原 scratch 的 WIDER 公開訓練標註，逐位元驗證標註清單。原始 151,279 個訓練框經 224 像素等比例縮放、濾除短邊不足 5 像素及無效中心、同格保留面積最大的框後，共 50,483 個正樣本格。此設計限制密集小臉偵測。
- cnn_train.py 訓練三個尺度的殘差卷積骨幹、特徵融合和單格預測頭，輸出分數、中心偏移和對數寬高。使用水平翻轉、亮度與色彩擾動、焦點損失及 Smooth L1。最後一輪指數移動平均權重在 data/course_cnn/face.pt。沒有以外部測試集挑選輪次。
- FDDB 原始 2,845 張，排除與 WIDER 訓練及驗證影像像素完全相同、近似（pHash 距離 ≤ 10 且 dHash 距離 ≤ 12）或外部集內完全重複的圖片。這是影像去重，未證明人物身分互斥。
- 統一計分時 WIDER Hard 有 26,451／31,958 張臉短邊不足 10 像素，FDDB 只有 102／5,156 張。FDDB 整體 AP50 較高不能推斷跨域表現改善。FDDB 的 AP75 僅 10.42%，嚴格框定位仍需改善。後續可在 WIDER 開發資料比較高解析度與多尺度預測頭，另留新資料做確認測試。

## 第二代 CNN｜640 × 640 多尺度偵測

[四組消融與跨資料集報告](reports/course/cnn_v2/index.html) · [固定設定](reports/course/cnn_v2/protocol.json) · [完整模型結果](reports/course/cnn_v2/full_eval.json)

### 重跑與資料

在本機專案根目錄雙擊 TrainCNN2.cmd 可重新下載或驗證資料，重建 640 快取，訓練四組模型，再產生比較表。這會覆寫第二代同名權重、快取和報告，保留第一代模型。需要 NVIDIA CUDA、Python 3.12 與本專案的第一代評估 JSON。初次部署展示程式還需要先完成原課程版 Train.cmd 的辨識、估齡模型與 AgeDB 準備。

- 完整權重在 data/course_cnn/v2/full.pt。另三份檔名為 no_fpn.pt、no_ciou.pt、no_mosaic.pt。這些檔案在 Git 忽略範圍內，請依來源授權處理，避免將人臉資料和名單上傳。
- cnn2_data.py 從 WIDER 壓縮檔直接解碼，再按原比例縮放並置中留白，使用單通道灰階緩存。標註切分 SHA-256 與第一代一致。沒有參與訓練的 192 張監測資料也未用來挑選權重。
- cnn2.py 的三階卷積骨幹提供步長 8、16、32 的特徵。FPN 先將三層投影為 48 通道，再從深層逐級上採樣相加。每層有獨立預測頭，合計 8,400 個網格。按框長邊 40、96 px 分級，短邊不足 5 px 的目標排除，同格保留最大面積框。完整尺寸共 124,279 個正目標。
- 各組使用相同隨機初始化與批次順序。分類採 focal loss。完整模型以 CIoU 同時懲罰重疊不足、中心偏移與寬高比差異。前 13 輪在每批約四分之一的位置使用 Mosaic，將一張主圖與三張隨機來源圖縮成 320 方格後拼接，重算標註；最後 3 輪關閉拼接。另有水平翻轉與亮度、對比度擾動。
- 這是單一種子的逐項移除實驗，沒有窮舉模組交互作用。FPN 消融保留三個尺度，僅移除由深到淺的融合。訓練以完整模型的第 16 輪 EMA 作為展示版，不按 FDDB 指標選模。FDDB 曾用於第一代實驗，屬重複外部驗證。分組短邊以輸入畫布計算，第一代與第二代的分組成員不相同。

若權重與快取齊全，可用以下指令單獨重跑評估、重建 HTML 和執行測試。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 cnn2_eval.py
.\.venv\Scripts\python.exe -X utf8 cnn2_report.py
.\.venv\Scripts\python.exe -X utf8 -m unittest test_cnn2 test_cnn test_course test_project test_portrait.DatasetChecks
~~~

### 展示介面與本次發現

雙擊 Demo.cmd，按上方三個選項可對同一張照片重算。若尚未產生 full.pt，只提供原版。內建三張登錄範例以原版模型建立暫存名單。替換登錄照片時使用當前模式，需一張清晰、單人且能定位五官的照片。狀態列的分數是偵測分數，不是身分相符機率。

- **CNN 2 近照**為預設示範模式。原圖模式在 AgeDB 近照範例漏檢，因而另設計這個展示選項。將長邊縮放至約 213 像素，置於 640 方形灰色畫布中央，分數門檻 0.40。此設定經內建範例試用，未做獨立泛化驗證。
- **CNN 2 原圖**使用報告的輸入比例與 0.50 門檻。兩個自訓模式的所有框和分數都來自 full.pt。因模型未預測五官，另以 SCRFD 提供五點定位，IoU 至少 0.35 且一對一配對才進入既有辨識與估齡流程。無法配對的框保留，不會由 SCRFD 額外補框。正式 AP 評估完全不使用 SCRFD。
- **原版 INT8**可直接比較原始偵測、辨識與估齡流程。原本的身分辨識和估齡測試數據不代表新混合管線的準確率。

本次單種子實驗中，完整模型在 WIDER Hard AP50 達 47.69%。移除 FPN 的 AP50 下降 4.29 個百分點，但該組 FDDB AP75 升至 14.09%。Mosaic 對 WIDER Hard AP50 有正向效果，沒有同步提高 FDDB AP50。完整模型 FDDB 精確率 95.69%，召回率 64.24%，低於第一代的 72.09% 召回率。展示採用預先指定的完整模型。
