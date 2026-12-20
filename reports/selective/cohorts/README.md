# 五個人臉偵測留出集的資料稽核

[主集凍結摘要](lock.json)　[額外保留集摘要](reserve_lock.json)　[歷史資料目錄](history.json)　[兩組複驗](audit.json)　[建立程式](../../../experiments/selective/cohorts/panels.py)　[獨立測試](../../../experiments/selective/cohorts/test_panels.py)

本輪按固定種子與檔案內容選圖，沒有根據模型的命中、分數、框數或排序挑圖。主測共 **2,816 張影像、8,116 個有效框、763 張沒有標註人臉的圖**。每個域另保留一批只用於新確認的影像，主測介面無法讀取這一批。兩組及先前已使用的 73,310 個不同影像檔之間，均無相同檔案或相同解碼像素的命中。

| 資料域 | 代號 | 主測圖 | 有效框 | 空圖 | 另留圖 |
|---|---|---:|---:|---:|---:|
| UFDD | ufdd | 448 | 810 | 251 | 128 |
| FDDB | fddb | 512 | 931 | 0 | 256 |
| Make ML | mask | 320 | 1,383 | 0 | 96 |
| Open Images V5 test | oi | 1,024 | 876 | 512 | 512 |
| DARK FACE 夜景 | dark | 512 | 4,116 | 0 | 256 |
| 合計 | | 2,816 | 8,116 | 763 | 1,248 |

「空圖」只代表沒有標註人臉，不排除資料集漏標。UFDD、FDDB、Make ML 是先前用過的來源，Open Images 改為官方 test 拆分；DARK FACE 是本專案新加入的夜景來源。本輪不計算任何偵測模型的結果。這些是自建面板，不能聲稱已完成原資料集的官方測試，亦無法核查第三方權重完整的預訓練歷史。

## 確認集隔離與去重

- 主集清單位於 `data/selective/cohorts/main`，每組名稱為 `<代號>.json`。主集 SHA-256 為 `d5c6ec06ccb2f2f308f5841b2c82b1cf5a16e438066f6af3bbf8cb3646cc429b`，指向五份清單各自的內容雜湊。主載入器只接受表中代號，核對清單及每個影像位元組；拒絕其他名稱、保留集路徑及改動的清單。
- 另留的 1,248 張、3,723 框與 319 張空圖獨立存放。預先建立與複驗會檢查保留集的完整性，但不對其執行推論。唯有另行固定研究問題與評估方案後才可開封。清單摘要已分開，主測流程不依賴保留集影像、標註或候選分數。
- 以 `sha256("24122027:" + 原始 ID)` 的位元組升序挑選，從已排除過去 ID 的集合依序取主集，再取保留集。UFDD 使用封包內完整相對檔名、FDDB 使用原始影像 ID，Make ML 與 DARK FACE 用不含副檔名的檔名。Open Images 對兩個人工類別分層，正負各半，再按同樣雜湊規則混合。時序與資料域次序均固定。
- [歷史索引](../../../experiments/selective/cohorts/near.py) 包含 WIDER train、val、test、早期跨資料庫樣本、AgeDB、LFW、5,492 個舊 UFDD ID、5,040 個舊 Open Images ID、768 個舊 FDDB ID、256 個 Make ML ID。其中已納入先前所有實際用過的追加確認面板。迭代時先排除檔案 SHA-256 完全相同的候選，再對同一 BGR 解碼程序的原尺寸像素做相同比對。沒有讀取任何模型預測快取。
- 較嚴格的重編碼檢查先縮成 32 × 32 灰階影像，測原方向及水平鏡像。低頻 DCT 雜湊的漢明距離至多 7 或相鄰差分雜湊的漢明距離至多 8 才進入複核。若兩張縮圖平均絕對灰階差不超過 7（0 至 255）或中心化相關至少 0.982，後來的候選會被排除。遍歷先前全部影像及當時已選的兩組影像。檢查不具人臉身分辨識能力，無法完全捕捉大幅裁切、角度變化、不同時點的照片或重複人物。
- 篩選時合計排除 UFDD 9 個近似候選、FDDB 9 個近似和 1 個像素完全相同的候選、Make ML 6 個近似與 2 個檔案完全相同的候選，及 DARK FACE 3,257 個近似候選。這些數字為主集與保留集合計，包含已知資料、已選圖與鏡像方向。近似不等於逐一人工確認相同。Open Images 在預選 ID 及標註過濾後沒有再觸發內容排除。

## 標註規則與來源

**UFDD。** [固定版 384 × 384 鏡像](https://huggingface.co/datasets/hieupth/ufdd_384/tree/d3d6995f87baa8055dc072a4e5ffd283a2bfa94a) 共 6,424 張。排除舊開發與評估 ID 後剩 932 張，從其中抽選。讀取原始正規化左上及寬高，乘原圖寬高，保留原忽略與群體旗標。既有訓練和開發拆分由原始 ID 重建，再用上一輪的訓練輸入清單獨立核對。

**FDDB。** [原始欄位定義](https://people.cs.umass.edu/~elm/papers/fddb.pdf)及[釘選版本鏡像](https://huggingface.co/datasets/tahirishaq10/fddb_dataset/tree/039e32dbad66518f2d33603eb7a54c9ff9f8ff44)。從 2,845 個 ID 排除所有已用 ID。用橢圓的軸對齊緊包矩形作本地框評估，超出邊界的部分依前輪規則不裁切。每個主集矩形另以 8,192 個角度取樣複核，四個座標容許誤差 0.0005 像素。不可當成官方橢圓 ROC。

**Make ML。** [Face Mask Detection 公開鏡像](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection) 共 853 筆 PNG／VOC XML 配對。主集內戴口罩 1,116 個框、未戴 216 個、佩戴不當 51 個，都歸為一種人臉類別。VOC 一基底含端點換為零基底含端點，4 個原始端點恰超出邊界 1 像素的框先裁到圖界。不能假設背景所有人物都有框。

**Open Images V5。** 改用[官方 test 拆分](https://storage.googleapis.com/openimages/web/download_v5.html)，取 [box CSV](https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv) 和[人工驗證 CSV](https://storage.googleapis.com/openimages/v5/test-annotations-human-imagelabels-boxable.csv) 的人臉類別 `/m/0dzct`。只接受 `verification` 正或負標籤，正例須有有效框、負例須無該類別框。排除任一人臉框標示 group-of、depiction、inside、非正標或座標不合法的圖，並核對 EXIF 方向。此規則利用[官方對正例逐實例標註和負例的說明](https://storage.googleapis.com/openimages/web/evaluation.html)，不把「未標此類」視為負例。初篩後有 7,787 張負例和 7,846 張正例。從 Open Images 公開 S3 test 影像按 ID 下載、核對原尺寸，用完整比例還原像素。主集含 512 正和 512 負，正例保留所有入選人臉框。此抽樣人臉占比與自然部署分布不同。

**DARK FACE。** [作者的低光照偵測研究說明](https://flyywh.github.io/CVPRW2019LowLight/)提供具人臉框的真實夜景影像。使用[可公開取得且以版本釘選的原始 PNG 鏡像](https://huggingface.co/datasets/hieupth/dark_face/tree/e5da0d1b33edb06d1e5acc2858a6eca56d0daa21)。4,379,512,535 位元組的 ZIP 每次讀取最多 32 MiB，逐段檢查 Content-Range，完成後再比對整體 LFS SHA-256。核對 6,000 對 PNG／TXT 與 50,399 個框。每筆為左上、右下座標，保留零起點，換為本地含端點定義時寬高取端點之差。主測 512 張皆為 1080 × 720。原始 13 張含退化、最大端點等於影像長寬或超出長寬的框，直接排除整張原圖。其中 9 張於本次挑選走訪，不將不合法標註改作負例。

## 排重對代表性的影響

[標註組成比較](annotation_shift.json)核對所有 6,000 份原始標註及每張 PNG 的尺寸。5,987 張合格母體的每張影像臉框數第 10、50、90 百分位為 3、7、15，與主集相同。但小於 20 像素高的框占比由母體 74.92% 降至主集 69.10%，小於 10 像素的由 36.26% 降為 32.77%。高度以原端點差加一計。這項偏移可能源自大量相似夜景被去重，加上一般抽樣變異。應按自建的新場景面板理解，不可推廣為原始全域表現。

[事後的相似場景敏感度檢查](scene_sensitivity.json)只檢查主集，不讀取任何模型預測，也不重新挑圖。將 DCT 門檻放寬到 12、差分門檻放寬到 14，短名單接受相關至少 0.95 的縮圖。另獨立納入全部相關至少 0.98 的配對，含鏡像。2,816 張中得到 34 對候選，沒有跨資料域的配對，沒有相關至少 0.995 的配對。各域內以連通分量形成群，供額外的群組重抽診斷。候選不一定是同一場景，沒有用此結果修改主要抽樣或判定。

| 資料域 | 影像 | 相似候選對 | 連通分量 | 最大群 |
|---|---:|---:|---:|---:|
| UFDD | 448 | 4 | 445 | 3 |
| FDDB | 512 | 0 | 512 | 1 |
| Make ML | 320 | 2 | 318 | 2 |
| Open Images test | 1,024 | 0 | 1,024 | 1 |
| DARK FACE | 512 | 28 | 491 | 11 |

## 使用與重現

現有環境可從專案根目錄以第一行核對主集，不讀保留集檔案。第二行只在隔離準備階段驗收兩組的檔案與像素，不計算預測。另兩行只做既定主集的事後敏感度診斷。

```sh
.venv/bin/python -m unittest -q experiments.selective.cohorts.test_panels
.venv/bin/python -m experiments.selective.cohorts.audit
.venv/bin/python -m experiments.selective.cohorts.shift
.venv/bin/python -m experiments.selective.cohorts.scene_check
```

從舊資料重建時，需保留舊版原始來源、拆分及雜湊名單，依序執行下列指令。建樣程式在找不到鎖定檔的乾淨目錄執行，遇到已凍結的版本會停止。下載端的版本與可用性可能變化，重建時需要核對兩個鎖定紀錄。原始照片、逐圖標註、縮圖歷史索引、所有接受與拒絕候選的內容均不放入程式碼版本庫。

```sh
.venv/bin/python -m experiments.selective.cohorts.assets dark
.venv/bin/python -m experiments.selective.cohorts.assets test
.venv/bin/python -m experiments.selective.cohorts.near
.venv/bin/python -m experiments.selective.cohorts.panels
```
