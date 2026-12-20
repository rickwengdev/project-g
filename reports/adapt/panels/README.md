# 四組新留出影像

[凍結摘要與先前清單雜湊](lock.json)　[取樣程式](../../../experiments/adapt/panels.py)　[驗證測試](../../../experiments/adapt/test_panels.py)

本輪只讀取影像、公開標註、資料版本、舊分割名單和影像雜湊。未執行偵測器，未取用模型輸出。所有面板在推論前凍結，標註與影像留在本機。下表的空圖指沒有該資料集標註的人臉框，可能仍有漏標。

| 代號 | 來源 | 影像 | 有效框 | 空圖 |
|---|---|---:|---:|---:|
| ufdd | UFDD 384 × 384 | 256 | 380 | 145 |
| oi | Open Images V5 驗證集 | 256 | 232 | 128 |
| fddb | FDDB 原圖、橢圓緊包矩形 | 256 | 446 | 0 |
| extra | Make ML 口罩資料，三類合併 | 256 | 1,315 | 0 |
| 合計 | | 1,024 | 2,373 | 273 |

### 選取規則與重複檢查

- 用固定種子 813410 將字串 `813410:<來源內 ID>` 的 SHA-256 由小到大排序。在 UFDD 使用封包內相對路徑，FDDB 用原始 ID，Open Images 用十六進位 ID，Make ML 用檔名主幹。前三組使用過往研究資料域的新圖，第四組是此次新加入的資料域。四組均為自行抽樣，不等同官方評測。
- 排除先前的 5,236 筆 UFDD、4,784 筆 Open Images、512 筆 FDDB。三組都包含前次最後的確認集。UFDD 的 1,024 筆舊 fit 名單依原始訓練標註、種子 61429 和 WIDER 排重規則重建，另用當時公開訓練資料清單核對 1,024 筆 fit 與 628 筆 dev。沒有讀取預測快取。
- 再對先前已使用的三組影像、WIDER train / val / test、AgeDB、LFW 和舊 cross 影像做檔案 SHA-256 比對。72,286 個先前已知的唯一雜湊與新圖無交集。本輪各組之間檔案雜湊亦無重複。另逐圖驗證 1,024 個解碼後的 BGR 像素陣列在本輪內完全相異。沒有逐張審查近似圖、相同人物或第三方權重的預訓練來源。
- 依各資料集現有標註做檔案與座標驗證，未另行人工重標。面板彼此的人臉框定義、空圖率、拍攝及標註條件不同。尤其是口罩分類資料可能有未標註的背景人物；無空圖的面板不能用來估計純背景誤報率。

### 來源與座標

**UFDD。** [固定版本的 UFDD 鏡像](https://huggingface.co/datasets/hieupth/ufdd_384/tree/d3d6995f87baa8055dc072a4e5ffd283a2bfa94a) 的影像及標註封包 SHA-256 已與該版本 LFS 紀錄核對。限未使用的 train ID，將 384 × 384 圖中的歸一化左上角、寬高轉回像素，沿用原始忽略及人群旗標。

**Open Images。** [Open Images V5](https://storage.googleapis.com/openimages/web/download_v5.html) 選取經人工驗證的人臉類別。正例必須有框，負例必須無框，排除群體、描繪、內部框及非正向 EXIF 影像。ID 初篩後剩下正例 224 張和負例 233 張，兩組各按固定順序取前 128 張，無需額外遞補。先前已下載但未列入任何清單的檔案可直接複用，其他從公開驗證集影像來源下載。按原圖寬高還原歸一化邊界。

**FDDB。** [原始格式說明](https://people.cs.umass.edu/~elm/papers/fddb.pdf) 與 [固定版本公開鏡像](https://huggingface.co/datasets/tahirishaq10/fddb_dataset/tree/039e32dbad66518f2d33603eb7a54c9ff9f8ff44)。延用[先前的緊包矩形定義](../../l4/novel/README.md)，保留 38 個部分突出原圖的未裁切框。另取每個橢圓 4,096 個等角度點核對解析外接邊界，四個座標的最大絕對誤差小於 0.001 像素。此處為本機矩形 AP 研究，不可視為 FDDB 官方橢圓 ROC。

**Make ML。** [Face Mask Detection，Kaggle 上的 Andrew MVD 鏡像](https://www.kaggle.com/andrewmvd/face-mask-detection?select=images) 將資料標示為 CC0，並要求引用 Make ML 的 Mask Dataset。公開下載封包已釘選 SHA-256。這項標示沒有獨立逐圖驗證原始授權。本研究不重新散布照片。影像與 VOC XML 共 853 對，三類標註總計 4,072 個。抽樣前檢查所有配對與標註類別，略過 5 筆重複或已知雜湊。本輪包含戴口罩 1,053 框、未戴 229 框及佩戴不當 33 框，合併為單一人臉類別，不根據佩戴狀態調整模型。VOC 端點按一基底含端點轉換至零基底含端點；左上角各減一，寬高為最大端點減去最小端點。853 張中有 12 個框的右界恰超出 1 像素，本輪遇到 5 個，均在換算前裁到圖片寬度。

### 使用與復核

從專案根目錄執行 `.venv/bin/python -B -m unittest -v experiments.adapt.test_panels` 可驗證資料、分割與標註。各影像的讀取都會核對檔案摘要，標註讀取會核對整組清單摘要。凍結後拒絕原地重新抽樣。若在另一份環境重建，需先備妥同版本原始資料、各輪歷史清單和上述舊訓練資料記錄，再執行 `.venv/bin/python -B -m experiments.adapt.panels` 並比對鎖定摘要。原始影像、下載快取和逐圖標註均未放入 Git。
