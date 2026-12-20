# YOLO-FaceV2 的權重來源與資料分割風險

**判定**　可以確認公開檢查點和轉檔模型的數值來源。公開資訊不足以證明該檢查點從未接觸 WIDER 驗證圖或 FDDB。兩組成績均應標成可能涉及訓練或選模的公開研究數據，不能當作獨立盲測或本方法自己的精度貢獻。另有文件支持訓練與驗證分開的敘述，現有材料也不足以指控作者實際混用了資料。

## 1　確認測到的是哪一份模型

- [原作者 Krasjet-Yu 的 v1.0 釋出](https://github.com/Krasjet-Yu/YOLO-FaceV2/releases/tag/v1.0)於 2022-10-13 發布。作者的 [best.pt](https://github.com/Krasjet-Yu/YOLO-FaceV2/releases/download/v1.0/best.pt) 和 [clibdev 鏡像的 PyTorch 權重](https://github.com/clibdev/YOLO-FaceV2/releases/download/1.0.0/yolo-facev2.pt)各為 37,911,727 bytes。兩個檔案實讀 SHA-256 均為 `f424fd437b22711207c48aac4c205d844eaea2f3c12e2f3f7ecd7f9650634e44`。
- 此處評測 [clibdev 1.0.0 的 ONNX](https://github.com/clibdev/YOLO-FaceV2/releases/download/1.0.0/yolo-facev2.onnx)，75,277,364 bytes，SHA-256 為 `8ad769e4e9fd5869baa4243367e041df901a228e121a1602deec85074d2bd7ed`。兩個 SHA 都與[轉檔者 README 的摘要](https://github.com/clibdev/YOLO-FaceV2/blob/0fdd6605f2c880e262d1c1be8403380a22e526e4/README.md)一致。[轉檔釋出頁](https://github.com/clibdev/YOLO-FaceV2/releases/tag/1.0.0)標示原作者權重及轉換用途。該發布標籤在 2023-06-21 已存在，但兩個資產的 GitHub metadata 顯示於 2024-09-08 建立，故須釘選實際檔案雜湊。
- [官方 v2.1 釋出](https://github.com/Krasjet-Yu/YOLO-FaceV2/releases/tag/v2.1)於 2025-04-19 提供另外四份 preweight，和本次檢查點不同。不可將當前 README 的 S/M/L 數字及權重名稱直接套在這份 ONNX 上。
- 以 ZIP 固定位置原始陣列對照，[六個最終讀出張量和錨框完全相同](provenance.json)。[全圖數值追溯](lineage.json)檢出 98 個卷積的權重、偏置全部可由作者檔案重建。30 組直接相符，68 組以 BN 的 ε = 0.001 合併後，卷積權重最大絕對差 \(1.20\times10^{-7}\) 以下，偏置最大絕對差 \(9.54\times10^{-7}\) 以下。另六個 MatMul 權重經轉置後逐值相符，27 組未合併的 BN 參數與統計均找到唯一相符位置。這是張量內容的核對，沒有執行上游程式或反序列化 PyTorch 物件。
- [原始檔案的靜態欄位](provenance.json)記錄單類、3 層、3 個錨點、每錨框 6 個輸出。模型結構設定名為 `yolov5s_v2_RFEM_MultiSEAM.yaml`。epoch 已是 −1、training_results 已清空，未找到 train、train_v2、val_v2 或兩份資料 YAML 的路徑字串。設定檔名稱不能還原實際的訓練樣本名單。
- 本機重測遵守統一協定，和作者的驗證範例有差異。原始 [widerface_pred.py L90–L125](https://github.com/Krasjet-Yu/YOLO-FaceV2/blob/29bab8b31507c39ac61665a77334103215604d99/widerface_pred.py#L90-L125) 做等比例補邊，註解有 448 × 640 矩形輸入，座標還原後取整。[預設參數 L152–L158](https://github.com/Krasjet-Yu/YOLO-FaceV2/blob/29bab8b31507c39ac61665a77334103215604d99/widerface_pred.py#L152-L158) 為 imgsz 640、分數 0.02、NMS IoU 0.5。本機固定 640 × 640，保留浮點座標，主測分數 0.05、NMS IoU 0.4，另測分數 0.005。這些差異使得直接引用作者表格來驗收本機輸出並不可靠。

### 不同版本的預訓練檔

核對[作者 README 的四個連結](https://github.com/Krasjet-Yu/YOLO-FaceV2/blob/2c125edc693a2fbb9d225a023a9514abef9ecb59/README.md#L53-L59)與兩次實際釋出。下表來自[檔案靜態檢查](preweights.json)，不代表 v2.1 的推論成績。相同卷積數僅計算 v1.0 best.pt 中有完整原始 fp16 陣列也出現在另一個檔案內的層數，未計 BN 和後續合併。

| 來源 | 儲存的結構設定 | 步幅 | 每錨讀出數 | 與 best.pt 相同的卷積陣列 |
|---|---|---|---:|---:|
| [v1.0 best.pt](https://github.com/Krasjet-Yu/YOLO-FaceV2/releases/download/v1.0/best.pt) | yolov5s_v2_RFEM_MultiSEAM.yaml | 4、8、16 | 6 | 98 / 98 |
| [v2.1 N](https://github.com/Krasjet-Yu/YOLO-FaceV2/releases/download/v2.1/yolo-facev2n-preweight.pt) | yolov5n_face.yaml | 8、16、32 | 6 | 0 / 98 |
| [v2.1 S](https://github.com/Krasjet-Yu/YOLO-FaceV2/releases/download/v2.1/yolo-facev2s-preweight.pt) | yolov5s_v2.yaml | 8、16、32 | 6 | 35 / 98 |
| [v2.1 M](https://github.com/Krasjet-Yu/YOLO-FaceV2/releases/download/v2.1/yolo-facev2m-preweight.pt) | yolov5m_face.yaml | 8、16、32 | 6 | 0 / 98 |
| [v2.1 L](https://github.com/Krasjet-Yu/YOLO-FaceV2/releases/download/v2.1/yolo-facev2l-preweight.pt) | yolov5l_face.yaml | 8、16、32 | 6 | 0 / 98 |

v2.1 S 與 [v1.0 preweight.pt](https://github.com/Krasjet-Yu/YOLO-FaceV2/releases/download/v1.0/preweight.pt) 逐位元組完全相同，兩者均為 14,374,367 bytes，SHA-256 為 `fd640aefd5168488da94f77eab587961dc6ccd74068a1a1ebb8346270030a287`。其與 best.pt 相符的 35 組卷積均位於 model.0 至 model.9，共 4,201,856 個 fp16 值。作者的 [train.py L82–L108](https://github.com/Krasjet-Yu/YOLO-FaceV2/blob/29bab8b31507c39ac61665a77334103215604d99/train.py#L82-L108) 會載入相容參數並先凍結 model.0 至 model.8，[L250–L254](https://github.com/Krasjet-Yu/YOLO-FaceV2/blob/29bab8b31507c39ac61665a77334103215604d99/train.py#L250-L254) 在 epoch 50 開放梯度。實際執行計畫仍未知。共享陣列不能反推出精確訓練過程，也不表明兩圖完全相同。未找到共享陣列也不足以證明資料或模型獨立。

v1.0 best.pt 的 95 個 BN `num_batches_tracked` 靜態值中，48 個為 1、47 個為 0。這些值無法可靠回推批次數、訓練張數或切分。沒有根據新版預訓練檔推斷本次檢查點的 WIDER 選模或泛化。

## 2　同一標籤下有兩套不同資料配方

| 線索 | 可核對的內容 | 證據界限 |
|---|---|---|
| [論文 §4.1](https://arxiv.org/pdf/2208.02019#page=11) | 作者敘述以 WIDER train 訓練，在 validation 與 test 評估。 | 無本次 best.pt 的雜湊和實際圖片 ID。 |
| [v1.0 說明 L38-L58](https://github.com/Krasjet-Yu/YOLO-FaceV2/blob/29bab8b31507c39ac61665a77334103215604d99/README.md#L38-L58) 和 [WIDER_FACE.yaml](https://github.com/Krasjet-Yu/YOLO-FaceV2/blob/29bab8b31507c39ac61665a77334103215604d99/data/WIDER_FACE.yaml#L1-L9) | 訓練示例使用 WIDER_FACE.yaml 的 train.txt 和 val.txt。| YAML 註解的 118287 與 5000 不符合 WIDER 的實際張數。示例不是已發布權重的執行記錄。 |
| [convert.py L78-L117](https://github.com/Krasjet-Yu/YOLO-FaceV2/blob/29bab8b31507c39ac61665a77334103215604d99/data/convert.py#L78-L117) 和 [voc_label.py L62-L73](https://github.com/Krasjet-Yu/YOLO-FaceV2/blob/29bab8b31507c39ac61665a77334103215604d99/data/voc_label.py#L62-L73) | 分別讀取 train、val 官方標註，從同一個序列編號，寫入各自的清單。略過零臉圖和標為無效的臉。 | 共用圖庫路徑或連續編號本身不能證明訓練混用。 |
| [另一份 FACEV2.yaml L1-L2](https://github.com/Krasjet-Yu/YOLO-FaceV2/blob/29bab8b31507c39ac61665a77334103215604d99/data/FACEV2.yaml#L1-L2) | 指向 WIDER train_v2.txt，註記 16,102 張，並以 FDDB val_v2.txt 的 2,845 張驗證。 | 這個數字與跳過零臉後的完整 train+val 完全相同。未取得 train_v2.txt 或實際執行參數，不能確定該檔曾用於這份權重。 |
| [train.py L98-L99](https://github.com/Krasjet-Yu/YOLO-FaceV2/blob/29bab8b31507c39ac61665a77334103215604d99/train.py#L98-L99)、[L353-L411](https://github.com/Krasjet-Yu/YOLO-FaceV2/blob/29bab8b31507c39ac61665a77334103215604d99/train.py#L353-L411) | 訓練及驗證分別使用 YAML 的 train、val 路徑，並以驗證指標所得 fitness 選最佳版本。 | 若用第一套設定，WIDER val 可能參與選模；若用第二套，FDDB 可能參與選模，WIDER val 可能納入訓練。 |

兩個 YAML 同見於 [2022-08-07 的原始提交](https://github.com/Krasjet-Yu/YOLO-FaceV2/commit/4b63e3bb85de3049aff4c012c7f40f41d0051e75)，早於 v1.0 資產發布。核對[官方 WIDER 分割](https://shuoyang1213.me/WIDERFACE/)的本機標註包摘要 `c7561e4f5e7a118c249e0a5c5c902b0de90bbf120d7da9fa28d99041f68a8a5c`。訓練清單 12,880 張，其中 4 張零臉。驗證清單 3,226 張，其中零臉圖 0 張。套用轉檔程式的圖像條件後，得到 \(12,880-4+3,226=16,102\)。這是風險線索，不能推出實際使用名單或判定不當行為。

要將 WIDER 驗證結果升格為嚴格的模型比較，需取得和 best.pt 可關聯的訓練及選模檔案雜湊、圖片名單、指令及訓練紀錄。另一種確認方式是獨立從可信的訓練集重訓，確保未使用驗證圖片擬合，然後送官方隱藏測試。沒有這些資料前，應另列未參與開發的外部評估。

## 3　授權與發表界限

- 作者在 [issue 13 的回覆](https://github.com/Krasjet-Yu/YOLO-FaceV2/issues/13#issuecomment-1225927484)與 [v1 README L141](https://github.com/Krasjet-Yu/YOLO-FaceV2/blob/29bab8b31507c39ac61665a77334103215604d99/README.md#L141)將**程式碼**描述為 MIT。未找到明確涵蓋兩個已訓練模型檔再散布權的獨立條款。應分開處理程式碼、資料集和模型檔的權利。
- WIDER 影像遵循[官方資料使用規範](https://shuoyang1213.me/WIDERFACE/)。本工作只發布研究程式、來源連結、雜湊和彙總表。原始影像、權重、每圖輸出及 ZIP 檔未列入發布物。授權狀況需另行查核。
- 本頁的 YOLO-FaceV2 表現屬於外部既有權重。任何自研算子的增益需以同一張圖、同一來源權重、相同候選預算作配對消融。不同門檻的差值亦須與同門檻原始圖分開。
