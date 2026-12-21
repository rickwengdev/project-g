# Project G | 少量標註的人臉框校準

這個資料包供重現研究。每份規則是四個人臉框偏移統計和來源模型識別碼，不含影像、身分資料、逐張標註或權重。請搭配同版本 Project G 與符合來源條件的模型，遵守各自的授權。不同框定義下可能退步。這些檔案不適合當作任意來源的預設值。

## 使用既有規則

檔名由資料來源、模型代號和使用的初測標註圖數組成。AFW 與 PASCAL 採用修訂標註。mmd 代表 Medical Mask，oi 代表 Open Images。每個來源有 16 與 64 張兩個版本。以下指令從 Project G 根目錄執行，路徑請對應本機照片與解壓目錄。

```sh
./face detect photo.jpg --box-rule rules/pascal-y7-16.json
./face --coreml detect --camera 0 --box-rule rules/pascal-y7-16.json
```

規則會載入它所對應的原版骨幹。不要再疊加另一套幾何修正。相機只會在明確指定時開啟。這是同一張圖上的多臉偵測，不做身分辨識或年齡推論。

## 從自己的標註建立規則

用 JSONL 檔案，每行一張圖。下例是格式示意。座標為解碼後的原始像素，順序為左上角 x、y、寬、高。場景代號可省略，同一個場景的連拍請使用同一代號。

```json
{"image":"a.jpg","boxes_xywh":[[110,58,90,105],[240,60,64,75]],"scene":"indoor-01"}
{"image":"b.jpg","boxes_xywh":[],"scene":"outdoor-02"}
```

```sh
./face calibrate-boxes labels.jsonl --backbone y7 --method direct --out local-rule.json
./face detect another.jpg --box-rule local-rule.json
```

- 圖片路徑以標註檔所在目錄為基準。程式只讀本機輸入。校準與驗收要分開，避免同一人臉、場景或連拍在兩邊重複。
- 預設 direct 使用高於或等於 0.4 分數、最短邊至少 1 像素的人臉，以 0.45 互為最佳 IoU 的配對估計中心和對數尺寸偏移的中位數。有效配對少於四組時保留原狀。
- presence、projection、certified 以場景為單位處理偏移，至少需要 8 個有配對的不同場景。presence 檢驗是否有偏差，通過才用直接中位數。projection 取中位數區間內最接近零的向量。certified 要求整個場景中位數向量在四軸區間內有正的平方誤差改善。最後兩個方法可能過於保守。三者都未保證 AP 改善。
- 只調整 NMS 之後的座標。候選名單及分數維持原值，執行時仍有逐框的 CPU 開銷。輸出的 JSON 含狀態與有效配對數。拒絕時使用零修正。已有同名檔案時不覆寫。
