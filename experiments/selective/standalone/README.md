# 建置與驗收 Face Cert 離線包

[使用說明](../../../reports/selective/standalone/README.md) · [工具壓縮檔](../../../reports/selective/standalone/face-cert-offline.zip) · [逐例驗收](../../../reports/selective/standalone/smoke.json) · [發行檢查](../../../reports/selective/standalone/release.json)

一般使用者只需要解壓發行包。下列流程供維護者在有完整原始權重的專案環境重建。全部檔案只由本機取得，沒有下載或散布模型的步驟。

## 執行順序

```sh
.venv/bin/python -m experiments.selective.standalone.build
.venv/bin/python -m unittest -v experiments.selective.standalone.test_standalone
.venv/bin/python -m experiments.selective.standalone.smoke
.venv/bin/python -m experiments.selective.standalone.release
```

若已備妥最終學生權重 `data/selective/compact/slim1.onnx`，在 `build`、`smoke`、`release` 三條命令後各加 `--student`。未提供此旗標時，學生只驗證 `check.onnx`、`full.onnx` 及本機產生的一個合成案例。若最終學生的結構與既有範本完全一致，重新建置的包會相同。`smoke --only yunet yolo8n yv2` 可快速驗證指定案例，不更新正式報告。

## 檔案與保證

1. [build.py](build.py) 直接擷取已封存的數值函數。匯入路徑改為包內相對模組，編譯器只抽出操作記憶體內模型的段落。`runtime.py` 和 `schema.py` 是包內程式碼的來源，獨立入口由建置器產生。壓縮檔固定檔名順序、日期與權限。`bundle.json` 列出封裝摘要、可執行程式碼摘要和每個模組摘要。
2. [schema.py](schema.py) 先檢查所有外部張量入口，再交給 ONNX 檢查器。結構摘要綁定運算、常數、輸入輸出及可替換張量位置。核對位置時不使用權重值推斷架構。解碼常數、DFL 固定期望濾波器和通道選擇器也被綁定。
3. [runtime.py](runtime.py) 從原始模型提出、核驗並折疊校正。完整拒絕時直接保留輸入位元組。證書綁定原始檔與預期輸出的摘要，另記錄程式碼摘要。核對前後結構完全一致才可落地。`apply` 和 `run` 採排他方式寫入，正常的檔案寫入失敗會清除本次已建立的檔案。兩個檔案的寫入不具備跨檔交易保證，程序突然中斷後須重新核對。
4. [smoke.py](smoke.py) 為每個案例建立只含執行檔和一個匿名來源模型的新目錄，以 `python -I -B` 啟動 [隔離程序](isolate.py)。在首次匯入套件前安裝 CPython 稽核鉤子，限制套件與標準函式庫目錄之外的檔案存取，拒絕 socket 與子程序事件。每一例都測試錯架構、正確產生、從原始權重重新核驗及相鄰證書阻止重複套用。獨立程序結束後，外部驗收器才以原始專案程式比對完整數值證書與輸出 ONNX 位元組。這是針對 CPython 稽核事件的檢查，無法取代作業系統沙箱。
5. [release.py](release.py) 再以 `python -I -B -S` 排除一般 site-packages，暫時連結指定的五個本機依賴，檢查各架構代表的實際輸出和再次驗證。驗收器同時執行 [單元測試](test_standalone.py)，重新解開成品核對四個檔案的內容。只將命令工具、使用說明、依賴版本、模組清單放入發行 ZIP。

合成案例 `clean` 會在維持真實 YOLO-FaceV2 結構與解碼常數的條件下，以獨立隨機值完整替換 285 個可學張量。`synthetic_slim`、`synthetic_v6`、`synthetic_v7` 明確建立可通過幾何判定的合成頭，以驗證原本可能完全沒有更新的折疊分支。這些案例分開計數，不能用來增加主組接受率或佐證真實定位精度。

使用時保留 [原始校正證書的適用條件](../../../reports/selective/cert/README.md)。離線包核對原本的局部參考證書，沒有重跑額外的全凸包分析，也沒有讀取影像或進行推論。
