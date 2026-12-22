# COCO 配對標註實驗與重現

[主結果](../../reports/paired_coco/README.md)　[離線報告](../../reports/paired_coco/index.html)　[評分拆解](../../reports/paired_coco/effects.md)　[第三份標註驗證](../../reports/paired_coco/triangle/README.md)

實驗分成兩項。第一項固定 COCO val2017 的 10 份偵測器候選框，用不同標註計算 AP50 與 AP75。第二項在 train2017 輪流保留一套標註作參照，完全不執行偵測模型。請從儲存庫根目錄執行。所有檔案位置依程式本身決定，可搬移整個目錄。

## 只看結果或核對數值

`reports/paired_coco/index.html` 直接用瀏覽器開啟。圖表與數字已內嵌，切換標註或模型時不需連網。若只轉寄 HTML，頁尾的原始檔連結需要另外附上檔案。入口可帶 `#pairs`、`#scores`、`#effects`、`#bounds` 或 `#third`。

下面兩個入口只需 Python 3.12 與 NumPy。參考版本為 NumPy 2.2.6。保留目錄結構，即可在離線環境執行。

```sh
python3 -B experiments/paired_coco/reproduce.py
python3 -B experiments/paired_coco/triangle/stats.py
```

- 第一個入口檢查 SHA-256、每類分數、模型差值、翻轉、重抽區間與停止決定。它重算 600 筆配對、80 組共用規則極值和相應的逐類選擇、64 個交換對照、方向檢查及 88 個中點差值區間。彙總重抽值在 [aggregates.zip](../../reports/paired_coco/aggregates.zip) 和 [midpoint_draws.zip](../../reports/paired_coco/midpoint_draws.zip)。檔案是可直接由 NumPy 讀取的數值陣列，全程關閉 pickle。
- 第二個入口從兩批匿名分組計數重建第三套標註的十二個同時區間及決策。分組使用三種輪替在同一影像上的充分統計量。統計量相同的影像合併，保留重數，不輸出檔名、照片、物件框或對應關係。
- 這些步驟能核對從彙總資料到決策的計算。從照片重做推論、重建候選框與真值配對、驗證逐影像重抽實作或重建人工對照，都需要另行取得原始檔。程式雜湊是內容一致性檢查，不能證明外部時間戳記。

## 實驗環境與測試

本次採用 Python 3.12.15、C++17、NumPy 2.2.6、SciPy 1.18.1、opencv-contrib-python 4.14.0.94、ONNX 1.24.0、ONNX Runtime 1.32.0、pycocotools 2.0.11、ijson 3.4.0.post0。資料與程式入口分離。已完成的本機環境可使用以下命令。

```sh
export PYTHONPATH=data/paired_coco/deps:data/paired_coco/triangle/deps
export VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest discover -s experiments/paired_coco -t .
.venv/bin/python -B -m experiments.paired_coco.audit --portable
.venv/bin/python -B -m experiments.paired_coco.midpoint verify
.venv/bin/python -B -m experiments.paired_coco.publication --check
.venv/bin/ruff check --no-cache experiments/paired_coco
```

有原始本機快取時還能跑 `python -B -m experiments.paired_coco.audit`。這會重核標註封存檔、250 份推論分塊、配對重抽檔與能達到上下界的逐類規則，並再次產生探勘摘要。沒有本機輸入時請使用上方的 `--portable`，它仍會匯入科學運算套件。完全不需這些套件的入口是 `reproduce.py` 與 `triangle/stats.py`。

選用的瀏覽器測試使用 Node.js 及 Playwright。若要用系統 Chrome，可設定 `CHROME_PATH`。省略最後一個輸出目錄可不保存畫面。

```sh
node experiments/paired_coco/check_ui.cjs
```

測試使用暫時的獨立瀏覽器，封鎖外部請求。若需更改報告說明，修改 `dashboard.html` 再執行 `python -B -m experiments.paired_coco.publication`。資料來源、實驗計畫、評分程式與報告模板各自分開。

## 從原始資料開始

**請在全新實驗目錄中執行。** 封存後的原始目錄保留全部鎖檔，程式會拒絕覆寫不同內容。將 `experiments/__init__.py` 和 `experiments/paired_coco/` 複製到空目錄的相同位置，不複製 `data/` 和 `reports/`。安裝上面列出的套件，確定可執行 `curl` 和 `c++`。完整推論預檢需要支援 Core ML 的 macOS。跨版本、跨硬體重做推論可能產生不同浮點結果及不同雜湊。

下列命令用 POSIX shell 語法。其預設是在本機執行。原始 COCO 資料約 1.08 GB、偵測模型約 498 MB，第三套標註另需下載約 408 MB。另需空間保存快取。

```sh
set -eu
export VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python3 -m experiments.paired_coco.sources models
for model in xnano xtiny xs xm v10n v10s v10m rt18 rt34 ytiny
do
  python3 -u -m experiments.paired_coco.runtime "$model" > "data/paired_coco/probe_$model.log"
done
python3 -m experiments.paired_coco.protocol freeze
python3 -m experiments.paired_coco.protocol acquire
python3 -m experiments.paired_coco.dataset
python3 -m experiments.paired_coco.predict freeze
python3 -m experiments.paired_coco.study freeze
python3 -m experiments.paired_coco.envelope freeze
python3 -u -m experiments.paired_coco.predict run
python3 -u -m experiments.paired_coco.study score
python3 -m experiments.paired_coco.analysis
python3 -m experiments.paired_coco.run_envelope
python3 -m experiments.paired_coco.audit
```

`predict run` 會核對已完成分塊的雜湊後續跑。原實驗補充規則在主評估開始後另行固定，以上命令把補充規則也提早固定。原始 `envelope.py` 讀取 JSON 後直接比較 tuple 和 list 會失敗。`run_envelope.py` 先檢查完整序列化結果一致，僅處理型別差異。請勿刪除既有鎖檔或手動改寫模型、數值或序列。

### 已看過主結果的補充分析

```sh
python3 -m experiments.paired_coco.followup freeze
python3 -u -m experiments.paired_coco.followup run
python3 -m experiments.paired_coco.resolution
python3 -m experiments.paired_coco.orientation freeze
python3 -u -m experiments.paired_coco.orientation run
python3 -m experiments.paired_coco.midpoint freeze
python3 -u -m experiments.paired_coco.midpoint run
python3 -m experiments.paired_coco.aggregates
python3 experiments/paired_coco/reproduce.py
```

`followup` 的反向交換採用相同配對並保留替換版的物件清單。`orientation` 控制位移大小。`midpoint` 量化兩個端點相對中點的分數差。這些分析的角色、規則與次序記錄在各自的鎖檔中。全部未參與原始停止決定。

### 以第三套標註驗證

```sh
python3 -m experiments.paired_coco.triangle.acquire freeze
python3 -u -m experiments.paired_coco.triangle.acquire fetch
python3 -u -m experiments.paired_coco.triangle.reader
python3 -m experiments.paired_coco.triangle.run freeze
python3 -u -m experiments.paired_coco.triangle.run score
python3 experiments/paired_coco/triangle/stats.py
python3 -m experiments.paired_coco.publication
```

此步重用先前 COCO 壓縮檔中的訓練標註。若下載中斷，等原下載程式退出後，改用 `python3 -u -m experiments.paired_coco.triangle.resume` 接續。它只處理固定的兩個公開標註檔，核對範圍、長度、可得的 SHA-256 或 ETag 及完整 ZIP。保留下載收據及分割雜湊。若第三方來源不再提供相同版本，先查證差異，不應自行換檔而沿用舊實驗名稱。

## 資料出處與範圍

資料網址、模型版本與校驗值見 [sources.json](sources.json)、[第三方標註清單](triangle/archives.json)、[下載收據](../../reports/paired_coco/downloads.json)。[Sama-COCO](https://www.sama.com/sama-coco-dataset) 和 [COCO-ReM](https://github.com/kdexd/coco-rem) 的使用方式以各自專案為準。模型與影像沒有附在彙總包中。評估和網路版本依照上方紀錄固定。
