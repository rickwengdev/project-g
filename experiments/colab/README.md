# Project G 的 Colab 聯合訓練

[實驗報告](../../reports/colab/README.md)　[配對結果](../../reports/colab/tables.md)　[驗收規則](protocol.json)

這是單骨幹、固定 640×640 輸入的人臉偵測分支。沒有身分向量、登錄相片或估齡網路。第一次使用需要在自己的電腦登入 Google，且要有適用的計算額度和研究資料使用權。

## 已有模型時

從專案根目錄執行。選用的 `joint` 調用本機已驗證的 `data/colab/gpu.onnx`，不會連線至 Colab 或消耗雲端額度。省略 `--coreml` 時由 CPU 執行。

```sh
./face --coreml detect ~/Pictures/group.jpg --backbone scrfd34plain --variant motion
./face --coreml detect ~/Pictures/group.jpg --backbone scrfd34plain --variant joint
./face --coreml detect --camera 0 --backbone scrfd34plain --variant joint
```

## 五個研究方向

| 方向 | 這輪實作 | 能驗證的範圍 |
|---|---|---|
| 端到端微調 | [PyTorch 計算圖](graph.py) 匯入六輸出 SCRFD-34G，起始權重為上輪純定位版，允許梯度穿過特徵提取、金字塔、分類與回歸 | 匯出後檢查實際改變的初始化張量，並比較公開與留出 AP |
| 非線性算子 | [ContrastGate](train.py) 使用 256 通道特徵及相對 3×3 區域均值的局部對比，透過 SiLU 與 sigmoid 閘門估計每個候選框的分數殘差 | 這是訓練期品質教師，部署圖沒有多出非線性層 |
| 跨域梯度衝突 | 每步分別計算 WIDER 和 UFDD 梯度，以原始內積判斷是否衝突，負值時各自扣除對另一梯度的反向分量，再平均與裁剪 | 記錄每步的損失、裁剪前範數和餘弦。發生衝突不等同證明投影能增加 AP |
| 蒸餾和多分支 | 固定初始模型提供位置及分數參照。線上教師先用真值更新，再將預測分數引導學生。分類與回歸共用的 3×3 卷積加入可學習中心與四鄰平均路徑 | 線性分支合併到同一個卷積核。非線性教師只透過蒸餾傳遞訊號，不會精確摺疊 |
| 固定預算搜尋 | 搜尋三個特徵層的第二個共享卷積，膨脹率為 1、1、1 或僅單一層改成 2，維持核形狀與輸出空間尺寸 | 四個候選的權重共享、參數數目及卷積 MAC 相等。這是局部搜尋，尚未涵蓋骨幹深度或寬度 |

每個訓練步對兩個域各取四張圖，各域無放回取樣。先依初始模型的最高分 512 個候選與真值計算 IoU，對高分誤報、正例及同圖相近分數的正負配對施加損失，另以回歸殘差、教師目標及相對預訓練輸出的偏移作正則化。此處是 NMS 前的候選層監督，跟驗收的一對一命中規則不同。使用 AdamW，骨幹、預測頭和分類層分別採 2×10⁻⁷、2×10⁻⁶、10⁻⁵。若要量化非線性教師與梯度投影各自的貢獻，需用相同資料次序和固定拓撲另外訓練對照組。

## 連線與重跑

本機採 [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) 獨立環境。以 `colab version`、`colab usage` 及 `colab sessions` 核對版本、餘額和使用中的工作階段。首次執行需要本人在 Google 網頁檢查權限，並將一次性授權碼輸入本機終端機。請勿將憑證加入專案。可用 `colab logout` 清除 CLI 在本機儲存的登入狀態。

本輪沿用[前輪研究快取](../robust/README.md)，需要原始研究資產、固定幾何模型、分割及先前的評測資料。若從零開始，先依前輪說明重建。正式重跑請使用獨立工作目錄並保留原有封存檔，避免混用不同模型或覆寫已保存的測試結果。新環境需另外安裝相容的 PyTorch，本機測試在 Python 3.12 進行。伺服器端 PyTorch 版本以訓練記錄為準。

```sh
.venv/bin/python -m experiments.colab.prepare
.venv/bin/python -m experiments.colab.panels
.venv/bin/python -m unittest -v experiments.colab.checks
```

`prepare` 在未追蹤的 `data/colab` 產生訓練包，只包含兩個程式檔、公開擬合及開發集的標註、初始回歸頭。遠端自行下載指定版本的公開模型和資料封存檔並核對 SHA-256。不掛載 Drive、不傳送私有名單、測試分數或整份儲存庫。

下列啟動指令會使用付費運算單位。每次建立一個以時間命名的 T4 工作階段，取回模型及摘要後停止。若電腦失去連線，請以 `colab sessions` 檢查此次工作階段，必要時只停止該名稱。一般的網路斷線或強制關機可能使清理程序未執行。GPU 型號與服務時間取決於 [Colab 資源分配](https://research.google.com/colaboratory/faq.html?hl=en)。

```sh
./experiments/colab/launch.sh
.venv/bin/python -m experiments.colab.audit
.venv/bin/python -m experiments.colab.benchmark controls
.venv/bin/python -m experiments.colab.ablation capture
.venv/bin/python -m experiments.colab.benchmark seal
.venv/bin/python -m experiments.colab.benchmark run
.venv/bin/python -m experiments.colab.ablation restore
.venv/bin/python -m experiments.colab.ablation report
.venv/bin/python -m experiments.colab.timing
.venv/bin/python -m experiments.colab.report
```

## 評分界線

公開 WIDER 驗證已用於多輪研究。兩批額外留出圖片分別取自 [Open Images V5 validation](https://storage.googleapis.com/openimages/web/download_v5.html) 及 [UFDD-384](https://huggingface.co/datasets/hieupth/ufdd_384)，依固定種子和內容雜湊排除先前用過的檔案。前者取人工核實有臉、無臉各 384 張。後者取未用圖 768 張。資料來源早已在研究中出現，內容雜湊不能排除重新編碼或預訓練重疊。使用者可從程式與結果核對本機測試設計，沒有第三方保管或官方隱藏集分數。所有新分數只用於驗收，不反向選擇檢查點。

## 原始感受野、蒸餾與分層權重對照

[診斷報告](../../reports/colab/README.md)　[完整對照](../../reports/colab/diagnosis.md)　[離線互動圖](../../reports/colab/comparison.html)

感受野變動集中在步幅 16 的一層共享 3×3 卷積。膨脹率 2 使取樣位置在中心兩側跳一格，卷積的九個取樣點不變，但跨距由三格變成五格。淺層與深層仍用膨脹率 1。文中的 111 與 121 分別是步幅 8、16、32 三層的膨脹率序列。

| 版本 | 權重 | 推論時膨脹率 | 用途 |
|---|---|---|---|
| `motion` | 純定位版初始化 | 111 | 匹配參考 |
| 僅改感受野 | 同上 | 121 | 確認預訓練權重遇到不同取樣位置的影響 |
| `joint` | 首輪用 121 聯合訓練 | 121 | 先前凍結的主要結果 |
| 還原感受野 | 仍用首輪 121 權重 | 111 | 固定學得權重後的推論干預 |
| `fixed` | 從同一初始化使用 111 重新訓練 | 111 | 量化完整架構選擇的影響 |
| `nodistill` | 111 重新訓練，取消蒸餾損失 | 111 | 識別此訓練項在 111 下的效果 |
| `guard` | 純定位版與固定架構重訓版分層插值 | 111 | 研究用候選，是否通過確認見 guard.json |

```sh
./face --coreml detect ~/Pictures/group.jpg --backbone scrfd34plain --variant fixed
./face --coreml detect ~/Pictures/group.jpg --backbone scrfd34plain --variant nodistill
./face --coreml detect ~/Pictures/group.jpg --backbone scrfd34plain --variant guard
```

三次訓練使用相同初始化、種子、影像順序、各域每步 4 張、256 步、優化器、梯度投影與線性分支。GPU 執行未保證位元級決定性。第三組依然計算教師，但學生損失不再含 0.8 倍的平方蒸餾項，教師輸出也不傳入梯度。該差異同時包含教師目標與懲罰強度的影響。這個對照無法隔離閘門內某個啟用函數，也無法直接推論 121 的教師效果。

[分類與框交叉診斷](mechanism.py) 只在診斷圖多輸出步幅 16 的另一套分數和框，對四種搭配獨立執行相同 NMS，再核對首尾兩組與原本單次推論的 AP。兩項平均貢獻各取兩種切換順序的平均。交互作用是在另一個訊號改變前後，切換同一訊號所產生的差別。交互作用不另加到兩項平均貢獻上。這是固定指定權重的反事實分析，不宜外推為所有骨幹的普遍定律。

[新選擇器](selector.py) 取原搜尋的各域 64 張開發圖，改看實際篩框後的 AP，再於後續各域 128 張檢查。開發時的臉高代理分組不能替代 WIDER 公開驗證集的官方難度索引。[分層插值](guard.py) 使用未參與這次搜尋的兩段開發資料，每段各域 160 張，分開做選擇與確認。每個權重組只嘗試保留 0%、25%、100% 的訓練更新。搜尋透過原始和新版輸出核的線性關係重算，實際候選經單獨匯出和同圖核對。每一個可部署版本均只使用一次前向傳播。

### 重建後續對照

這些命令以已完成首輪且保留原始封存的工作區為前提。使用乾淨的實驗副本，避免覆寫測試記錄。兩個 `launch.sh` 選項會各自使用一個有計費的 T4 工作階段，依序完成。每個控制工作階段使用獨立執行碼，取回權重並校驗雜湊。首次 111 工作階段因共用啟動腳本在執行中被改動，完成訓練後未能取回模型。該次輸出不計入比較。後續改用獨立執行碼重新訓練，兩組權重都通過校驗。其他命令只使用本機運算。若未取得模型與研究資料，不能只靠彙總檔重算推論。

```sh
export VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m experiments.colab.selector
.venv/bin/python -m experiments.colab.mechanism initial trained
.venv/bin/python -m experiments.colab.new_panel
./experiments/colab/launch.sh --fixed-topology
.venv/bin/python -m experiments.colab.controls fixed
./experiments/colab/launch.sh --fixed-no-distill
.venv/bin/python -m experiments.colab.controls nodistill
.venv/bin/python -m experiments.colab.guard
.venv/bin/python -m experiments.colab.recovery seal
.venv/bin/python -m experiments.colab.recovery run
.venv/bin/python -m experiments.colab.paired_checks
.venv/bin/python -m experiments.colab.ranking_check
.venv/bin/python -m experiments.colab.paired_timing
.venv/bin/python -m experiments.colab.report
.venv/bin/python -m experiments.colab.analysis_report
.venv/bin/python -m experiments.colab.dashboard
node experiments/colab/check_view.mjs
```

本輪先前檔名載入器曾將 `_val` 附加兩次，評分在產生數值前停止。以[修正收據](../../reports/colab/loader_fix.json)對應修正前後程式的 SHA-256，逐一驗證舊封存中的其餘輸入與未變動的預測檔。重跑如需建立新的封存，舊報告與修正收據必須留在原工作區，新實驗應另用空白結果目錄。
