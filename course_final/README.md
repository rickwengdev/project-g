# 期末專題：各種方式對一個神經網路的影響

主角是從零訓練的人臉偵測 CNN，小型時序分類網路的實驗為輔。三樣東西：書面報告、簡報、示範程式。

| 項目 | 位置 | 說明 |
|---|---|---|
| 書面報告 | https://claude.ai/artifact/SLEdnLdyPx2wUvCpqYzb59 | 7 章加 5 個附錄，11 張圖。可在頁面上直接修改，再匯出成 Word 或 PDF |
| 報告的 PDF | `report.pdf` | 從上面那份匯出，A4 共 22 頁。改過線上版之後要重新匯出 |
| 簡報 | https://claude.ai/artifact/KmJ4GyCjPFPtFAUosX5J2V | 18 張，每張有講稿備註。可匯出成 PowerPoint 或 PDF |
| 簡報的離線版 | `slides.html` | 用瀏覽器開啟；列印成 PDF 時一張一頁 |
| 數據圖檔 | `figures/` | 31 張 PNG：28 張實驗數據圖、3 張結構圖（附錄 B 的任務清單除外），總覽在 [figures/README.md](figures/README.md) |
| 畫圖的程式 | `figures.py`、`repair_where.json` | 直接讀結果檔畫圖，需要 Chrome 或 Chromium。後者是 5.3 節分組表的數字，由本機的原始裁切紀錄彙整 |
| 小網路的示範程式 | `demo.py`、`demo_result.json` | 單一檔案，筆電 CPU 約 2 分半鐘跑完 |
| 小網路的補充實驗 | `ablation.py`、`ablation_result.json` | 報告附錄 A 的程式與結果，約 5 分鐘。資料讀自專案的 `data/universal_delta/unseen/` |
| 示範用的資料 | `data/`（不在版本庫裡） | 四個公開的 UCR／UEA 時間序列分類任務。版本庫忽略所有 `data/` 資料夾，準備方式見「執行示範程式」 |
| 上一版 | `report_v1_small_network.pdf`、`slides_v1_small_network.html` | 只寫小網路的舊版，留作備份 |

專案裡另有一份 8 頁的報告 `final/Project-G.pdf`，由 `paper.py` 產生，寫的是同一個 CNN，重點放在召回率與誤報。這個資料夾的報告沒有取代它。

## 報告的結構

1. 前言：三類方式（訓練時、推論時、訓練後），以及每一種方式對應的深度學習概念
2. 主角：人臉偵測 CNN（資料、網路、損失與訓練、計分方式）
3. 訓練時的方式：FPN（架構的歸納偏置）、CIoU（損失函數的設計）、Mosaic（資料增強）、多訓練 96 輪（過度擬合與泛化，含訓練曲線）
4. 推論時的方式：六視角融合（測試時增強與集成）、獨立資料上的驗證。分數門檻與近照的細節在附錄 D
5. 訓練後直接改權重：小網路上的剪枝與修復（模型壓縮與知識蒸餾），換混合層與投票（歸納偏置與集成）
6. 討論、回到深度學習的幾個概念、限制
7. 結論

## 數字的來源

- 人臉偵測 CNN（第 2 到 4 節）：`reports/course/cnn_v2/` 的 JSON 檔。四組消融是 `*_eval.json`，續訓是 `long/`，融合與獨立驗證是 `consensus/`，第一代是 `reports/course/cnn/eval.json`。圖 3 的訓練曲線讀自 `long/training.json`。這些結果是在另一台有 NVIDIA GPU 的機器上跑的，模型權重不在版本庫裡，這份報告沒有重跑，只讀結果檔。
- 小網路（第 5 節與附錄 A）：`reports/operator_routes/` 的 `repair_audit/result.json`、`referee/repair_intercept.json`、`interchange/confirm.json` 與 `interchange/where.json`，以及本資料夾的 `ablation_result.json`。
- 第 6 節引用的框畫法校準（AP75 從 19.3% 到 64.8%）：`reports/box_convention/README.md`。

## 執行示範程式

在專案根目錄執行：

```bash
.venv/bin/python course_final/demo.py
```

`course_final/data/` 不在版本庫裡。裡面的四個檔案是 `data/universal_delta/unseen/` 中同名檔案的複本，那個資料夾由 `experiments/universal_delta/unseen.py` 從公開的時間序列分類資料庫下載並整理。資料準備好之後複製過來：

```bash
mkdir -p course_final/data && cp data/universal_delta/unseen/{CricketX,EOGHorizontalSignal,ElectricDevices,Libras}.npz course_final/data/
```

需要 Python 3.12、PyTorch 與 NumPy。程式會訓練 36 個小網路，印出兩張表：剪枝後四種修復方式的比較，以及三種混合層的比較與投票結果。隨機種子固定，重跑會得到相同的數字。它是為說明重寫的精簡版，只用 4 個任務，數字和完整實驗不同，趨勢一致。

## 交出去之前要自己補的

- 簡報封面的 `[作者]`。
- 報告附錄 E「AI 工具使用說明」，依實際需要調整。
