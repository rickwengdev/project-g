# 固定定位權重的跨域排序實驗

[主報告](../../reports/robust/README.md)　[互動表](../../reports/robust/comparison.html)　[全數據](../../reports/robust/tables.md)　[前輪幾何設計](../direction/README.md)

本輪只處理人臉偵測。原有名單與估齡模式不變。所有新版本使用不輸出五點定位的 SCRFD-34G。請僅使用有權處理的影像與模型。以下指令假設本機已有對應權重。

```sh
./face --coreml detect ~/Pictures/group.jpg --backbone scrfd34plain --variant motion
./face --coreml detect ~/Pictures/group.jpg --backbone scrfd34plain --variant robust
./face --coreml detect ~/Pictures/group.jpg --backbone scrfd34plain --variant protected
./face --coreml detect --camera 0 --backbone scrfd34plain --variant robust
```

| 參數 | 模型與用途 |
|---|---|
| `original` | 原版 SCRFD-34G |
| `balanced` | 上輪中心修正加尺寸排序 |
| `motion` | 原分類權重加固定的方向敏感中心平移 |
| `rank_only` | 新排序權重加原版框，用於消融 |
| `robust` | 主模型。方向敏感中心平移加跨域排序 |
| `protected` | 探索版。限制大臉分數漂移並保留部分尺寸先驗 |

## 研究設計

1. [訓練特徵](cache.py)取自三個共享卷積的中心 256 通道和上下左右均值減中心。訓練快取保存原分數超過 0.015 的格點，以 FP16 存特徵。這項截斷與精度折衷只影響擬合及開發。驗證消融對所有格點作 FP32 投影，部署直接執行原來的 3×3 卷積。
2. [學習程式](learn.py)先用原始分類分數配合固定中心修正做 NMS。每張圖保留所有正例及最高分的至多 40 個負例。先扣除特徵中可由原 logit 和常數解釋的成分，再學同域內的配對殘差。主模型提高空白圖片和高分誤報的抽樣權重，將比對品質高低的正例納入排序，並加入兩域條件均值差的懲罰。實際訓練和開發資料由[抽樣程式](data.py)載入。
3. [第一次選擇](selection.py)偏向較強排序，較大的臉受損。因此[第二次開發選擇](strata.py)納入 10、25、50 像素三個高度子任務，要求相對純幾何版每組 AP 退步不超過 0.02 個百分點、UFDD 開發 AP 不退步、無臉圖誤報數不增加。最後採用高度權重 0.35、增益 0.15。所有主要消融在相同增益比較，不分開調參。
4. [匯出](head.py)把通道投影直接摺入分類核和偏置，前輪的方向回歸卷積逐位元保持一致。訓練與診斷的特徵輸出不會出現在部署圖。格點位置與尺寸可保持一致，NMS 的保留結果仍隨分數變化。
5. [完整消融](finalize.py)含 16 組 G/H/Q/D 全因子對照、原版、純幾何和七個額外對照。G 切換推論時的中心平移，H 切換額外的困難負例抽樣與加權，Q 切換品質加權與正例內排序，D 切換 WIDER 單域與雙域穩健訓練。關閉 H 時仍保留每圖最高 40 個負例。D 同時改變資料和目標，`pooled` 另比較等權雙域訓練。關閉 G 時未重新標記訓練對。
6. 公開 WIDER 結果出來後，另設計[大臉保護投影](protect.py)，在兩域可靠正例特徵上估計二階矩並收縮排序方向，再加回尺寸項。這個版本另用一批影像評估，未替換主模型。兩次試驗均在取得盲測成績前以雜湊固定各自的權重、判定和樣本。
7. [評分](evaluate.py)沿用含端點的 IoU 0.5、每張圖的單一最大匹配、忽略框、全域正規化和 1,000 個分數門檻。配對重抽 4,000 次，WIDER 以事件類別為單位，其餘以影像為單位。每表列逐一雙側區間及 Bonferroni 同時單側下限。主要模型和參考權重各自直接推論，格點消融以共同診斷輸出重算，並核對與實際推論相差不超過 0.01 點。外部整體 AP 另以全域排序交叉核對。

## 重現

支援 Apple Silicon、Python 3.12、curl 與 Xcode Command Line Tools。完整過程需取得適用的研究資料和[模型權重](../frontier/assets.json)，留意各自使用條款。重建會在 `data/robust/rebuild.*` 建立 HEAD 的隔離快照，沿用舊資料或重新取得，避免覆寫原始研究結果。舊模型的重建包含多次完整推論，需要預留磁碟和運算時間。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
./experiments/robust/reproduce.sh --from-scratch
```

有前一輪本機快取時，可以不帶參數重建，或加 `--snapshot-only` 檢查工作目錄是否隔離。若只想核對本次已有的輸出與封存記錄，請執行以下指令。

```sh
.venv/bin/python -m unittest -v experiments.robust.checks
.venv/bin/python -m experiments.robust.diagnostics
.venv/bin/python -m experiments.robust.report
node experiments/robust/check_view.mjs
```

盲測使用 [Open Images V5 validation](https://storage.googleapis.com/openimages/web/download_v5.html) 的 Human face 類別和 [UFDD-384](https://huggingface.co/datasets/hieupth/ufdd_384) 的未用樣本。Open Images 排除含 GroupOf、Depiction、Inside 標記的臉部圖片，正負例須經人工核實且與有無框一致。這是本機子集協定。UFDD 依 384×384 單位方框座標還原。排除位元完全相同的影像無法排除重新編碼、相似照片及預訓練重疊。沒有送出官方 WIDER 隱藏測試，舊分支的送評 ZIP 只對應舊模型。
