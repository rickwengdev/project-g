# 方向敏感的人臉定位修正

[研究報告](../../reports/direction/README.md) · [互動比較](../../reports/direction/comparison.html) · [完整表格](../../reports/direction/tables.md) · [事先設定](protocol.json)

## 本機使用

以下指令沿用 `./face detect`，只執行單次多人臉框偵測。需使用已取得同意的影像及有使用權的模型。程式不讀取身分名單，不推論年齡。新版本均使用 `scrfd34plain`，此骨幹沒有關鍵點輸出。省略 `--coreml` 時只用 CPU。顯示門檻預設為 0.5，基準評測使用較低的預篩門檻來掃描完整 PR 曲線。

```sh
./face --coreml detect ~/Pictures/group.jpg --backbone scrfd34plain --variant original
./face --coreml detect ~/Pictures/group.jpg --backbone scrfd34plain --variant start
./face --coreml detect ~/Pictures/group.jpg --backbone scrfd34plain --variant geometry
./face --coreml detect ~/Pictures/group.jpg --backbone scrfd34plain --variant selected
./face --coreml detect ~/Pictures/group.jpg --backbone scrfd34plain --variant balanced
./face --coreml detect --camera 0 --backbone scrfd34plain --variant balanced
```

| CLI 選項 | 內容 |
|---|---|
| `original` | 原始 SCRFD-34G 無關鍵點權重 |
| `center` | 前一輪開發集選定的 85.522% 版 |
| `start` | 前一輪移除另一框幾何訊號的消融，Hard 85.576% |
| `geometry` | 第一版的位移與寬度修正，保留原始分類分數 |
| `selected` | 第一版，訓練開發集選定 |
| `balanced` | 第二版，公開驗證後固定的後續探索 |

現有預設值未變。硬體延遲以每次輸入一張已解碼的 BGR 圖量測，含長邊縮放、居中補邊、通道轉換、ONNX 推論、篩選、NMS、還原原圖座標。載入、編譯、解檔、讀取相機、畫框與儲存排除。每次只啟動一個版本。計時對四個版本輪替呼叫，每張圖的四個位置各使用一次。

## 算子如何運作

**輸入訊號。** 一個特徵格點有兩個候選框。每框只看自己的左上右下距離 L、T、R、B，另取兩個分類 logit。三個 stride 共享卷積權重。回歸距離先還原為原始卷積尺度。每個框使用自己的係數，兩框之間不交換距離。起點重建使用 [前輪 fit 規則](../single/center.py) 及 [原始消融](../../reports/single/scrfd34plain_center_ablation.json)。

**方向與尺度分離。** 用 (R−L)/2、(B−T)/2 表示框相對格點的帶符號偏移，用 (R+L)/2、(B+T)/2 表示半寬與半高。將真值與預測的中心差分兩軸，分別以半寬與半高正規化誤差。以 IoU 平方和相應軸長決定權重，經三輪穩健重加權脊迴歸。第一版對較粗特徵層及高信心框另加位移懲罰。先縮放方向無關的均值、分數與尺寸項，再套用水平及垂直增益。對四邊距加上 (−dx, −dy, +dx, +dy) 會平移中心並保留寬高。這裡的方向表示左右與上下偏移的正負號，沒有估測頭部朝向。

**分開檢驗排序。** 第一版先在開發集依三組原圖高度 AP50 選擇位置參數，再試兩軸尺寸校正。以各組差值的最小值加 0.25 倍平均值計分，差值對照為原版和起點在各組中較高的 AP。排序候選必須在三組都高過這兩個對照才採用。最後品質係數為零，只保留相對於既有 logit 的尺寸殘差。因此 `rank_only`、`geometry`、`motion` 要一起閱讀。第二版移除位移懲罰、移除尺寸調整，排序係數從 0.1 改為 0.05，保留水平方向 1.2、垂直方向 1.0、方向無關項 0.8。這組選擇已看過第一版的 WIDER 驗證結果。

**等預算部署。** 以上運算在訓練時都是線性或仿射變換。以列向量的卷積響應 z = Wf + b 表示，輸出校正 Mᵀz + c 可以直接匯出成 W′ = MᵀW、b′ = Mᵀb + c。沿用[前輪圖結構核對](../single/audit.py)，只允許原有分類、回歸權重及偏置改變，還原這些初始值後整份模型必須與原版位元組一致。每張圖只有一個骨幹和一次推論。比較涵蓋相同網路參數和神經網路乘加次數，後處理的候選數、訓練成本和耗電量不固定。

## 資料與評分

- 只使用前輪無關鍵點的 1,024 張訓練擬合、1,024 張開發集。訓練在 WIDER FACE train 內進行，原版骨幹本身可能也用過該資料。初次切分已排除內容雜湊相同的照片。開發集的高度代理分組不是 WIDER 難度。
- 公開 WIDER 驗證集包含 3,226 張。採官方三個難度索引、含端點的 IoU 0.5、全域分數正規化和 1,000 個門檻。WIDER 公開評估沿用[專案既有實作](../frontier/wider_ap.py)。原版、起點、第一版、第二版及 YOLO 權重使用實際輸出。其他消融用起點可逆中心映射還原最高分大於 0.005 的格點，另套用各組投影。三組實際端點及第二版的 AP 重算差值都必須小於 0.003 個百分點。分數修正可能把低分框推過預篩門檻，因此未全量部署的消融視為近似。
- 對照 YOLOv5m-face 使用 [Mobilint 匯出](https://huggingface.co/mobilint/YOLOv5m-face) 及 [deepcam-cn 錨框](https://github.com/deepcam-cn/yolov5-face/blob/master/models/yolov5m.yaml)，依模型原始張量解碼信心分數乘類別分數。YOLO11m-face 使用[這份匯出](https://huggingface.co/astaileyyoung/yolov11m-face-onnx)。統一長邊縮放至 640 及補成正方形、預篩高於 0.05、最多 5,000 個框、0.4 NMS、最多 750 個輸出。YOLO 採 RGB/255 和 114 補邊，SCRFD 採 (RGB−127.5)/128 和黑邊。外部匯出不代表整個模型家族，YOLO11 的卷積統計不含注意力矩陣乘法。
- [第一份封存記錄](../../reports/direction/freeze.json) 固定模型、推論與評分程式，以及資料雜湊。外部測試用 [UFDD-384 鏡像](https://huggingface.co/datasets/hieupth/ufdd_384) 的驗證部分。WIDER 額外檢查採去重後既有順序第 7,169 至 9,216 張訓練圖。第二版在[另行封存](../../reports/direction/followup_freeze.json)後，於 UFDD 鏡像訓練部分亂序抽出 1,024 張獨立影像，以相同規則比較。抽樣排除與第一組 UFDD 及 WIDER train/val 位元組相同的影像。這不能排除重編碼近似圖、同一人物或外部預訓練重疊。標註由本機程式讀取，沒有第三方保管或認證。
- 盲測將無人臉圖片的檢出計為誤報。三個最小臉高對照組均可重疊，依標註影像尺寸決定。重抽 WIDER 事件類別或 UFDD 圖片，固定全域分數正規化。使用 4,000 次配對重抽，逐項給出雙側 95% 百分位區間，另按每張比較表的預先列入對手數和指標數對單側 95% 下限作 Bonferroni 校正。這項校正不涵蓋前輪實驗或公開集反覆開發造成的偏差。
- 官方隱藏測試依 [SCRFD 的 WIDER 輸出格式](https://github.com/deepinsight/insightface/blob/master/detection/scrfd/tools/test_widerface.py) 逐張生成名為 `事件/圖片.txt` 的結果。首行為相對圖片路徑，第二行為框數，後續每行為 x、y、寬、高、分數。只寫入本機，不含影像或人物識別資料。官方分數需要[主辦方評分](https://mmlab.ie.cuhk.edu.hk/projects/WIDERFace/WiderFace_Results.html)。

## 重現、封存與交叉核對

Apple Silicon Mac 需要 Python 3.12、curl 與 Xcode Command Line Tools。先確認有權使用 [WIDER FACE](https://arxiv.org/abs/1511.06523)、[UFDD 鏡像](https://huggingface.co/datasets/hieupth/ufdd_384) 及 [InsightFace 預訓練權重](https://github.com/deepinsight/insightface/tree/master/python-package)。模型、資料、逐張輸出及送評檔都留在本機 `data/`。完整重跑需要數 GB 空間並會長時間使用推論硬體。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
./experiments/direction/reproduce.sh --snapshot-only
./experiments/direction/reproduce.sh
```

[重建腳本](reproduce.sh) 把已提交的 HEAD 匯出到 `data/direction/rebuild.*`，不覆寫原有記錄。`--snapshot-only` 只核對工作目錄隔離。完整重跑可選 `--hidden-test` 產生官方測試預測，該選項不會傳送檔案。僅重現公開比較與盲測時不需下載官方測試。新工作目錄的 `data/direction` 保留其權重，請從該工作目錄以原虛擬環境的 Python 執行 `app.py`。分支上彙總報告的隨機種子與切分均可查驗，後續重跑無法重建首次未見分數的狀態。

### 本次記錄

- `12e7ef2` 事先指定第一版目標、資料切分、等算力定義和額外對照。[第一版封存](../../reports/direction/freeze.json) 對應 `9892554`。[第二版封存](../../reports/direction/followup_freeze.json) 對應 `cbe6b6c`。第二版在第一版公開集結果出來後、兩批有效盲測分數出來前固定。
- [標註格式修正](../../reports/direction/format_amendment.json) 對應 `7b85c53`。兩個 UFDD 分割都使用正規化座標。首次計分因沒有框達到像素高度門檻而中止。已將換算納入 [metrics.py](metrics.py)，新的封存清單會額外包含 [units.py](units.py)。[rescore.py](rescore.py) 從已有的雜湊收據核對預測檔，避免二次換算。[verify_results.py](verify_results.py) 會從同一批預測重新計算全部盲測數值，另以全域排序獨立核對整體 AP。公開報表最初漏掉產生器呼叫的括號，已修正，重新產出的 JSON 位元組相同。
- 原始封存記錄對應執行當下的 Git 版本。直接對目前的程式碼執行舊版 `blind.verify()` 會拒絕封存後有變動的讀取器。這是預期的完整性保護。[audit_freeze.py](audit_freeze.py) 使用歷史 Git 物件檢驗各版原始碼，並核對在本機的資料及模型。如果重新擬合，請使用隔離腳本產生新清單。儲存庫需要保留原始分支歷史，才能執行歷史查驗。
- 兩份盲測 JSON 使用 `selected` 指該表的候選版。第二輪 `followup_wider.json` 和 `fresh.json` 中，`selected` 是第二版，`first` 是第一版。CLI 的 `--variant selected` 固定代表第一版，`--variant balanced` 固定代表第二版。互動圖表已按所在組別轉譯名稱。

本機已有這次的模型和報告時可直接執行下列檢查。

```sh
.venv/bin/python -m experiments.direction.audit_freeze
.venv/bin/python -m experiments.direction.verify_results
.venv/bin/python -m unittest -v experiments.direction.checks experiments.single.checks experiments.frontier.checks test_project test_native test_portrait
.venv/bin/python -m experiments.direction.report
node experiments/direction/check_view.mjs
```
