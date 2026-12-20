# 從權重自適應到跨架構遷移

[結果](../../reports/adapt/README.md)　[互動比較](../../reports/adapt/comparison.html)　[可攜式轉換器](../../output/adapt/weight-transfer.zip)　[預先規則](protocol.json)　[凍結資訊](../../reports/adapt/freeze.json)

本輪只處理人臉偵測。部署維持單一骨幹、640 × 640、一張圖一次前向。從權重算校正參數、數值積分、求解投影及合併張量都在離線進行。驗收將「不改變神經網路算量」與「每張圖耗時相同」分開。相同的網路仍可能因候選數和 NMS 差異而有不同耗時。

## 執行

使用現有研究環境，從專案根目錄執行。預設行為不變，只有 `--camera` 指令開啟鏡頭。省略 `--coreml` 使用單執行緒 ONNX Runtime CPU。這個入口不讀名單，也不估計身分與外觀年齡。

```sh
./face --coreml detect ~/Pictures/group.jpg --backbone y7s --variant weight-base
./face --coreml detect ~/Pictures/group.jpg --backbone y7s --variant weight-only
./face --coreml detect ~/Pictures/group.jpg --backbone y7s --variant weight-transfer
./face --coreml detect --camera 0 --backbone y7s --variant weight-only
```

沒有完整訓練環境時，使用[獨立工具說明](PORTABLE.md)。解壓套件後執行 `python convert.py source.onnx --mode pure --out pure.onnx`。會依真正的輸入卷積值重新計算係數，檔名及雜湊只用於匹配結構和檢查一致性。程序不覆寫任何既有檔，也不下載資料。相容的結構仍須沿用相同的人臉分類與座標語義。測過的權重及影像不隨包附送。

| 代號 | 原始模型 | 主要地位 |
|---|---|---|
| y5n、y5s、yolo5m | YOLOv5-face | 原始權重 |
| y7s、y7 | YOLOv7-face | 原始權重 |
| yolo8n | YOLOv8-face | 原始權重 |
| yolo11n、yolo11s、yolo11m | YOLO11-face | 原始權重 |
| yolo12s、yolo12m | YOLO12-face | 原始權重 |
| scrfd05、scrfd05plain、scrfd1g、scrfd25、scrfd10、scrfd34、scrfd34plain | SCRFD | 原始權重 |
| yunet、retina50 | OpenCV YuNet、RetinaFace-R50 | 各一個架構系列 |
| y5p | 已剪枝 YOLOv5m-face | 衍生對照，不計家族投票 |
| yolo12l | 本輪額外取得的 YOLO12l-face | 額外權重，不當來源或主估計樣本 |

其餘舊權重的來源與驗證步驟見[上一輪方法](../l4/README.md)。新增權重來自 [mobilint 固定版本](https://huggingface.co/mobilint/YOLO12l-face/tree/282331ba7d2cce4024076ed1af4e24c88d5a01bf)，完整下載網址和摘要鎖定在 [core.py](core.py) 的 `URL` 和 `SHA`。新模型和 yolo12s 使用相同的輸出層布局，其餘卷積和網路深度可以不同。另一份 YOLO11m 重新匯出的模型經[逐張量比對](../../reports/adapt/prior/alternate_export.json)後排除。不同模型檔案不保證具有獨立的預訓練歷史。

## 共同座標與權重描述

每個步幅 \(8,16,32\) 有五個校正參數 \((d_x,d_y,u,v,\rho)\)。理想幾何將中心移動 \((d_xw,d_yh)\)，把長寬變為 \((w e^u,h e^v)\)。以門檻的 logit \(b\) 為支點，分數調整為 \(z'=b+(1+\rho)(z-b)\)，\(-0.1\le\rho\le0\)。單一 sigmoid 分數不會因斜率縮小而從門檻下移至門檻上。乘積分數仍可能失去部分原有候選。共享頭與各解碼器的支點見[基礎模型](../l4/README.md)。

在偵測頭的零特徵參考點上，對解碼後的相對中心和對數寬高求局部線性讀出。按輸入通道正規化，計算四個方向的 Gram 矩陣、方向能量比例、六個兩兩夾角、五個方向的有效通道支撐度，再與四個幾何參考值和分類 logit 合併，每層共 20 個描述值。以其他三個方向解釋不了的能量比例和通道支撐度形成信任係數 \(T\)。這是結構量，不能解讀為成功機率。[推導和不變式測試](../../reports/adapt/prior/README.md)

### A　純權重

不使用任何真實影像、擬合所得的來源專家或標註。輸入的預訓練模型本身仍有既往訓練歷史。設零特徵參考中心偏置為 \(b_j\)，取

\[
 d_j=-0.018T_j\tanh(b_j/0.10),\quad u=v=0,\quad
 \rho_{\ell}=0.06(T_{\ell,s}-\max_i T_{i,s}).
\]

當分類方向無支撐時，該層 \(\rho=0\)。常數在看本輪盲測結果前固定。此假設把零特徵參考點當成一個要抑制的偏置，沒有證據保證代表真實高分框。可攜包的測試移除了來源統計檔，再逐一重建所有 A 版。

### B　向其他家族學習，再由目標權重決定係數

1. 預先為 20 份原始模型各自建立一個來源專家。每個來源只使用前一輪的 WIDER 和 UFDD 訓練部分各 64 張圖的匿名統計。每筆包含步幅層級、分數、最佳 IoU、兩個邊長倒數和相對真值位置與尺寸。從錨框幾何匹配統計重抽五次，每次 2,048 筆幾何樣本及各 2,048 筆正負樣本。Colab T4 同時訓練，參數及導數按專家與種子分離。
2. 用 \(q\) 表示 IoU。幾何效用為 \(0.20q+0.48\sigma((q-0.50)/0.05)+0.32\sigma((q-0.75)/0.05)\)。分數損失比較同域正負樣本，並用停止梯度的修正後定位品質降權。把兩域改善的平均與平滑最小值分別乘 0.45 和 0.55。幾何收益加四分之一排序收益再扣正則。每個版本固定 160 步 Adam，取五次參數的逐元素中位數。五次是統計重抽，不是五個獨立預訓練骨幹。[訓練紀錄](../../reports/adapt/training.json)
3. 對目標模型 \(t\)，先移除整個同家族的來源專家。只有剩下的專家可用來估位置、尺度及描述值的中位數與 MAD。各描述值依 [rules.py](rules.py) 的特徵下限正規化並裁至 \([-3,3]\)。若一個描述值處於飽和區，微調輸入權重不一定改變係數。測試特別保存了 YuNet 水平偏置的這個例子。
4. 各層先給每家族相同權重，再以標準化後的平均平方距離 \(D_{ti}\) 做核插值。令 \(n_i\) 為專家 \(i\) 所屬家族的模型數、\(a_i=1/n_i\)，則
\[
 w_{ti}=0.8\frac{a_i\exp(-D_{ti}/0.85)}{\sum_j a_j\exp(-D_{tj}/0.85)}
       +0.2\frac{a_i}{\sum_j a_j}.
\]
5. 各來源兩域的對數尺寸殘差中位數形成區間，寬度端點向外擴 0.025，高度端點擴 0.05。每域各層至少八個分數不低於 0.35、IoU 不低於 0.40 的有效配對，否則以零代替。用上式加權區間端點。若合成係數為正但區間含負值，或反向情形，就停止該軸調整。剩下的修正依距離零點的裕度縮小，再乘 \(0.4+0.6T\)。這項條件是保守規則，沒有形成無條件的跨域保證。

等權控制同時停用描述子相似度與目標信任，打亂控制只破壞描述子和專家的對應，無信任控制只移除 \(T\) 這一步。這三項共同用來區分平均來源效果、目標權重資訊與信任幅度的貢獻。所有目標都能看見自己的權重和解碼定義。拿舊開發圖核對輸出等價性，不把它們拿來選目標係數。訓練資料在家族間重用，因此只對受測影像進行配對抽樣，不能宣稱跨模型隨機樣本的信賴區間。

## 非線性投影與部署

將理想的框修正映射到輸出通道的仿射更新。若原層為 \(Wx+b\)，讀出更新 \(A(Wx+b)+a\) 可寫為 \(AWx+Ab+a\)。只有可以由相同輸入和既有通道組表示時才成立。SCRFD 採對邊精確公式，YOLO 錨框在合成的 logit 範圍求數值積分與 Gauss–Newton，DFL 用雙邊距離分布的 Jacobian 聯合擬合，指數回歸頭採加權矩。DFL 仍可能產生尺寸偏移，極端飽和時局部模型可能無法移動框。詳見[合成壓測](../../reports/adapt/project/README.md)。

結構檢查會把已修改張量替換回原值，要求還原後的模型逐位元等於原版。另以 ONNX Runtime 讀取每個 Conv 和 MatMul 的實際張量尺寸。主評估中的 A、B 逐圖執行鎖定後的獨立圖。基準上讀出 DFL logits 的工作只為快取消融所需，不進入部署或計時。端到端計時採直接原版和實體新圖，在預解碼影像上交替三個版本的先後順序，計時包含 letterbox、解碼和 NMS。各臂都只有一個模型執行一次。

## 驗收與資料分離

- 四個面板皆在模型推論前以種子 813410 鎖定，入選、排除和標註處理見[來源與限制](../../reports/adapt/panels/README.md)。每組 256 張。測量採含端點 IoU，分數下限 0.05、NMS IoU 0.4、前後提案上限 5,000 和 750。主指標 AP50 用 1,000 個門檻，次指標 AP75 標記更嚴格的定位要求。
- 主要方法相對原版共有八個比較，每組同一張圖在所有權重上共同重抽。配對 4,000 次，採單側 \(0.05/8\) 經驗分位數作同時下界。另外對等權和打亂有獨立的八次比較。完整判定見[事前規則](protocol.json)。上次特化模型的分數沒有列入通過條件。
- 來源互換、五次版本重放、原與非負高分條件投影和[幾何可辨識性](../../reports/adapt/geometry.md)都是附加機制分析，未參與換模。已用過的面板不能重新宣稱獨立確認。FDDB 使用橢圓的緊包矩形，結果不能當成官方 ROC。研究資料和權重均保留在本機原路徑。
- WIDER 驗證集是既有公開參照。Colab 的公開任務只傳送程式、公開標註及原模型的修改張量，權重其餘部分由釘選的公開網址下載。原版需符合既有 SHA、ONNX Runtime 與 GPU 型號才可沿用，另抽查四個指定基準。新模型及兩種修正均完整跑完 3,226 張。沒有提交官方隱藏測試。


## 重現次序

使用相同套件版本、已準備好的前輪資料和權重，在專案根目錄執行。現有實驗只有前四行適合直接複核。完整新研究需要另一份乾淨的實驗輸出目錄，以免混入既有凍結紀錄。研究腳本可在研究機保留資料時使用，可攜式轉換包則完全不需要研究目錄。

```sh
.venv/bin/python -m experiments.adapt.report
.venv/bin/python -m experiments.adapt.paper
node experiments/adapt/check_view.mjs
.venv/bin/python -m unittest discover -s experiments/adapt -t . -v
```

完整實驗另需 [前輪的匿名訓練統計](../l4/rotation.py)、先前各分割的 ID 與檔案、公開驗證結果和上一輪的凍結檔。新取得的權重用以下指令抓取並核對。模型的使用權依各模型來源，原始模型與照片都不納入 Git。

```sh
.venv/bin/python - <<'PY'
from experiments.adapt.core import FILES, EXTRA, URL, SHA
from experiments.robust.data import digest
import subprocess
p = FILES[EXTRA]
p.parent.mkdir(parents=True,exist_ok=True)
if not p.exists():
    subprocess.run(["curl","--retry","2","-fsSL",URL,"-o",p],check=True)
assert digest(p) == SHA
PY
```

下列兩個 Colab 模組使用已登入的 Colab CLI，會消耗 GPU 額度，任務結束會關閉對應執行階段。主測和診斷使用 Core ML。測速時應讓其他本機推論結束。後續實驗不可把本輪已揭露成績的照片重新宣稱為新盲測。若資料供應端改變，必須核對實際圖像與凍結摘要；不應補入替代影像再沿用舊結果。

```sh
.venv/bin/python -m experiments.adapt.panels
.venv/bin/python -m experiments.adapt.cloud
.venv/bin/python -m experiments.adapt.build prep
.venv/bin/python -m experiments.adapt.build seal
.venv/bin/python -m experiments.adapt.capture
.venv/bin/python -m experiments.adapt.evaluate
.venv/bin/python -m experiments.adapt.public_job
.venv/bin/python -m experiments.adapt.rotation
.venv/bin/python -m experiments.adapt.diagnose
.venv/bin/python -m experiments.adapt.probe
.venv/bin/python -m experiments.adapt.probe --cone
.venv/bin/python -m experiments.adapt.ambiguity
.venv/bin/python -m experiments.adapt.timing
.venv/bin/python -m experiments.adapt.boundary
.venv/bin/python -m experiments.adapt.package
```

[boundary.py](boundary.py) 是得知 YOLOv7 在公開驗證集貼近 95.5% Medium 後追加的另一個推論後端檢查。未更動係數，沒有把相同圖片當作新的測試集。

## 研究脈絡

以參數作為模型輸入的既有工作包括 [Permutation Equivariant Neural Functionals](https://arxiv.org/abs/2302.14040)。本輪只處理可辨識的偵測頭讀出，沒有主張任意網路重參數化下都不變。與 [RepVGG](https://arxiv.org/abs/2101.03697) 的共同點是部署前做代數合併，這個想法本身已有先例。[Universal Bounding Box Regression](https://arxiv.org/abs/1904.06805) 研究跨類別框回歸的可遷移性。本輪證據仍限於人臉類別、已知解碼定義和支援的計算圖。沒有對所有已發表方法做同一協定的評估，不能由本實驗判定首創性或普遍領先。
