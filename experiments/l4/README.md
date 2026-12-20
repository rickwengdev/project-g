# 研究方法與重現

[研究結論](../../reports/l4/README.md)　[互動結果](../../reports/l4/comparison.html)　[凍結規則](protocol.json)　[模型紀錄](../../reports/l4/freeze.json)　[獨立轉換工具](../../output/l4/project-g-transfer.zip)

## 研究問題

能否只以一個人臉偵測模型學習校正係數，讓未參與擬合的模型在不增加神經網路推論算量的情況下，對外部資料有一致的精度增益？

本文中的 L4 是專案的研究目標。零校準表示係數不以目標模型影像或輸出擬合，仍需知道目標計算圖、錨框、回歸定義、參數共享和輸出格式。目標上的 16 張校準另作控制。舊開發影像也用於數值驗收，沒有依目標精度選主方法。沒有對任意未支援計算圖自動推斷解碼器。

## 直接使用

在資料完整的專案目錄中，以下三種選項分別載入原版、完整零校準版、只移中心版。省略 `--coreml` 即使用 CPU。只有明確指定相機才會開啟鏡頭。這些入口只輸出臉框與分數。

```sh
./face --coreml detect ~/Pictures/group.jpg --backbone y7s --variant l4-base
./face --coreml detect ~/Pictures/group.jpg --backbone y7s --variant l4
./face --coreml detect ~/Pictures/group.jpg --backbone y7s --variant l4-shift
./face --coreml detect --camera 0 --backbone y7s --variant l4
```

另可用 `--variant l4-16` 執行少量資料校準對照。既有預設不變。沒有原始資料集的使用者可解壓 [離線轉換包](../../output/l4/project-g-transfer.zip) 使用自己的相容模型，參見[轉換說明](PORTABLE.md)。校驗腳本以 SHA-256 確認 21 個完整版與七個中心版。工具只收錄必要的轉換係數及結構簽章，不含神經網路權重或人臉照片。

| 系列 | 已測代號 | 調整方式 |
|---|---|---|
| YOLOv5 | y5p、yolo5m、y5s、y5n | 三錨框的 sigmoid 座標切線 |
| YOLOv7 | y7、y7s | 同一切線，加上輸出乘數的逆變換 |
| YOLOv8 | yolo8n | 邊距分布偏置 |
| YOLO11 | yolo11n、yolo11s、yolo11m | 邊距分布偏置 |
| YOLO12 | yolo12s、yolo12m | 邊距分布偏置 |
| SCRFD | scrfd05、scrfd05plain、scrfd1g、scrfd25、scrfd10、scrfd34、scrfd34plain | 對邊的聯合線性變換 |
| YuNet | yunet | 深度卷積末端偏置與物件分數 |
| RetinaFace | retina50 | SSD 先驗框的指數解碼切線、雙類別 logit 差 |

y5p 來自 yolo5m 的結構剪枝，兩者不算兩次獨立訓練。資料中有 20 份原始圖和一個衍生圖，模型雜湊不同無法得知各版本預訓練歷史是否獨立。[錨框來源](../../reports/l4/anchors/README.md)、[SCRFD 來源](../../reports/l4/distance/README.md)、[DFL 來源](../../reports/l4/distribution/README.md)、[其他原始權重](../../experiments/frontier/assets.json)均有版本紀錄。固定 960×960 的公開 YOLOv8m 未加入。部分網路的原始卷積量超過 24G，只用於遷移研究。

## 共同幾何表示與訓練

對步幅 \(s\in\{8,16,32\}\) 各學習五個參數 \(d_x,d_y,u,v,\rho\)。以偵測框中心和寬高表示，理想修正為

\[
 c'_x=c_x+d_xw,\quad c'_y=c_y+d_yh,\quad w'=w\exp u,\quad h'=h\exp v.
\]

中心偏移各不超過 3.5% 的對應邊長，對數尺寸調整不超過 0.08。相對位移使目標與影像單位無關。這個參數化並未假設不同資料集使用相同的臉部外框定義。

[訓練程式](fit.py)使用剪枝版 YOLOv5m-face 在 1,024 張 WIDER train 及 1,024 張退役 UFDD fit 的 NMS 後輸出，以每個候選和對應有效標註的 IoU 建立匹配。每筆記錄只傳遞層級、分數、IoU、預測寬高倒數和相對位移與尺寸比例。兩域分別留下 15,512 和 2,741 筆。對每一域重抽 4,096 筆 IoU 大於 0.30 的幾何樣本，另各抽 4,096 筆正負樣本。抽樣在迭代開始前完成。

幾何效用為 \(L(q)=0.2q+0.8\,\sigma((q-0.5)/0.047)\)，以原置信度平方根加權，求修正前後的平均效用差。排序用成對 logistic 損失的下降量，並以正樣本修正後的定位品質作停止梯度的權重。正負樣本來自同域，未要求同一張圖。對幾何和排序收益分別採用

\[
 S(g_1,g_2)=-\tau\log\left[(e^{-g_1/\tau}+e^{-g_2/\tau})/2\right],\quad \tau=0.002.
\]

此式偏重收益較小的域。總效用為幾何項加四分之一排序項，再扣除參數正則項。另做平均兩域和只擬合 WIDER 的控制。單域控制的原骨幹仍沿用舊剪枝結果。五個固定的來源重抽種子 920703 至 920707，各跑 128 步 Adam，取逐元素中位數形成單一修正。只有一組修正進入部署，沒有把五個模型合併推論。[訓練紀錄](../../reports/l4/training.json)

## 置信度與算量

對分數下限 \(t=0.05\)，令 \(b=\operatorname{logit}(t)\)。實際部署在原分類讀出層寫入

\[
 z'=b+(1+\rho)(z-b),\qquad -0.10\le\rho\le0.
\]

當 \(z>b\) 時，\(b<z'\le z\)，當 \(z\le b\) 時，\(z'\le b\)。單一 sigmoid 分數的提案准入條件在實數下保持不變。不同層的斜率可改變跨層次序。YOLOv5/7 的物件分數還要乘類別概率，YuNet 對兩個概率的乘積開平方，因此 YuNet 的物件分數支點改用 \(t^2\)。兩者皆可能移除原有候選，不能把這項規則理解為每張圖候選 ID 完全不變。有限精度也可能使貼近門檻的框進出集合。

若既有卷積輸出為 \(z=Wx+b_0\)，其通道變換 \(Az+a\) 可寫為 \(W'=AW,\ b'_0=Ab_0+a\)。適用條件是來源通道可以在同一卷積的輸出列中混合，且共享張量不需要同時接受互相矛盾的變換。不同 group 間不能任意混合。

- SCRFD 以左右距離 \(l,r\) 為例，\(l'=l+(\frac{e^u-1}{2}-d_x)(l+r)\)，\(r'=r+(\frac{e^u-1}{2}+d_x)(l+r)\)。垂直方向相同。共享頭以三層幾何的平均值處理，兩個錨點的分數斜率使用第一及第三層。這是預設的參數共享投影，沒有拆分權重。
- YOLOv5/7 對反解碼、理想修正、重新編碼的組合在基準錨框求一階展開。YOLOv7 另處理固定乘數。見[解析式及殘差](../../reports/l4/anchors/README.md)。
- DFL 以 16 個離散距離 bin 的偏置做近似。固定參考變異數 \(1/2+d^2/16\)，使用去均值的 \(8\log(1+k^2/8)\) 曲線乘左右上下的相對變化量。這是數值假設，不代表所有目標權重的實際變異數。見[距離分布實驗](../../reports/l4/distribution/README.md)。
- [YuNet](https://github.com/opencv/opencv/blob/4.x/modules/objdetect/src/face_detect.cpp) 末端深度卷積無法跨通道混合，以兩倍步幅作中心位移的參考寬高。RetinaFace 的先驗尺度在零 logit 一階線性化，用前景與背景兩個 logit 的差調整分數。

此處的精確折疊只保證仿射讀出能寫入權重。對非線性解碼器，仿射近似與理想框變化有差距。診斷表分別量測理想幾何、解碼近似、分數與選框、實體與重放差異。理想幾何僅用於事後分析。

## 留出、估計與限制

1. [主規則](protocol.json)先固定來源、零校準、12 項消融和成功條件。UFDD 與 Open Images 均扣除歷次面板、WIDER 及已知相同影像檔。以人臉框 AP50 為主，包含端點像素，分數以每模型的 1,000 個門檻積分。NMS IoU 0.4，最多 5,000 個輸入與 750 個輸出。所有模型逐圖配對重抽，避免相同影像被當成多份獨立證據。
2. [FDDB](../../reports/l4/novel/README.md) 為額外資料域，先鎖 256 張及評估條件再預測。只報自訂矩形 AP。其標註幾何可能和其他面板不同。
3. [中心修正確認](confirm.json)在看過第一次結果後另取 768 張影像。主假設維持原判。第二次實驗不合併樣本，七個家族均按最低卷積量選一個版本。AP50 差值三組分別使用單側 \(0.05/3\) 分位數。
4. [來源輪換](rotation.py)對每份來源取相同 128 張訓練圖，重新學習同一規則，並在原有面板重放。這是探索性敏感度分析，不再視為新的盲測。對角線含同權重再擬合，不能作為跨架構證據。
5. 重抽區間無法處理只有七個目標家族、不同供應者可能共享資料、或第三方預訓練重疊。校正後的下界為各主測面板的個別下界，按預定判定規則聯合使用。其餘子組及消融只作描述。

## 重現

使用既有專案環境及釘選的研究資料。完整重跑會寫入新檔，應另用乾淨工作目錄保留原結果。新研究不可再使用這次已看過的圖片作確認。下載來源、前期權重與原始訓練分割沿用 [24G 方法](../budget/README.md)。三個適配器的來源與取回方式見上表連結。Google Colab CLI 需有可用額度，`cloud` 和 `public_job` 會啟動付費運算，其餘為本機研究。

```sh
# 在原工作區核對現有證據
.venv/bin/python -m experiments.l4.check_convert
.venv/bin/python -m experiments.l4.package
.venv/bin/python -m experiments.l4.report
node experiments/l4/check_view.mjs

# 另建工作區重現完整流程
.venv/bin/python -m experiments.l4.panels
.venv/bin/python -m experiments.l4.common
.venv/bin/python -m experiments.l4.cloud
.venv/bin/python -m experiments.l4.build prep
.venv/bin/python -m experiments.l4.build seal
.venv/bin/python -m experiments.l4.capture
.venv/bin/python -m experiments.l4.evaluate
.venv/bin/python -m experiments.l4.public_job
.venv/bin/python -m experiments.l4.novel
.venv/bin/python -m experiments.l4.extra
.venv/bin/python -m experiments.l4.confirm_data
.venv/bin/python -m experiments.l4.confirm
.venv/bin/python -m experiments.l4.rotation fit
.venv/bin/python -m experiments.l4.rotation score
.venv/bin/python -m experiments.l4.sensitivity
.venv/bin/python -m experiments.l4.diagnose
.venv/bin/python -m experiments.l4.size_error
.venv/bin/python -m experiments.l4.timing
.venv/bin/python -m experiments.l4.check_convert --catalog
.venv/bin/python -m experiments.l4.package
.venv/bin/python -m experiments.l4.report
node experiments/l4/check_view.mjs
```

前期快取使用舊實驗的兩份固定雜湊 pickle，沒有相符檔案時需依 [A 分支方法](../../reports/budget/yolo/README.md)從可信的原始影像重建。不要載入無法核對來源的快取。Colab 訓練只傳送去識別統計。第二台 Colab GPU 另以公開模型、公開標註和修改過的模型張量評估 WIDER。沒有使用私人照片或相機。Apple Silicon 測速使用 48 張預解碼圖、5 張暖機、同圖原版與新版本交替先後順序，僅報端到端偵測耗時，沒有相機與畫面顯示。

## 與既有研究的關係

[Universal Bounding Box Regression](https://arxiv.org/abs/1904.06805) 研究跨類別的框回歸，[RepVGG](https://arxiv.org/abs/2101.03697) 使用結構重參數化，[SCRFD](https://arxiv.org/abs/2105.04714) 研究訓練取樣與算量調配。本研究的可驗證問題較窄，聚焦同一幾何校正的跨偵測頭可編譯性、近似誤差與外部資料退化。尚未進行足以主張新穎性的系統文獻審查，也沒有與全部前沿方法做同協定比較。
