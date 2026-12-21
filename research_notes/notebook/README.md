---
title: Project G 研究筆記總索引
updated: 2026-12-21
head_commit: f43aa93
language: zh-Hant
audience: [human, ai-agent]
parts:
  - file: 01-app-engineering.md
    scope: 第一版應用、近照 v1.1、Apple Silicon v1.2、CVRM 兩輪、frontier、24G 單骨幹預算、Colab 感受野診斷
  - file: 02-single-direction-robust-l4.md
    scope: 單骨幹中心修正、方向敏感定位、跨域排序、L4 單來源遷移
  - file: 03-adapt-selective-a.md
    scope: 純權重自適應 adapt、selective 的 cert / standalone / delta / intrinsic / consensus / retrain / reserve
  - file: 04-selective-b-direction.md
    scope: selective 階段總結、研究方向（標註規則不確定下的更新決策）、frontier、heavy、cohorts、finalset、review、exploratory_eval
  - file: 05-universal-delta.md
    scope: 共用 δ 的完整數學（theory §1–§7）、WIDER 與外部結果、套件與 CLI、三份追加計畫、跨領域辨識算子 CVRM 與文獻筆記
conventions:
  numbers: 表格數字逐字取自 reports/ 與 experiments/ 原文，未重算；「點」= 百分點
  marks:
    "（由文字整理）": 原文只有文字描述，筆記把它寫成式子
    "（整理者想法）/（筆記者整理）/（非原文結論）": 整理者的綜合，不是原報告結論
  source_of_truth: 有衝突時以 reports/ 下原始檔與 JSON 鎖為準，本筆記只是索引與摘錄
---

# Project G 研究筆記總索引

這份筆記把 2026-12-20 到 2026-12-21 間所有研究線的**數學公式、數據紀錄、結論、限制與想法**集中起來，讓人能快速掌握全貌，也讓之後接手的 AI 不必重讀 600 KB 的報告就能接續工作。各分冊逐條附上來源路徑，路徑一律相對於專案根目錄。

## 0　給 AI 的讀法

1. 先讀本頁，掌握各研究線的**狀態**和**禁止事項**（第 6 節）。
2. 需要公式或數字時，到對應分冊查小節。分冊中的數字是摘錄，**引用到報告或論文前，回原始檔或 JSON 核對**。
3. 分冊各自寫成，個別狀態可能已經過時。**以本頁第 2、5 節為準**，已知的過時處見第 2 節的「狀態更正」。
4. 研究紀律：所有實驗都有 SHA-256 鎖檔和事前計畫。不要刪鎖重跑來覆寫結果，`seal` 只用在全新且尚未評分的實驗副本上（見 `experiments/universal_delta/README.md`）。

## 1　專案與時間線

本機人臉辨識與外觀年齡估計應用（`./face`），後來延伸出一系列「不重訓、只改權重、座標或後處理」的人臉框定位研究。每條研究線都遵循同一個流程：先鎖定計畫，再開啟留出資料，最後評分一次。

| 日期 | 研究線（代表 commit） | 一句話 |
|---|---|---|
| 12-20 | 應用基線 `9479fd8`、`ea162db`、`4dc8f4b` | v1 辨識與估齡；近照共用編碼器；Apple Silicon 原生加速 |
| 12-20 | CVRM `56f1796` → `7934251` | 交叉驗證殘差混合算子，跨五類辨識任務，兩輪 |
| 12-20 | frontier / cvrm `9d2bd96` | 強偵測基準、R100 驗證、多尺度投票 |
| 12-20 | single `d8766d8` → `4772804` | 單骨幹 SCRFD 只改中心的錨框修正 |
| 12-20 | direction `12e7ef2` → `2fee43c` | 方向與尺度分離的定位修正；UFDD 盲測退步 |
| 12-20 | robust `347a72e` → `df77131` | 鎖定幾何後只學排序殘差 |
| 12-20/21 | colab `9750df5` → `38e54b3` | Colab T4 學生網路與感受野失敗診斷 |
| 12-21 | budget24 `0a8f049` → `feacb65` | 單次 640、24G 偵測預算，四候選 |
| 12-21 | l4 `3b33f84` → `70d90ca` | 單一來源幾何修正遷移到 21 份權重 |
| 12-21 | adapt `2b63bb4` → `f4ce0cf` | 純權重與跨家族的無標註自適應 |
| 12-21 | selective `1e31fb3` → `522067d` | 選擇性遷移、拒絕證書、四路融合、研究方向重訂 |
| 12-21 | universal_delta `ec6bfbe` → `72c6043` | 共用 δ 求解器、座標版、外部初測與複驗、少量標註校準 |

2026-12-21 起，所有研究分支都已經 fast-forward 合併進 `main`，分支本身已刪除，最後的分支頂端 commit 見第 7 節。

## 2　研究線總表

| 研究線 | 核心問題 | 最重要的結果 | 狀態 | 分冊 |
|---|---|---|---|---|
| 應用 v1–v1.2 | 本機辨識、估齡、加速 | 精度主要來自輸入像素與多尺度；新功能都是可選旗標 | 已交付，預設不變 | 01 |
| CVRM | 跨域殘差混合算子 | 「固定各半」與卷積是強基準；時間序列上 MiniRocket 大幅領先 | 封存 | 01、05 |
| budget24 / frontier | 固定算量下的最佳偵測器 | 預設 4 項門檻 0 項通過；等算量下的權重改寫收益約 0.4 點，外部跨零 | 封存 | 01、04 |
| colab | 從零訓練的學生網路 | 感受野失敗；clean01 控制組只到第 24/112 輪 | **未完成**（低優先） | 01、04 |
| single | 只改中心的錨框修正 | 無關鍵點 34G Hard +0.356，預註冊 A 未達標 | 封存 | 02 |
| direction | 方向與尺度分離修正 | WIDER 點估計最高但不顯著；UFDD 盲測退步 | 封存 | 02 |
| robust | 只學排序殘差 | UFDD 改善、Open Images 退步 | 封存 | 02 |
| l4 | 單來源修正跨架構遷移 | 中心位移大致可遷移，尺寸修正在 FDDB 有害 | 封存 | 02 |
| adapt | 不看標註、只看權重的自適應 | A、B 兩案都未通過；B 的增益可由來源家族等權平均解釋 | 封存（負面結果） | 03 |
| selective cert | 純權重修正的拒絕證書 | 146 個方向接受 44 個，44 個全都有反向反例 | 封存；結論是「只憑權重無法決定方向」 | 03 |
| selective consensus | 四路融合 | Hard AP75 +3.282（V2 對動態版），但固定 322 次誤報時淨少 283 張臉 | 封存 | 03、04 |
| selective 階段總結 | 學習式校正有多少是真的 | 全域四參數重現了學習式約 95.4% 的 Hard AP75 增益 | 封存 | 04 |
| selective 研究方向 | 標註規則不確定時，更新值不值得部署 | 人工改變評分標註（11 種條件）就能翻轉 Hard AP75 差：左移 1 像素 +8.737、右移 1 像素 −4.814 | **主推方向**，見第 5 節 | 04 |
| universal_delta | 共用 δ 能否同時改善各情境 | WIDER 26 份全升（座標版 Hard AP75 +2.662），外部零標註主判定兩批都失敗 | 封存，只當基線 | 05 |

**狀態更正（分冊中可能已過時）：**
- 04 分冊寫 finalset 的 3,827 張與 1,640 張「封存」。這兩批**已在 universal_delta 的外部初測與複驗打開使用**（`reports/universal_delta/face/outside/primary.json`、`confirm.json`），之後不能再當盲測資料。
- 03、04 分冊寫 cohorts 的 1,248 張保留集「封存」，並把 cert／intrinsic 的保留集確認列為未完成。**這批已在 `234f6c3` 打開並評分**（`reports/selective/reserve/evaluation.json`）：cert、field、real、synthetic、photographic、contrast_field、contrast_real 七組方案全部 `pass: false`。專案目前**沒有任何未開封的人臉評估資料**，詳見第 2.1 節。
- 04 分冊把「共同標註排名界限演算法」列為未完成。**單軸版本已經實作**：`experiments/universal_delta/ranking/`（事件掃描、有理數頂點、52 組實例上下界一致），見 05 分冊 E.1 §6。多參數版本仍未完成。

### 2.1　資料開封總表

「已開」表示評分結果已經看過，之後只能當開發或描述性資料，不能再宣稱盲測。開封 commit 是第一次寫入該批評分結果的提交；標「見分冊」者沒有逐一追到提交。

| 資料 | 規模 | 用途 | 狀態 | 開封 commit／證據 |
|---|---|---|---|---|
| WIDER FACE val | 3,226 張；Easy/Medium/Hard 有效臉 7,211／13,319／31,958 | 所有偵測研究的開發集 | 已開，反覆使用 | 整個專案 |
| WIDER FACE train 子集 | 2,048 張全域對照；前 320 張校準（224 擬合＋96 選增益）；160＋160 偏差預測；frontier dev 1,024 張 | 擬合與校準 | 訓練側，非評估資料 | 04 §1、§3；05 E.8 |
| direction／robust 外部面板 | UFDD 1,024 張；Open Images V5 val 600 有臉＋600 無臉；探索版 OI 512＋512 | 方向修正與排序的盲測 | 已開 | direction 報告 `2fee43c`、robust 報告 `df77131`（02 分冊） |
| budget24 外部面板 | UFDD 512 張（281 無臉）；OI 256 有臉＋256 無臉 | 24G 預算盲測 | 已開 | `feacb65`（01 §7） |
| l4 面板 | UFDD 512、OI 512、FDDB 256；確認另 768 張 | 單來源遷移盲測與確認 | 已開 | `70d90ca`（02 分冊 L4） |
| adapt 四面板 | UFDD、OI、FDDB、Make ML 口罩各 256 張，共 1,024 張 | 純權重自適應盲測 | 已開 | `f4ce0cf`（03 §1、§7） |
| cohorts 主集 | 2,816 張，五來源 ufdd／fddb／mask／oi／dark | selective 三臂主測 | 已開 | 見 04 §7 |
| cohorts 保留集（reserve） | 1,248 張、3,723 框；ufdd 128、fddb 256、mask 96、oi 512、dark 256 | cert／intrinsic 等七組方案的一次性確認 | **已開，全部未通過** | `234f6c3`，`reports/selective/reserve/evaluation.json` |
| finalset 初測（primary） | 3,827 張：AFW 143、PASCAL-Faces 593、Medical Mask 2,950、Open Images 141 | universal_delta 外部主判定 | 已開，未通過 | `3baad13`，`reports/universal_delta/face/outside/primary.json` |
| finalset 複驗（confirm） | 1,640 張：AFW 61、PASCAL-Faces 254、Medical Mask 1,266、Open Images 59 | 外部複驗、16／64 張少量標註研究 | 已開，未通過 | `a964a03`，`.../outside/confirm.json` |
| AFW／PASCAL-Faces 新舊兩版標註 | 與 finalset 同批照片 | 真實標註修訂下的排名翻轉（描述性） | 已開 | `reports/universal_delta/ranking/revision.json`；兩版來自同一修訂研究，不是兩個獨立標註團隊 |
| ImageNet-V2 MatchedFrequency | 10,000 張 | 1,000 類內部裁切確認 | 已開 | `0475d13` 鎖定（05 E.2「五」） |
| CIFAR-10／10.1／100、STL-10、Oxford Pets、EuroSAT、DTD、RESISC45 | STL-10 等五來源各三輪、每類十張標註；CIFAR 為較早觀測 | 低標註分類 | 已開 | 05 E.2「五」 |
| UCR／UEA 時間序列 | 35＋5＋20＋24 個任務 | 結構剪枝 | 已開 | 05 E.2「四」 |
| COCO 重標（COCO-ReM、Sama-COCO、LVIS 等） | 未定 | 下一步的可行性檢查 | **從未使用**，授權與覆蓋範圍待查 | — |

因為已經沒有未開封的人臉資料，任何新的確認性主張都必須使用新取得的資料，並先凍結計畫。

## 3　跨線結論（有報告支持）

1. **簡單全域校正就能解釋大部分增益。** 固定平移加寬高縮放的四個參數，在 selective 重現了逐框學習模型約 95.4% 的 Hard AP75 增益；在 universal_delta，座標版只比原圖固定四參數多 +0.013 點 [−0.012, 0.046]。
2. **只憑權重無法唯一決定中心偏移的方向。** adapt 的幾何可辨識性分析、prior 的平方誤差反例、cert 的 44/44 反向反例、intrinsic 的一維反例，四條證據指向同一個結論。
3. **框慣例才是外部資料的主訊號。** universal_delta 外部複驗，每來源只用 16 張目標標註，AP75 就從 19.319% 升到 65.134%；Medical Mask 上任何來自 WIDER 的修正都讓 AP50 下降 4 點以上。
4. **整體 AP 與固定工作點可以反向。** 四路融合 V2 的 AP 較高，但固定誤報量時召回較低。
5. **WIDER 公開驗證集已反覆使用**，只能當開發集，上面的小幅增益（< 0.5 點）在外部常不穩定。
6. **多情境最大最小解沒有展示出超過平均解的 AP 優勢**：寫入既有權重時，兩者在 WIDER 上的 Hard AP75 差 0.027 點、AP50 差 0.011 點。

## 4　核心數學速查

完整推導在 05 分冊 E.1（原文 `reports/universal_delta/theory.md`），這裡只列最常用的式子。

**局部二次收益與共同解**（theory §1–2）

$$
g_s=J_s^\top W_s r_s,\quad H_s=J_s^\top W_s J_s+\lambda_s I,\quad q_s(d)=g_s^\top d-\tfrac12 d^\top H_s d
$$

$$
\max_d\min_s q_s(d)=\min_{\alpha\in\Delta}\tfrac12\bar g(\alpha)^\top\bar H(\alpha)^{-1}\bar g(\alpha),\qquad d^*(\alpha)=\bar H(\alpha)^{-1}\bar g(\alpha)
$$

**共同偏差下的可拒絕條件**（命題一，theory §3）：存在嚴格正收益更新，若且唯若

$$
\rho<\rho_*=\min_{\alpha\in\Delta}\Big\|\sum_s\alpha_s g_s\Big\|_{M^{-1}}.
$$

**場景級中位數區間與保守投影**（theory §7，p = 4 個座標）：選最大的 $k$ 使

$$
2p\sum_{i=0}^{k-1}\binom ni 2^{-n}\le\alpha,\qquad B=\prod_j[z_{(k),j},z_{(n+1-k),j}],
$$

$$
\max_d\min_{b\in B}\left(2b^\top d-\|d\|^2\right)=\|d_*\|^2,\qquad d_*=\operatorname{proj}_B(0).
$$

當 $\alpha=0.05$ 時，至少要有 8 個場景，區間才是有限的。

**更新決策**（研究方向，04 分冊 §2）：令 $\Delta(\pi)=M(B,\pi)-M(A,\pi)$，在規則集合 $\Pi$ 上求 $[\min_{\pi\in\Pi}\Delta(\pi),\ \max_{\pi\in\Pi}\Delta(\pi)]$。兩個模型**必須共用同一個 $\pi$**。各自取極值再相減會得到過寬的區間：單模型試驗中，各自取極值是 [−6.887, +7.183] 點，共用規則時只有 [−0.041, +0.317] 點。

**統計慣例**：以 61 個 WIDER 事件類別（或外部資料的場景）做配對重抽，通常 4,000 次，保留各模型的分數分桶。家族先在內部平均，再讓各家族同權。多重比較用單側 Bonferroni；同時區間取同一對模型各條件差值的最大絕對中心化偏差。

### 4.1　全域記號表（跨分冊的多義記號）

各分冊的記號沿用原報告，同一符號在不同地方意義不同。引用時先確認是哪一節。

| 記號 | 意義與出處 |
|---|---|
| $d$ | ① 共用修正的位移向量（05 E.1 全節）；② Jaccard 距離 $d=1-J$（03 §2） |
| $\delta$、$d^*$ | ① universal δ：$\max_d\min_s q_s(d)$ 的解（05 E.1 §2）；② selective δ 求解器 $\delta^*=(1-\rho/s)_+H^{-1}g$，$s=\sqrt{g^\top H^{-1}g}$（03 §11）；③ 更新決策中「足夠收益」的門檻，數值未定（04 §2） |
| $\Delta$ | ① 概率單純形（05 E.1 §2）；② 差值，例如 $\Delta(\pi)=M(B,\pi)-M(A,\pi)$（04 §2）；③ ΔAP 表頭 |
| $\rho$ | ① 共同偏差半徑，$\|e\|_{M^{-1}}\le\rho$（05 E.1 §3）；② selective δ 的收縮半徑（03 §11）；③ selective 的 theta 矩陣第五欄 rho，分數項（04 名詞表、§3）；④ CVRM 的 $\rho=0.075$（05 E.9） |
| $\alpha$ | ① 對偶權重 $\alpha\in\Delta$（05 E.1 §2）；② 顯著水準，例如 $\alpha=0.05$（05 E.1 §7，和①同一頁）；③ Colab guard 的分層插值係數 $\alpha_g$（01 §8） |
| $M$ | ① 範數矩陣，$M\succ0$（05 E.1 §3）；② 評估指標 $M(\cdot,\pi)$（04 §2）。本頁第 4 節兩者都出現 |
| $A$、$B$ | ① 原方法與候選更新（04 §2）；② $B$ 為四維中位數區間 $\prod_j[z_{(k),j},z_{(n+1-k),j}]$（05 E.1 §7）；③ 框面積（05 E.1 §6）；④ CVRM 目標區塊的兩折（05 E.9） |
| $\pi$、$\Pi$ | 評分用的標註規則，與實際資料支持的規則集合（04 §2） |
| $s$ | ① 情境索引（05 E.1）；② $s=\sqrt{g^\top H^{-1}g}$（03 §11）；③ 分數 |
| $g_s$、$H_s$、$q_s$ | 情境 $s$ 的梯度、阻尼曲率、局部二次收益（05 E.1 §1） |
| $a$、$b$（CVRM） | 兩份 CVRM 文件相反：混合與回歸筆記中 $a$ 是斜率、$b$ 是截距，CVRM 報告相反（05 E.10） |

### 4.2　容易誤讀的口徑

- **外部主判定的「四個對照、八項檢驗」**：四個對照是 `worst4−base`、`worst4−constant4`、`folded−base`、`worst_affine−affine4`，在初測和複驗各做一次，共八項，用單側 $0.05/8$。每個對照要同時滿足三件事才算通過：四個資料來源的 AP75 方向全正、校正後的整體下界大於零、AP50 平均退步不超過 0.1 點。兩批資料的四個對照全部 `pass: false`（`experiments/universal_delta/face/external.json`、`reports/universal_delta/face/outside/primary.json`）。
- **`delta-folded`／舊權重版用哪個解**：把多情境（minimax）解投影後寫入既有讀出權重。依據是 `outside_plan.json` 寫明投影平均解「使用與舊 minimax 相同的讀出基底」；WIDER 表中「多情境解寫入既有權重」的 Hard AP75 44.764，加 0.166 正好等於座標版的 44.930。「平均解寫入既有權重」（44.791）就是外部後續中的投影平均（average）。
- **0.166 與 0.164**：README 的「固定原始 NMS 名單後相對畫布修正少 0.166」是固定 NMS 保留名單時的比較；真正重跑 NMS 補回 0.002，所以表上兩列相差 44.928 − 44.764 = 0.164。兩個數字都對，比較條件不同。
- **原比例與實際比例**（04 §1）：原比例沿用原始程式的座標轉回比例；實際比例對寬、高各自使用取整後實際的縮放比例。兩者 Hard AP75 相差約 0.14 點。
- **同時帶**（05 E.2「三」）：對完整位移曲線做 61 個事件類別的配對重抽，取 sup-norm 百分位，四條曲線再做 Bonferroni；在零處反演，得到「首次失去正領先」的位移界限（`reports/universal_delta/ranking/simultaneous.json`）。
- **兩種 Hard AP75 基準不能直接比**：49.875／50.016 是 YOLOv7 640 單一模型（04 §1）；42.268 是 26 份權重先家族內平均、再家族同權的平均（05 E.2）。

## 5　本次 session（2026-12-21）新增的結果與判斷

### 5.1　座標版的外部後續（已完成，描述性）

計畫在 `experiments/universal_delta/face/coordinate/outside_plan.json`，結果在 `reports/universal_delta/face/coordinate/external_primary.json` 與 `external_confirm.json`。26 份模型 × {relocated, average} × 兩批 × 四來源，共 208 + 208 份輸出，全部完成。兩批資料先前已打開過，這次加測也是事後決定，**不算新測試**。

| 四來源等權，百分點 | 初測 ΔAP50 | 初測 ΔAP75 | 複驗 ΔAP50 | 複驗 ΔAP75 |
|---|---:|---:|---:|---:|
| 座標版 − 原版 | −1.459 [−1.679, −1.265] | +0.094 [−0.228, +0.385] | −1.414 [−1.582, −1.237] | +0.173 [−0.083, +0.469] |
| 投影平均 − 原版 | −1.298 [−1.464, −1.145] | +0.093 [−0.240, +0.391] | −1.273 [−1.450, −1.071] | +0.271 [+0.001, +0.608] |
| 座標版 − 權重版 | −0.192 [−0.271, −0.119] | +0.029 [−0.100, +0.149] | −0.236 [−0.416, −0.137] | −0.101 [−0.293, +0.022] |
| 座標版 − 固定四參數 | +0.105 [+0.075, +0.141] | −0.030 [−0.149, +0.090] | +0.152 [+0.083, +0.226] | −0.115 [−0.254, +0.051] |

- 座標版與 canvas4 的差在 0.002 點以內，表示**實作是對的**，問題出在修正方向不適用外部資料。
- 有少量目標標註時，各方法幾乎無差別：64 張時座標版 66.769%、原版同法 66.734%；16 張時投影平均反而少 0.415 點 [−0.760, −0.117]。

### 5.2　對「頂刊」目標的判斷（Claude 的建議，使用者尚未定案）

**判斷：** 繼續改良 δ 求解器很難進頂刊。對偶、多梯度、OLS 都有前例，WIDER 收益幾乎都能被四參數重現，外部零標註判定也失敗了，審稿人會把它讀成「已知方法加上負面結果」。

**建議主軸：** 框標註規約不確定時，如何判斷一次偵測器更新值不值得部署（04 分冊 §2）。可主張的三項貢獻：
1. **方法**：在共同標註規則的約束下，求 AP 差值的精確或保守界限。單軸事件掃描已經完成，下一步要推到兩軸平移加縮放，以及按尺寸變化的規則。
2. **標註效率**：決策區間跨零時該補標哪些場景，對照隨機抽樣、低置信度、模型分歧與 active testing。
3. **實證**：真實雙標註下的排名翻轉。現有 PASCAL-Faces 歷史修訂中，325 對模型初測 87 對翻轉、複驗 89 對、兩次同向的 42 對。

**投稿前必須補的缺口（依優先順序）：**
1. 非人臉的同圖雙標註資料（候選：COCO-ReM、Sama-COCO、LVIS 與 COCO 共用影像，授權與覆蓋範圍待查）。這同時提供一批從未碰過的評估資料。
2. 從單軸推到多參數規則。
3. 正面回應競爭解釋：「Object Detection Benchmarks are Incomplete」（2026 預印本）報告重標後排名大致穩定。要事先區分「不同骨幹的大差距」與「同骨幹的小更新」。
4. 新資料必須先凍結方法與停止條件再開啟。

**第一步（便宜的可行性檢查）：** 用一份 COCO 重標資料加 10 到 20 對現成檢測器，分別算「同骨幹小更新」與「不同骨幹」兩組的 AP75 排名翻轉率，判斷標準要事先寫死。若兩組都很穩定，主張就收斂成評測分析類文章，不走方法論文。

**建議暫停：** δ 求解器的新變體（residual、guard 與 presence 的更多版本）、剪枝與分類線、colab clean01 控制組。

**主要風險：** 真實重標下，同骨幹小更新也可能很少翻轉。

## 6　禁止與注意事項

- 外部照片不送往 Colab；本機 Core ML 推論，遠端只用公開 WIDER。
- 不重設或覆寫既有鎖（`*_lock.json`、`freeze.json`、`.ok` 標記）；補充分析不得改寫主檢驗結論。
- 第 2.1 節所有標「已開」的資料都不能再當盲測宣稱；目前沒有任何未開封的人臉評估資料。
- 26 份權重不等於 26 次獨立訓練；以家族為獨立單位。
- 原始圖片、個別臉部標註、身分資料、名單、Colab 憑證都不進 repo（`data/`、`models/`、`private/` 已 gitignore）。
- 不宣稱：全面超越 SOTA、純權重或無標註方法、通用 L4 算子、官方隱藏測試成績。

## 7　未完成清單

| 項目 | 位置 | 優先 |
|---|---|---|
| COCO 重標可行性檢查與凍結計畫 | 新建 | 高 |
| 多參數共同標註 AP 差值界限 | `experiments/universal_delta/ranking/` 延伸 | 高 |
| 同圖雙標註協定（非封存開發樣本上盲標） | 04 分冊 §2 表格第 1 項 | 高 |
| 主動補標策略與基線比較 | 04 分冊 §2 | 中 |
| 跨架構偏差預測在獨立影像上驗證 | `reports/selective/explore/transfer/forecast.json` | 中 |
| heavy 公開複驗包執行 | 04 分冊 §5 | 低 |
| colab clean01 從零訓練（24/112 輪） | `reports/selective/scratch/clean01.json` | 暫停 |
| retrain 學生真實訓練 | 03 分冊 §14 | 暫停 |

已刪分支的頂端 commit 都在 main 歷史中，需要時可重建：budget24 `feacb65`、colab-end-to-end `38e54b3`、cvrm `9d2bd96`、directional-geometry `2fee43c`、l4-transfer `70d90ca`、robust-ranking `df77131`、selective-weight-transfer `72c6043`、single-pass `4772804`、weight-only-transfer `f4ce0cf`。

## 8　維護方式

新增實驗時，在對應分冊加一小節：問題、公式、數據（逐字）、結論與限制、想法、來源。狀態有變就同步更新本頁第 2、2.1、5、7 節與檔頭的 `updated`、`head_commit`。分冊之間記號若有衝突，例如 CVRM 兩份文件中 $a$、$b$ 的意義相反，就在小節裡註明。
