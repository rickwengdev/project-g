# E　共用 δ（universal delta）研究與跨領域辨識算子設計

> 分冊，總索引見 [README.md](README.md)。數字逐字摘自原始報告；狀態以總索引為準。

> 本節由原始檔整理，公式與表格數字直接取自原文，未重算、未四捨五入。標「（由文字整理）」的式子是把原文的文字描述寫成式子，原文本身沒有這條式子。標「（推定）」的是整理者的對應推測，原文沒有直接寫出。

### E.0　詞彙表

| 符號／名稱 | 意義（出處） |
|---|---|
| $f_\theta$、$P$、$D$ | 既有算子／子網路；把小維度座標 $D$ 寫回原參數的映射（theory §1） |
| $X_s,Y_s,W_s$ | 情境 $s$ 的輸入、參照、半正定權重（theory §1） |
| $r_s$、$J_s$ | 殘差 $Y_s-f_\theta(X_s)$；對 $D$ 在 0 的 Jacobian（theory §1） |
| $g_s$、$H_s$ | $g_s=J_s^\top W_s r_s$；$H_s=J_s^\top W_s J_s+\lambda_s I$，阻尼後的曲率，$H_s\succ0$ |
| $q_s(d)$ | 情境 $s$ 的局部二次收益 $g_s^\top d-\tfrac12 d^\top H_s d$ |
| $\alpha\in\Delta$ | 概率單純形上的對偶權重；$\bar g(\alpha),\bar H(\alpha)$ 為加權和 |
| δ／$d^*$ | 共用修正（共同位移），即 $\max_d\min_s q_s(d)$ 的解 |
| $\rho$、$\rho_*$ | 所有參照共同偏差的半徑；可容忍半徑的臨界值 $\min_{\alpha}\|\sum\alpha_sg_s\|_{M^{-1}}$（命題一） |
| $r_{\rm tie}$ | 新舊輸出平方誤差優勢可承受的目標擾動半徑（命題二） |
| $u_i(d)$、$b$、$m$ | 中間層超額量、允許的額外能量比例、子集最小大小（命題三） |
| OLS | 普通最小平方法重建（剪枝基準） |
| mean／average（平均解） | 各情境同權平均的二次解（對照組）；`chart.solve("mean")` |
| joint／minimax（多情境解） | 最大最小共同收益解；`chart.solve("joint")`；CLI `delta-minimax` 為「多情境四參數」 |
| base | 原版（未修改）；CLI `delta-base` |
| constant4 | 原圖固定四參數（NMS 後對像素框加常數修正）；`rules.json` 的 `models[key].post.constant4[0]`；CLI `delta-plain`「固定四參數」（已核對 `face/deploy.py`：`plain → constant4`；`calibrate.py` 取 `coeff["constant4_plain"]`） |
| worst4 | `models[key].post.worst4[0]`，NMS 後常數修正的最大最小（多情境）解，`calibrate.py` 中 `worst4 = four(nominal)` 的輸出；CLI `delta-minimax`（已核對 `face/deploy.py`：`minimax → worst4`） |
| folded（權重版） | 修正寫入既有讀出權重；CLI `delta-folded`；README 表的「平均解／多情境解寫入既有權重」 |
| relocated（座標版） | 改寫網格或配套解碼座標的實現；CLI `delta-grid`；COORDINATE.md 套件 |
| canvas4（畫布目標） | 「畫布目標，原候選」／「理想畫布修正」，在 640 畫布座標上求的四參數最大最小解 `four(canvas)`，套用時平移項乘 `max(w,h)/640`（已核對 `calibrate.apply`） |
| 四參數 | 相對寬、高的中心偏移與寬、高的對數比（theory §7） |
| direct／direct16／direct64 | 以少量目標標註（每來源 16 或 64 張）用互為最佳配對估中位數偏移的直接法（BOX.md、README 二） |
| 跨家族法 | 校準時排除目標家族自己的模型回應，用其他模型與目標域標註 |
| presence／projection／certified | 場景級中位數區間的三種決策：檢出偏差後用直接中位數／投影 $\operatorname{proj}_B(0)$／要求整體最差收益為正（theory §7、BOX.md） |
| $B$、$d_*$ | 四維同時中位數區間；$\operatorname{proj}_B(0)$ |
| AP50／AP75 | IoU 門檻 0.5／0.75 的 AP |
| CVRM | 交叉驗證殘差混合算子（跨領域辨識算子報告） |
| $L,R,T,A,B$（CVRM） | 近域、遠域、目標區塊、目標區塊的兩折 |

---

### E.1　數學定義與可拒絕條件（reports/universal_delta/theory.md）

- **問題／目的**：定義「通用」δ：同一個最佳化問題可以接到不同算子。參數、可觀察訊號、可改寫座標、校準成本與有效範圍都要另外指定。原文說：「把某一偵測器的像素平移直接搬到分類器沒有數學意義。」

#### §1　先固定可觀察的量

令 $f_\theta$ 是既有算子或子網路，$P$ 把小維度座標 $D$ 寫回原參數。情境 $s$ 的輸入、參照與權重分別為 $X_s,Y_s,W_s$，$W_s$ 半正定。

$$
r_s=Y_s-f_\theta(X_s),\quad
J_s=\left.\frac{\partial f_{\theta+PD}(X_s)}{\partial D}\right|_{D=0}.
$$

$$
g_s=J_s^\top W_s r_s,\qquad
H_s=J_s^\top W_s J_s+\lambda_s I,\qquad
q_s(d)=g_s^\top d-\tfrac12 d^\top H_s d.
$$

- $q_s$ 是加阻尼後的局部平方誤差改善，$H_s\succ0$。共享輸出維度的仿射層改用 Frobenius 內積與矩陣 $G_s,D$。
- 相對損失用初始殘差能量正規化，絕對損失用樣本數正規化，兩者的優先順序可能不同。

| 介面 | 參照訊號 | 可更動的參數 | 適用條件 |
|---|---|---|---|
| 偵測器讀出 | 其他家族的來源標註與無標註配對 | 既有輸出權重、偏置或解碼常數 | 標註習慣及候選集合變動會改變 AP |
| 結構剪枝 | 同一輸入的完整網路反應 | 窄層保留的輸出投影 | 必須能離線取得教師反應 |
| 無資料重建 | 原模型濾波器與正規化統計 | 被裁切通道後方的仿射層 | 需要可辯護的輸入及非線性先驗 |
| 低標註分類 | 少量標註、其他模型的預測 | 既有仿射分類器 | 需區分多教師資訊與求解器貢獻 |

#### §2　共同收益的解（max-min 與對偶）

引入共用下界 $t$，每個情境要滿足 $q_s(d)\ge t$，乘子 $\alpha\in\Delta$。對 $d$ 消元：

$$
\max_d\min_s q_s(d)
=\min_{\alpha\in\Delta}\frac12\bar g(\alpha)^\top\bar H(\alpha)^{-1}\bar g(\alpha),
\quad
d^*(\alpha)=\bar H(\alpha)^{-1}\bar g(\alpha),
$$

其中 $\bar H=\sum_s\alpha_sH_s$、$\bar g=\sum_s\alpha_sg_s$。

- 強對偶：$d=0,t<0$ 嚴格可行，而且這是有限的正定問題。
- 對偶梯度的分量就是 $q_s(d^*)$。
- 界：對任一可行 $\alpha$ 與任意候選 $d$，直接算最差收益得到下界，對偶值給上界。差距過大或收益下界不為正時，回傳精確的零修正。受限解會區分「可行」與「達到指定精度」。
- 相同曲率時，問題退化為「白化梯度凸包中離原點最近的點」，與 Désidéri 的多梯度下降（MGDA）密切相關。不同曲率時，用 `solver.py` 的單純形最佳化加邊線搜尋。原文對對偶技巧與最小平方本身不主張新穎性。

#### §3　所有參照都可能錯向同一邊（共同偏差）

若真實梯度為 $g_s+e$，共同偏差滿足 $\|e\|_{M^{-1}}\le\rho$，最壞收益精確等於

$$
\min_s q_s(d)-\rho\lVert d\rVert_M.
$$

**命題一。** 條件：情境數有限、$M\succ0$、每個 $H_s\succ0$，而且允許沿任意方向走足夠小的正步。此時存在嚴格正收益更新的充要條件為

$$
\rho < \rho_*=\min_{\alpha\in\Delta}\left\|\sum_s\alpha_sg_s\right\|_{M^{-1}}.
$$

- 必要性：若 $\rho\ge\rho_*$，取最近點 $\bar g_*$ 並令 $e=-\bar g_*$，這是合法的共同誤差。此時加權平均線性項為零，非零方向仍要付正的二次成本，所以最差收益不可能為正。
- 充分性：取 $v=M^{-1}\bar g_*/\rho_*$。最近點的投影條件給出每個 $g_s^\top v\ge\rho_*$，所以

$$
\min_s q_s(tv)-\rho\|tv\|_M
\ge t(\rho_*-\rho)-\frac{t^2}{2}\max_s v^\top H_s v.
$$

  取 $t>0$ 充分小就得到嚴格正值。這個證明也適用於含嚴格正餘裕的附加約束。
- 例外：參數只能離散量化，或原點在邊界而切錐排除了 $v$ 時，存在性的充分方向要重新驗證。
- 給定 $\alpha$ 的解：若 $\|\bar g\|_{M^{-1}}\le\rho$，解為零。否則

$$
d=(\bar H+\tau M)^{-1}\bar g,\quad \tau\lVert d\rVert_M=\rho.
$$

  白化後，第二式的左側在 $\tau\ge0$ 上單調增加到 $\|\bar g\|_{M^{-1}}$，可以用一維求根。`ambiguity.py` 同時提供讓加權梯度歸零的反例和可行方向。
- 注意：把半徑設為教師分歧的一部分只算敏感度分析。所有教師帶同一個偏移時，分歧可以是零，真實偏差仍可能很大。

**命題二。** 即使網路是非線性的，只要舊、新輸出 $u,v$ 已觀測，就能算出平方損失（相對參照 $y$）的優勢可承受的目標擾動半徑。令 $a=v-u\ne0$，

$$
r_{\rm tie}=\frac{\|y-u\|^2-\|y-v\|^2}{2\|a\|}.
$$

- 若 $r_{\rm tie}>0$，任何歐氏範數嚴格小於該值的擾動都保留正收益。取 $-r_{\rm tie}\,a/\|a\|$ 會使兩者剛好平手。
- 範圍：這只是輸出與參照之間的精確條件，不涵蓋 AP、分類率或未見過的輸入。API 為 `ambiguity.response_radius(reference, original, candidate)`，使用向量歐氏範數或矩陣 Frobenius 範數。

#### §4　對任意保留子集約束中間層失真

$r_i$ 為 OLS 完成後的中間層殘差，$X_i d$ 是本輪新增的投影。每個 $i$ 是一個完整樣本，可以含多個序列位置。允許的額外能量比例為 $b$，超額量定義為

$$
u_i(d)=\|r_i-X_i d\|^2-(1+b)\|r_i\|^2.
$$

**命題三。** 對任意 $|S|\ge m$ 都有 $\sum_{i\in S}u_i(d)\le0$，當且僅當最大的 $m$ 個超額量之和不為正。證明：降序排列後，前綴平均值隨長度單調不增。必須對超額量排序，直接對每個樣本的相對誤差比排序會得到不同的限制。

- 實作（`subsets.py`）：從整組約束出發，依目前解找出最違反的子集加入，最多八輪。每輪的鬆弛對偶給出上界。沿目前候選的射線，利用零點可行與凸性求最大可行步長，保留最佳可行下界。最後以 FP32 寫回後的實際矩陣重新評估每個超額量。
- 數據：「24 個任務共 288 次重度剪枝裡，最差情境版本只有 85 次在八輪內把上下界差距縮到 $10^{-7}$ 以下。」所有採用的步都要可行，但不把「可行」寫成「最優」。
- 這等價於限制經驗分布上最差一段的平均超額損失，相關研究為 Duchi、Hashimoto、Namkoong 的潛在混合分布魯棒損失。校準集上的保護不會自動延伸到未見分布。
- 部署參數：子集條件要求任一保留至少 85% 校準樣本的子集，誤差能量不得比 OLS 高出 5%，即 `subsets.Domain.data(X, R, keep=0.85, budget=0.05)`。

#### §5　沒有影像時，從既有權重估計通道關係

寬層輸出為 $X_K W_K + X_D W_D$（$K$ 為保留通道，$D$ 為刪除通道）。若 $C=\mathbb E[X^\top X]$，最小化期望重構平方損失加阻尼得到

$$
W'_K=W_K+(C_{KK}+\lambda I)^{-1} C_{KD}W_D.
$$

沒有影像時，假設標準化預激活服從聯合高斯，相關矩陣 $R$ 由濾波器方向近似。通道 $i$ 的函數為 $\phi_i(z)=\phi(\beta_i+\gamma_i z)$。$h_\ell$ 為正交規範的概率型 Hermite 多項式，$c_{i\ell}=\mathbb E[\phi_i(Z)h_\ell(Z)]$。由雙變量標準高斯的正交性，

$$
C^{(L)}=\sum_{\ell=0}^L(c_\ell c_\ell^\top)\odot R^{\odot\ell}.
$$

- 每一項都是半正定矩陣的逐元素乘積，零階項為均值外積。
- 最後的空間平均池化：假設位置之間獨立，正階項要除以位置數，7 × 7 時為 49。這個獨立性只是近似。
- BN 統計用訓練好的縮放與平移。LayerNorm 分支先把可學參數併入前方的仿射映射，再以居中後的濾波器範數估尺度。`prior.py` 使用 160 點高斯求積。Hermite 核展開的前例是神經網路對偶激活研究（arXiv 1602.05897）。
- 側重類別的延伸：取下游中心化分數對通道的局部梯度 $j_c$。對中心化協方差 $\Sigma$，單位橢球內最能提高線性化類別分數的位移為 $\Sigma j_c/\sqrt{j_c^\top\Sigma j_c}$。對各類位移外積取平均，再把跡對齊到 $\Sigma$。新二階矩取 90% 此矩陣加 10% 原協方差。最終候選與線性重建各取一半，這個組合是在已看過的 MobileNetV3-L 上探索出來的，只能在新測試上驗證。
  （由文字整理）$\;\Delta_c=\dfrac{\Sigma j_c}{\sqrt{j_c^\top\Sigma j_c}},\quad \tilde S=\dfrac{\operatorname{tr}\Sigma}{\operatorname{tr}\bar S}\,\bar S,\ \bar S=\tfrac1{|\mathcal C|}\sum_c\Delta_c\Delta_c^\top,\quad \hat C=0.9\,\tilde S+0.1\,\Sigma$
- 相關前例：UDFC（ICCV 2023，arXiv 2308.07209）已用既有濾波器與正規化參數求解線性補償。本研究只在相同遮罩下重做其剪枝方程，不主張重現整套實驗。其他相關方法有 He 等人的通道剪枝、Optimal Brain Compression。

#### §6　不可微的 AP 直接沿位移軸求解

固定 NMS 後的候選與分數。同一方向把評分標註平移 $b$，原模型 AP 記為 $F(b)$。對所有預測框施加同向平移 $d$ 後，AP 變成 $F(b-d)$。這個等價只在「不在邊界裁切」且「所有標註（含忽略框）共同移動」時成立。要解的問題是

$$
\max_{|d|\le D}\min_{|b|\le r} [F(b-d)-F(b)].
$$

- 沿單一軸，交集面積 $I(b)$ 是分段線性的梯形。比較 IoU 可以改為比較 $I(b)/(A+B)$（$A,B$ 為兩框面積）。因為 $u\mapsto u/(1-u)$ 單調，門檻 $\eta$ 等價於 $I(b)\ge \eta(A+B)/(1+\eta)$。
- 會改變結果的事件有三種：門檻通過、最大配對切換、重複偵測的歸屬。實作保留有理數交點、點上的等號，以及相鄰開區間的不同狀態。分數沿用 1,000 桶，AP 積分為雙精度浮點。事件掃描（`ranking/events.py`）以獨立窮舉及原評測器再驗證。
- 求解：固定 $d$ 時，合併兩條曲線的所有斷點，得到真實最差值。對有限個假設 $b$ 取下包絡，再對 $d$ 取最大，得到原 max-min 問題的上界。把真實最差 $b$ 加進去並更新界限，或在算力上限時回傳已知間隙。$d=0$ 恆可行。若不確定區間已包含原 AP 的全域最高點，任何修正的最壞相對收益至多為零。
- 數據：「校準時 52 組實例都能使觀測上下界一致」。沒有宣稱每個連續實例都能在固定輪數內收斂。求解器為 `ranking/optimize.py`。
- 文獻：Perturbation sensitivity（2022）、Noise-Aware Evaluation（WACV 2025）、Mathias 等 ECCV 2014、WIDER FACE §5.1。原文說：「尚無真實雙標註證據支持半像素或一像素是特定資料集的真實標註分布。」

#### §7　少量標註時，以場景而非人臉數計算可信度

- 先在每張圖對配對人臉的四維偏移取中位數，再合併同一場景。四個座標是相對寬、高的中心偏移，以及寬、高的對數比。
  （由文字整理，四參數）$\;\Big(\tfrac{x^c_{\rm gt}-x^c_{\rm pred}}{w_{\rm pred}},\ \tfrac{y^c_{\rm gt}-y^c_{\rm pred}}{h_{\rm pred}},\ \log\tfrac{w_{\rm gt}}{w_{\rm pred}},\ \log\tfrac{h_{\rm gt}}{h_{\rm pred}}\Big)$。正規化分母是預測框寬高這一點取自 residual/plan.json 的「Normalize center by predicted width and height」，theory 本文只寫「相對寬、高」。
- 令 $z_{(k),j}$ 為第 $j$ 軸的第 $k$ 個次序統計量。對 $n$ 個有支援的場景，選最大可用的 $k$，使

$$
2p\sum_{i=0}^{k-1}\binom ni\, 2^{-n}\le \alpha,\qquad p=4.
$$

- 假設匹配後的場景樣本 i.i.d.，每軸有固定母體中位數。由符號檢驗加聯集界，得到同時中位數區間 $B=\prod_j[z_{(k),j},z_{(n+1-k),j}]$。$\alpha=0.05$ 時至少要 8 個場景才有有限的四維區間。機率敘述只對單一偵測器、單一來源和既定的匹配程序成立。
- 框內最差平方距離改善為

$$
L(d)=\min_{b\in B}\left(2b^\top d-\lVert d\rVert^2\right).
$$

  逐軸取最接近零的端點（區間含零時取零），得到 $d_*=\operatorname{proj}_{B}(0)$。由投影最優條件，$b^\top d_*\ge\|d_*\|^2$。反方向固定 $b=d_*$ 得到上界，所以 $\max_d L(d)=\|d_*\|^2$。這和命題一的凸包分離是同一個幾何事實。
- 三種決策（三者都不能把匹配樣本上的統計界推到 AP）：
  - `face/guard.py`（整體收益篩選，certified）：要求經驗中位數向量本身滿足 $L(d)>0$。
  - `face/presence.py`（檢出偏差）：只檢驗零向量是否落在 $B$。若 $B$ 排除零就採用完整經驗中位數，這一步沒有最差收益保證。
  - `median.py`（保守投影，projection）：直接使用 $d_*$。
- 限制：低分、小臉、遮擋或框習慣會影響匹配，匹配後的臉不一定能代表整個目標分布。

- **來源**：`reports/universal_delta/theory.md`（引用 `experiments/universal_delta/{solver,ambiguity,subsets,prior,median}.py`、`ranking/{events,optimize}.py`、`face/{guard,presence}.py`）

---

### E.2　共用 δ 研究總結（reports/universal_delta/README.md）

- **問題／目的**：分三個問題回答。(1) 能否找到同時改善各校準情境的位移？(2) 能否把它放回現有算子並保留數值效果？(3) 換到新圖、新骨幹與不同標註規約時，優勢是否仍然成立？
- **總結論（原文）**：有限情境的共同修正可以計算，也能給出拒絕證據。WIDER 上的主要收益來自幾何訊號。把修正移到合適的讀出座標，可以減少實作損失。四個外部來源的零目標標註測試仍然失敗。沒有證據支持全面超越 OpenCV、YOLO、所有人臉偵測器或辨識架構。偵測框 AP 沒有量到身分辨識、外觀年齡或即時串流的整體品質。

#### 一　同一批框，修正放在哪裡（WIDER FACE）

- **設定**：3,226 張公開驗證照片。Easy／Medium／Hard 的有效臉數為 7,211／13,319／31,958。26 份非衍生模型分屬九個家族，先在家族內平均，再讓家族同權。固定單骨幹、640 方形輸入、分數嚴格大於 0.05、NMS 0.4，最多 750 框。開發集已被重複使用，數值不等同官方隱藏測試。

| 方法 | Easy AP50 | Medium AP50 | Hard AP50 | Easy AP75 | Medium AP75 | Hard AP75 |
|---|---:|---:|---:|---:|---:|---:|
| 原版 | 93.958 | 91.636 | 77.604 | 72.946 | 67.272 | 42.268 |
| 原圖固定四參數 | 93.972 | 91.660 | 78.025 | 74.127 | 68.846 | 44.917 |
| 畫布目標，原候選 | 93.974 | 91.662 | 78.017 | 74.173 | 68.902 | 44.928 |
| 平均解寫入既有權重 | 93.973 | 91.667 | 78.001 | 74.170 | 68.842 | 44.791 |
| 多情境解寫入既有權重 | 93.971 | 91.662 | 77.990 | 74.164 | 68.841 | 44.764 |
| 改寫網格或配套解碼 | 93.975 | 91.666 | 78.031 | 74.174 | 68.902 | 44.930 |

- 26 份模型、140 個讀出方向核對原有參數投影的非線性反應，118 個通過。主要實驗與獨立重放的原版預測 SHA-256 全部一致。每個網路只有一套部署參數。校準用了來源標註和其他模型的回應，所以不能聲稱是純權重求解。
- Hard AP50 與 AP75 在 26 份權重上都比原版高。座標版對原版的 Hard AP75 家族平均差為 +2.662 點，按 61 個事件類別重抽的點對點 95% 區間為 [2.291, 2.905]。26 份檔案不等於 26 次獨立訓練。
- 舊權重版在固定原 NMS 名單後，比畫布修正少 0.166 點。真正重跑 NMS 只補回 0.002 點。座標版比舊權重版多 0.166 點 [0.078, 0.224]，九家族都上升。座標版對原圖四參數法只差 +0.013 點 [-0.012, 0.046]，這既不能說明座標版更準，也不能證明統計等效。
- 原權重版對相同條件的平均解：Hard AP50 少 0.011 點，Hard AP75 少 0.027 點。多情境最佳化沒有顯示獨有的 AP 優勢。
- 16,657,782 個抑制前提案中，座標版與理想畫布修正的最大差為 0.000977 像素。實體 NMS 與對照的保留名單在六個模型與影像組合上不同。舊投影在 YOLOv8n-face 上最大差 26.71 像素，Hard AP75 從 43.852% 回到座標版的 44.792%。全體最大的舊投影差出現在 YOLO11-S 的一筆提案。
- 座標版沒有新增網路節點，九個版本增加 100,800 至 201,625 位元組的靜態資料。動態網格版只允許 640 輸入。

#### 二　外部初測與複驗

| 來源 | 初測張數 | 初測權重版 ΔAP50 | 初測 ΔAP75 | 複驗張數 | 複驗權重版 ΔAP50 | 複驗 ΔAP75 |
|---|---:|---:|---:|---:|---:|---:|
| AFW | 143 | +0.037 | +0.004 | 61 | +0.000 | +0.218 |
| PASCAL-Faces | 593 | +0.003 | +0.515 | 254 | +0.018 | +0.408 |
| Medical Mask | 2,950 | -4.594 | -0.309 | 1,266 | -4.831 | -0.305 |
| Open Images | 141 | -0.514 | +0.052 | 59 | +0.102 | +0.775 |
| 四來源等權 | 3,827 | -1.267 | +0.065 | 1,640 | -1.178 | +0.274 |

- 判定規則：每項必須同時滿足 AP75 四來源方向皆正、整體單側 0.05/8 下界為正、AP50 退步不超過 0.1 點。主方案在兩批資料的四個對照都沒有達標。複驗權重版的普通 AP75 95% 區間為 [0.008, 0.618]，多重校正後的下界為 -0.076。初測排除 Medical Mask 部分有問題的圖片後，AP50 仍下降 4.509 點，不能只用漏標解釋。

**監督訊號成本**：在初測每來源的固定雜湊前綴上校準，複驗的照片與場景不重複。用高置信度互為最佳的配對估相對中心偏移與對數寬高的中位數，只改 NMS 後的座標。

| 複驗 AP75 | 原版 | 直接 16 張 | 跨家族 16 張 | 直接 64 張 | 跨家族 64 張 |
|---|---:|---:|---:|---:|---:|
| AFW | 7.216 | 96.688 | 96.582 | 97.248 | 97.357 |
| PASCAL-Faces | 9.051 | 76.444 | 76.321 | 78.893 | 78.366 |
| Medical Mask | 0.657 | 27.958 | 29.272 | 29.734 | 29.889 |
| Open Images | 60.353 | 59.445 | 59.792 | 61.058 | 61.251 |
| 四來源等權 | 19.319 | 65.134 | 65.492 | 66.734 | 66.716 |

- 每來源 16 張，合計 64 張標註影像。16 張時跨家族法比直接法多 0.358 點，95% 區間 [-0.209, 0.881]，不能主張比較好。64 張時差 -0.018 點。原文的解讀是：這些結果主要量到「對齊框規約」的價值。
  - **2026-12-22 補充**：這個效果已經拆解。四個資料來源和 WIDER 的框畫法之間各差一個固定變換（AFW 的標註框矮 24%、中心低 12%），26 個模型算出的規則幾乎相同，AFW 用 4 張圖就到 96.2%。見 06 分冊 F.6。
- 補充條件式方案是在初測結果已知後才設計的。64 張的多情境版本 AP50 為 93.966%、AP75 為 65.626%，AP75 比同訊號的平均解低 0.509 點。
- 256 次分來源的獨立校準場景抽樣，每次再按測試場景重抽四次。直接中位數法每來源 16 張的平均 AP75 為 64.802%，比原版 +45.483 點，同時抽校準與測試的經驗範圍為 [42.084, 47.599]。256 次的整體差值都為正，但 Open Images 單獨從 60.353% 降到 58.276%。
- 篩選（看過結果後的探索）：
  - certified 篩選：要求按四中位數符號區間算出的最差平方距離收益為正。採用率 51.08%，整體 AP75 54.170%。
  - presence 篩選（只檢驗是否存在偏差，再用直接中位數）：採用率 76.15%，Open Images 平均 60.294%，整體 65.280%。與不篩選的差值為 +0.478 點，範圍 [-0.606, 3.713]。

**座標版的外部後續**（描述性，事後加測，不併入原八項檢驗）：

| 四來源等權，百分點 | 初測 ΔAP50 | 初測 ΔAP75 | 複驗 ΔAP50 | 複驗 ΔAP75 |
|---|---:|---:|---:|---:|
| 座標版 − 原版 | −1.459 [−1.679, −1.265] | +0.094 [−0.228, +0.385] | −1.414 [−1.582, −1.237] | +0.173 [−0.083, +0.469] |
| 投影平均 − 原版 | −1.298 [−1.464, −1.145] | +0.093 [−0.240, +0.391] | −1.273 [−1.450, −1.071] | +0.271 [+0.001, +0.608] |
| 座標版 − 權重版 | −0.192 [−0.271, −0.119] | +0.029 [−0.100, +0.149] | −0.236 [−0.416, −0.137] | −0.101 [−0.293, +0.022] |
| 座標版 − 固定四參數 | +0.105 [+0.075, +0.141] | −0.030 [−0.149, +0.090] | +0.152 [+0.083, +0.226] | −0.115 [−0.254, +0.051] |

- 座標版與畫布目標的差在 0.002 點以內。AP50 下降主要來自 Medical Mask，複驗由 46.825% 降至 41.315%。
- 少量目標標註下：64 張時座標版 AP75 為 66.769%，原版同法為 66.734%，差 +0.035 [−0.189, +0.238]。16 張時投影平均比原版同法低 0.415 點 [−0.760, −0.117]。原文結論：有少量目標標註時，先前的 WIDER 修正沒有可見的附加價值。

#### 三　連續位移與同圖歷史修訂

- 直接以 AP75 為目標，評分規約允許在 ±0.5 像素內變動，模型修正限 ±1.5 像素。52 個訓練側問題的上下界都吻合，其中 49 個的最佳保證只是零。只有 YOLOv7、YOLOv7s、YOLOv8n 的垂直方向採用非零位移。
- WIDER 驗證集上，四路融合 V2 相對動態版的 Hard AP75 為 +3.282 點。往右水平移動超過 0.386851 像素就先失去領先。探索性反演的範圍約 0.153 至 0.610 像素。垂直移動在 ±1 像素內仍為正。
- PASCAL-Faces 歷史標註：325 個模型對的 AP75 在初測有 87 對翻轉、複驗 89 對，其中 42 對兩次同向翻轉。兩套框與兩批資料的差距都至少 1 點的有 12 對。AFW 只有一對同向重現，未達 1 點。同時帶沒有確認任一對穩定翻轉。

#### 四　結構剪枝

| 測試 | 主要訊號 | 可支持的判斷 |
|---|---|---|
| 35 個舊 UCR 任務 | 共用最佳化將最差視角的層誤差比從平均解 0.07512 降至 0.06739，但普通最小平方法（OLS）為 0.06170。 | 能勝過同阻尼的平均解，無法勝過 OLS。 |
| 其他五個既有任務 | 手寫數字、語音、活動、FordA、年齡特徵網格分開報告。 | 不能將中間層改善直接當成最終任務改善。這組年齡特徵實驗不是原應用的年齡 MAE。 |
| 20 個額外 UCR 任務 | 輕阻尼版最差視角層誤差比 0.06357，OLS 為 0.06761。直接修復中心化 logits 的版本使平均輸出誤差比降至 0.59757。 | 相對 OLS 的準確率差只 +0.015 點，區間含零。控制中間層失真後，輸出收益縮小。 |
| 12 個新 UCR 加 12 個 UEA 任務 | 兩個骨幹、三個種子、兩種獨立裁切。144 個來源模型、288 次實體裁切。 | 四個預設檢驗均通過，準確率仍低於未剪枝完整模型。 |

- 第三批設定：每個試驗保留三分之一的混合通道或一個注意力頭，或保留四分之一的前饋隱藏通道。解析解用最多 128 個訓練輸入的教師反應。先在任務內平均，再以任務分層重抽 10,000 次。全網乘加量中位數少 19.864%。

| 第三批方法 | 準確率 % | 與完整模型同意率 % | 平均 logits 誤差比 | 最差視角誤差比 | 中間層超標率 % |
|---|---:|---:|---:|---:|---:|
| 完整模型 | 67.330 | 100.00 | 0 | 0 | 0 |
| 直接剪枝 | 62.868 | 82.04 | 121.231 | 149.460 | 100 |
| OLS | 65.631 | 91.23 | 1.000 | 1.000 | 0 |
| 無限制平均解 | 66.071 | 93.00 | 0.648 | 0.692 | 97.92 |
| 整組 5% 保護 | 65.881 | 92.21 | 0.766 | 0.794 | 45.49 |
| 整組 3% 保護 | 65.853 | 92.10 | 0.797 | 0.822 | 3.13 |
| 子集保護的平均解 | 65.857 | 92.16 | 0.776 | 0.815 | 5.90 |
| 子集保護的多情境解 | 65.870 | 92.14 | 0.781 | 0.807 | 5.56 |

- 誤差比先在每個試驗除以自己的 OLS 誤差再聚合，分母很小時會放大比值。任何測試視角超過同一個 5% 限制就記一次超標。
- 比 OLS 的準確率高 +0.238 點，95% 區間 [0.065, 0.424]，校正後下界 +0.042。比同條件平均解只高 +0.012 點 [-0.035, 0.055]。
  - **2026-12-22 更正：這個優勢不成立。** 這裡的 OLS 沒有截距，沿用舊偏置。補上截距後，OLS 本身就多 0.267 點 [0.115, 0.434]，子集保護多情境解減有截距的 OLS 是 −0.029 [−0.162, +0.108]。原紀錄的數字本身能逐筆重現，問題在對照組。見 06 分冊 F.2。
- 子集解的超標率比整組 5% 保護低 39.931 點。平均輸出誤差比比「縮小未受限位移」的做法少 0.16708，最差視角輸出誤差比比相同限制的平均解少 0.00801。
- 事後對照（先求整組 5% 受限解，再縮到相同子集條件）：超標率也是 5.56%，平均輸出誤差比 0.78677。完整子集解低 -0.00568 [-0.0082, -0.0029]，準確率差 +0.020 點，區間含零。
- 整組 3.5%／3.75% 事後插值後，準確率差縮到 +0.007 點。逐一留出後差 +0.006 點。

#### 五　影像分類與權重先驗

- 低標註：四個 ImageNet 骨幹固定。STL-10、Oxford Pets、EuroSAT、DTD、RESISC45 各取三輪互不重複、每類十張的標註。多情境讀出調整的平均從 79.286% 到 80.371%。三方向平均解為 80.419%，比多情境版高 0.048 點。DTD 有七張測試圖與校準側的處理後像素相同，排除後相對判斷不變。
- ImageNet-V2 MatchedFrequency 10,000 張，保留 1,000 類、只裁切一個內部區塊：未剪枝 68.26%、直接剪枝 61.215%、OLS 62.3925%、受限投影 62.3900%。與 OLS 差 -0.0025 點 [-0.040, 0.035]。
- MobileNetV3-L，480 個保留通道（在已看過的影像上）：影像 OLS 改成八階權重先驗後從 42.44% 升到 49.30%。改用正規化尺度與後層權重選通道後，八階 52.09%、一階 52.78%、UDFC 線性補償 53.09%、類別方向混合 53.56%。未剪枝原版為 63.06%。確認測試要另用三批未參與調整的影像。
  - **2026-12-22 更正**：權重先驗勝過影像 OLS 是樣本不足的效應。這一層在池化之後，每張圖只提供一個樣本；對照組沒有利用池化前的各個位置。在卷積層（每張圖有 49 個位置可當樣本）權重先驗沒有幫助；在 GPT-2 的 MLP 上，樣本同樣不足，權重先驗卻更差。見 06 分冊 F.3。

#### 六　使用與判讀

- 主工具包可驗證 28 份模型的輸出權重。座標版有 26 份，八模型壓縮器只接受已知 SHA-256 的 torchvision 權重。
- 未知的部署場景先看原版，把新資料的校準和驗收分開。原文對新穎性或可發表性不作任何保證。
- **想法／未完成**：同一標註條件下的排名敏感性、可核實的子集限制、在不改變任務成本的前提下減少表示誤差。
- **來源**：`reports/universal_delta/README.md`（連結到 `face/public/physical.csv`、`face/coordinate/results.json`、`face/outside/{primary,confirm,fewshot,policy_confirm,calibration_sensitivity,gate_sensitivity,presence}.json`、`face/coordinate/external_{primary,confirm}.json`、`ranking/*.json`、`subset.json` 等）

---

### E.3　實驗重現說明（experiments/universal_delta/README.md）

- **目的**：說明各子研究的來源鎖、離線套件、命令列與重現順序。
- **三個離線 ZIP**：

| 套件 | 可操作內容 | 範例 |
|---|---|---|
| project-g-delta.zip | 最大最小二次解、不確定度、子集限制、PyTorch 模組、AP 事件掃描與 28 份偵測器讀出 | `python3 example.py`、`python3 example_torch.py`、`python3 example_ranking.py` |
| coordinate-delta.zip | 26 份固定 640 的座標變換與對應解碼 | `python3 coordinate.py list` |
| weight-only.zip | 八份 torchvision 檢查點的單處通道裁切與讀出重建 | `python3 compress.py list` |

- **CLI 變體**：`delta-base`（原版）、`delta-plain`（固定四參數）、`delta-minimax`（多情境四參數）、`delta-folded`（改寫讀出權重）、`delta-grid`（改寫解碼座標，需 `--coreml`）。另有 `calibrate-boxes ... --method direct`，以及 `--box-rule rule.json`（自動選回校準時用的原版骨幹，不與其他變換疊加）。
- **環境**：Python 3.12、NumPy 2.2.6、SciPy 1.18.1、PyTorch 2.16.0。WIDER 工作用 ONNX 1.24.0、ONNX Runtime GPU 1.32.0、FP32，停用 TF32。Colab 上的 ImageNet 評估使用 `torch.load(weights_only=True)`。外部照片不送往 Colab。C++ 核對程式使用 C++17。
- **測試**：`experiments.universal_delta.test_{solver,trust,ambiguity,subsets,median}`、`ranking.test_{events,optimize}`。`unittest discover` 需要完整環境。
- **子研究順序**：bench → projection/recover → unseen/robust/frontier（第三批 24 任務）→ face.build/wider/public_report/compare_physical → face.heavier/large_run（17 分箱）→ face.coordinate.prepare/smoke/launch → face.harvest/score primary 與 confirm → face.policy/supplement/repeats/guard/presence → ranking.study/report/diagnostic/simultaneous → ranking.revision/retrace → vision.head/generalization → vision.internal/spectrum → vision.analytic.launch/extended/directed。
- **可追溯性（commit → 鎖檔）**：ec6bfbe → `face/head_lock.json`；0475d13 → `subset_lock.json`；234f6c3 → `vision/analytic/lock.json`；3baad13 → `face/outside/policy_fit.json`；a964a03 → `vision/analytic/controls_lock.json`（另有 `directed_lock.json`）。原文說固定的研究設定「沒有外部預註冊的含義」。
- **來源**：`experiments/universal_delta/README.md`

### E.4　通用 δ 實驗套件 KIT（experiments/universal_delta/face/KIT.md）

- **目的**：project-g-delta.zip 的說明，內容為數值求解器、兩個幾何介面與 28 份讀出層變換。研究版，不保證新任務的準確率。
- **API 與方法**：
  - `solver.moments(X,R)`：由設計矩陣與殘差產生二次模型。`solver.solve(H,G)` 回傳修正、各情境收益與對偶上下界。
  - `trust.solve`：可額外限制其他二次損失。
  - `compress.build`：用完整層的輸出還原窄層。
  - `patch.py list/apply/verify`：只接受雜湊相符的單檔 ONNX。校準用了 WIDER 訓練集的外部參照標註與無標註照片。
  - `xywh.apply`：對已解碼的像素框施加 `constant4[0]` 或 `worst4[0]`，只在原版 NMS 之後使用，不能疊加。
  - PyTorch：`Linearization(model, fit, ["block.0.weight"], rank=8, damping=0.01)`，再呼叫 `.solve("joint"|"mean", witness=check, max_relative=0.2)`。`rank` 限制方向數：先取各組梯度，再用合併的 Gauss–Newton 矩陣向量乘積擴張。`audit["local"]` 是未裁剪、未縮步的局部二次問題，真實輸出另外核對，獨立樣本只做最後一次否決。被拒絕時回傳原模型的評估模式副本。
  - `subsets.Domain.data(X, R, keep=0.85, budget=0.05)`、`ambiguity.critical(M,G)`（半徑上下界與反例）、`ambiguity.solve(H,G,M,radius)`、`ambiguity.response_radius`、`prior.moment(kernel, mean, scale, "hardswish")` 搭配 `prior.projection`。
  - `example_ranking.py`：每張圖輸入依分數降序的 N×5 框（左上、寬高、分數），標註為 M×4 框加 M×3 有效旗標。沒有標註的影像略過。一次只分析一軸，兩個單軸界不能當成二維保證。
- **協定**：單次置中 640 輸入、0.05 分數篩選、0.4 NMS、每圖最多 750。26 個主要偵測器與 2 個 17 分箱 YOLOv6 分開報告。
- **限制**：所有參照帶同一偏移時，單靠共識無法識別這個偏移。教師全體一致不能證明它們共同正確。
- **來源**：`experiments/universal_delta/face/KIT.md`

### E.5　少量標註的人臉框校準（experiments/universal_delta/face/BOX.md）

- **目的**：說明規則檔格式。每份規則是四個框偏移統計加來源模型識別碼，不含影像、身分或權重。
- **檔名**：資料來源、模型代號、初測標註圖數（16／64）。AFW 與 PASCAL 用修訂標註，mmd 是 Medical Mask，oi 是 Open Images。例：`rules/pascal-y7-16.json`。
- **輸入 JSONL**：`{"image":"a.jpg","boxes_xywh":[[110,58,90,105],...],"scene":"indoor-01"}`。座標為原始像素的左上 x、y、寬、高。同一場景的連拍用同一個代號。
- **方法參數**：
  - direct：分數 ≥ 0.4、最短邊 ≥ 1 像素，以 0.45 互為最佳 IoU 配對，估中心與對數尺寸偏移的中位數。有效配對少於四組時保持原狀。
  - presence／projection／certified：以場景為單位，至少需要 8 個有配對的不同場景。後兩者可能過於保守，三者都不保證 AP 改善。
  - 只調整 NMS 後的座標，候選名單與分數不變。被拒絕時用零修正，已有同名檔時不覆寫。
- （由文字整理）direct 規則：$\hat\delta_j=\operatorname{median}_{(p,g)\in\mathcal M}\,\delta_j(p,g)$，其中 $\mathcal M=\{(p,g):\text{互為最佳},\ \mathrm{IoU}(p,g)\ge0.45,\ s_p\ge0.4,\ \min(w_p,h_p)\ge1\}$；若 $|\mathcal M|<4$ 則 $\hat\delta=0$。
- **限制**：框定義不同時可能退步，不適合當任意來源的預設值。校準與驗收要分開，避免同一人臉、場景或連拍在兩邊重複。
- **來源**：`experiments/universal_delta/face/BOX.md`

### E.6　固定 640 座標修正版（experiments/universal_delta/face/coordinate/COORDINATE.md）

- **目的**：coordinate-delta.zip，只處理 26 個清單內的原始 ONNX（relocated／座標版）。
- **方法**：必須使用配套的解碼函式。部分網路只換解碼用的先驗框（ONNX 不變）。部分改動圖內座標表，或同時調整線性讀出與原本扣除的補邊位置。全部用預先校準的係數，不增加網路運算節點，但可能增加靜態表格。只支援 640。
- **API**：`inputs(key, image)` 回傳 `blob, geometry`；`boxes(key, output, geometry)` 回傳原圖上的 x, y, width, height, score，尚未做 NMS。
- **協定**：分數嚴格大於 0.05、最多 5,000 個候選、IoU 0.4、最多 750 個結果。完全重現要用 `--variant delta-grid`。
- **限制**：WIDER 是校準來源，跨框定義使用前要和原版配對驗收。不保證純權重、未知資料集或等延遲下的改善。
- **來源**：`experiments/universal_delta/face/coordinate/COORDINATE.md`

### E.7　從權重修復已裁切的影像模型（experiments/universal_delta/vision/analytic/PORTABLE.md）

- **目的**：weight-only.zip。把 torchvision FP32 分類器的一處隱藏層或通道寬度減半，修正下一個仿射映射，保留 1,000 類。不需要影像、教師或標註。
- **方法（`--method`）**：
  - `naive`：只裁切。固定保留名單，依正規化尺度與後續讀出權重範數排序。ConvNeXt 用合併 LayerNorm 後的濾波器範數。
  - `linear`／`quadratic`／`analytic`：Hermite 1／2／8 階二階矩近似（對應 theory §5 的 $C^{(L)}$，$L=1,2,8$），池化時假設位置獨立。
  - `udfc`：UDFC 線性重建式，秩虧時用最小範數解。`udfc_ridge`：加相對阻尼 0.001。ConvNeXt 沒有 BN，屬於仿射延伸。
  - `mean`／`joint`／`uncertain`：在多種矩假設下求解，只有這些有數值界。
  - `directed`：類別敏感方向（theory §5 延伸）。`half`：directed 與線性重建各半。`naive_half`、`quadratic_half` 為對照。
- **限制**：剪掉一半通道不等於整網加速一倍，通常會損失精度。已存在的檔案拒絕覆寫，原始模型使用 SHA-256 白名單（`sources.json`）。
- **來源**：`experiments/universal_delta/vision/analytic/PORTABLE.md`

### E.8　三份計畫 JSON（protocol 摘要）

**(a) `face/coordinate/outside_plan.json`：座標版外部後續**
- scope：對兩批已開啟的外部 cohort 做事後追測。640 座標配方與投影平均在第一次外部彙總前已鎖在本機 git checkpoint，但「加測」的決定是事後的。不與原八項方向檢驗合併，也不算新的獨立測試。
- models：相同的 26 個 pinned 來源。relocated 用本機 CLI 的 Core ML（含 CPU fallback）重跑。projected average 用與舊 minimax 相同的讀出基底獨立重載。base、projected minimax、constant4 沿用既有 Core ML 面板輸出。不把影像送到遠端。另做小型 baseline 解碼核對，以界定解碼差異。
- targets：每 cohort、每 domain 的 AP50／AP75。複驗面板上，以初測前 16／64 張分別校準 original、projected mean、minimax、relocation。重用既有的 4000 次配對場景抽樣，全部對照為描述性。
- arms：`["base","folded","average","relocated","constant4","canvas4"]`

**(b) `face/query_plan.json`：一框標註（主動查詢）預算模擬**
- scope：在已用過的外部影像上做事後模擬。oracle 能為指定的預測臉找到既有標註，也可以拒絕。不主張真實點擊成本或盲測品質。
- donor：固定一個 YOLOv7 release，每場景選 post-NMS 最高原始置信度、score ≥ .4、兩邊 ≥ 1 的臉。結果排除整個 YOLOv7 家族（剩 24 個 checkpoint、8 個家族），所有目標模型共用同一組每資料集四係數，只移動 post-NMS 框。
- protocol：重放先前 256 個巢狀順序（每 domain 64 個初測場景），每個複驗重抽沿用相同的 4 組場景 bootstrap 權重。標註預算為 1, 2, 4, 8, 16，每次查詢最多回傳一個有效參照。配對門檻為連續 IoU ≥ .45，失敗的請求也計成本。uniform 策略取下一個合格場景，confidence 策略在同一個 64 張窗口內取前 n 個最高置信度。四個向量分量為中位數正規化中心位移與對數尺寸比，沒有支援時位移為零。
- cost：整張圖校準（random first n）要標全部的臉，框數不對等。在同樣 24 個複驗 checkpoint 上比較 one-box 與完整 direct16。要揭露篩選池大小、提案數、成功請求數、跳過的影像，以及全圖參照中的有效標註數。
- outcomes：AP50／AP75 百分點，domain 等權，domain 內八個合格家族平衡。報告隨機校準的散布，以及校準加測試的合併散布。原文定位為「experimental budget study only」。

**(c) `face/residual/plan.json`：SCRFD-34G 條件殘差與排序修正（探索）**
- scope：在 WIDER 26 模型結果之後進行。兩個 SCRFD-34G 歷史 640 驗證封存都已檢查過，所以只是探索，不是新盲測。保留原 ONNX 權重與 post-NMS 成員，逐框 CPU 運算另外計時。checkpoints：`["start","robust"]`。
- calibration：使用其他校準研究相同的前 320 張 WIDER fit 圖，現在帶標註。在 6 張圖上把重擷取的輸入回應與原封存核對。前 224 張擬合條件幾何與真配對機率，後 96 張從 {0,1/4,1/2,1} 選增益尺度。歷史網路可能訓練過這些圖。
- geometry：中心以預測寬高正規化，配上 log 寬與 log 高。配對條件為互為最佳 IoU > 0.35、置信度 ≥ 0.10，原始殘差設界。對 inverse projected size、aspect、confidence、letterbox position 做回歸，inverse scale ridge 為 .02。除了 pooled 估計，另用四個互斥 event-group fold，比較算術平均與 minimax 求解器。常數中位數與不修改為對照。
  （由文字整理）$\;\hat\delta(x)=\beta^\top\phi(x),\ \phi=(1,\,1/\text{size},\,\text{aspect},\,\text{conf},\,\text{letterbox pos},\dots)$，以 ridge 估計（原文只寫 ".02 inverse scale ridge"，正則形式未詳述）。
- ordering：保留 NMS 後原名單（含低分）。以 logistic 殘差疊加在舊 logit 上，回歸計數提案的 TP 旗標，特徵交互含尺寸效應。在 logit 空間內插修正。純排序對照用新順序重新分配相同的分數。提案數固定，置信度限制在 (0.05,1)。
  （由文字整理）$\;\operatorname{logit}s'=\operatorname{logit}s+\gamma\,\psi(x)^\top\eta,\ \gamma\in\{0,\tfrac14,\tfrac12,1\}$
- assessment：分別評估幾何單獨、排序單獨、兩者合用、mean／minimax、常數與非線性排序對照。主要候選為條件平均解加學得的排序調整，在後 96 張上選擇。WIDER 分數不參與任何選擇。在官方三個 mask 上算 AP50／AP75，用 61 個配對事件類別抽樣，揭露所有 arm 的反轉。百分位區間屬探索性。

- **來源**：`experiments/universal_delta/face/coordinate/outside_plan.json`、`experiments/universal_delta/face/query_plan.json`、`experiments/universal_delta/face/residual/plan.json`

---

### E.9　讓辨識模型先驗證，再借用上下文：CVRM（reports/跨領域 辨識 算子設計.md）

- **問題／目的**：設計交叉驗證殘差混合算子（CVRM）。近處與遠處特徵各自預測一個區塊，用半個區塊的結果決定另一半要借用多少，兩者都可以拒用。原生核心用六項統計量，不建 $N\times N$ 分數矩陣。
- **主結論（原文）**：五任務、六種混合、三種子共 90 次訓練中，「預設動態閘控在五項任務都未取得最高平均表現」。FordA 上固定各半 85.56%、動態 CVRM 80.43%。目前保留 Project G v1.2，把省資料搬移的實作與動態選權的研究分開推進。不主張首創，也不主張全面超越 OpenCV／YOLO。
  - **2026-12-22 更正**：後來的 44 個確認任務顯示，動態門控比固定各半高約 0.6 點，但 CVRM 整個家族不比不混合好（−0.02 點 [−0.71, 0.69]）。FordA 上固定各半較好是單一任務的現象。見 06 分冊 F.1。
- **文獻**：80 篇（混合與回歸 30、跨模態 26、輕量 27，去除 XCiT、FlashAttention、Focal Modulation 三篇重複）。最接近的先例是 Guided Image Filtering、Test-time regression、Local Linear Attention、FocalNet、H2GCN、SimAM、Stacked Regressions、Transformers as Statisticians。反例數據：DSFD 表 5 中 ResNet-101 換 SE-ResNet-101，ImageNet Top-1 77.44%→78.42%，WIDER Hard AP 90.1%→88.6%。FocalNet-B 對 Swin-B 在 ELEVATER 上平均 +0.8，單項 −7.6。

**定義**：每筆輸入獨立處理。位置數 $N$、通道 $C$、頭數 $H$、值寬 $d=C/H$。無偏置線性投影產生標量鍵 $k_i$（經 $\tanh$ 限在 $[-1,1]$）與 $v_i\in\mathbb R^d$，沒有查詢投影。目標區塊 $T$；近域 $L$ 為相鄰塊（二維含上下）；遠域 $R$ 為扣掉 $T$ 與 $L$ 的其他塊。$T$ 依奇偶（一維）或棋盤（二維）切成 $A,B$。$L,R,A,B$ 互不重疊，至少三塊。例：$8\times8$ 影像切四塊 $4\times4$。

**一次統計擬合**（$S\in\{L,R\}$，$\lambda=0.1$，截距不懲罰）：

$$
\begin{aligned}
(a_S,b_S)&=\underset{a,b}{\arg\min}\,\left[
\frac{1}{n_S}\sum_{j\in S}\|v_j-a-bk_j\|_2^2+\lambda\|b\|_2^2\right],\\
b_S&=\frac{\overline{kv}_S-\bar k_S\bar v_S}
{\max(0,\overline{k^2}_S-\bar k_S^2)+\lambda},\\
a_S&=\bar v_S-b_S\bar k_S,\qquad p_{S,i}=a_S+b_S k_i.
\end{aligned}
$$

支援集為空時輸出零。近、遠域先各算未中心化的加總再中心化，直接相減兩個已中心化的共變異會出錯。

**權重（總和可小於一）**：$D_B=[p_L,p_R]$，$V_B$ 為攤平的真實特徵值，$E_B=\|V_B\|_2^2$，$S_B=E_B+\|D_B\|_F^2+10^{-6}$，$\rho=0.075$，$m=0.02$：

$$
w_B=\underset{w\ge 0,\ \mathbf{1}^\top w\le 1}{\arg\min}\,
\underbrace{\|V_B-D_Bw\|_2^2+\rho S_B\|w\|_2^2
+2m E_B\mathbf{1}^\top w}_{J_B(w)} .
$$

令 $G=D_B^\top D_B+\rho S_B I$，$q=D_B^\top V_B-mE_B\mathbf{1}$。先算 $G^{-1}q$。出現負值時，比較兩條座標軸上的極小（含原點）。總和超過一時，最優點在邊界上：

$$
w_1=\operatorname{clip}_{[0,1]}
\frac{q_1-q_2+G_{22}-G_{12}}{G_{11}+G_{22}-2G_{12}},
\qquad w_2=1-w_1.
$$

兩個內積都 $\le mE_B$ 時兩權重同時歸零。對 $i\in A$，$z_i=w_{B,1}p_{L,i}+w_{B,2}p_{R,i}$，$B$ 則交換角色。各頭串接後經無偏置的輸出投影，回傳殘差修正量（所有頭都拒用時保留原特徵）。

**保證與反例**（精確算術，$\rho>0,m\ge0$）：

$$
\|V_B-D_Bw_B\|_2^2\ \le\ J_B(w_B)\ \le\ J_B(0)=\|V_B\|_2^2.
$$

比較基準只是「在驗證折用零預測」。反例：單頭單通道，近域恆預測 1、遠域恆預測 0，$V_B=1$、$V_A=-1$，則 $w_{B,1}=0.98/(1+0.075\times2.000001)\approx0.852$。$A$ 的平方誤差由 1 增到 $(-1-0.852)^2\approx3.43$（標題寫「多錯 2.43」）。

**兩折差異診斷**（報告提出）：$r_F=D_F^\top V_F/\ell_F$，$M_F=D_F^\top D_F/\ell_F$，$\Delta_F=2w^\top r_F-w^\top M_Fw$，

$$
\Delta_A \ge \Delta_B-2\|w\|_1\|r_A-r_B\|_\infty
-\|w\|_1^2\|M_A-M_B\|_{\max}.
$$

右側為正時，$A$ 折也比零預測準。不能把 $r_A$ 回傳給替 $A$ 決策的閘門。FordA 種子 137 的 396,000 個決策中，「92.45% 的決策下界為正」，只有 0.83% 套到目標折後比零預測更差。

**六項摘要**：

$$
(n,\ s,\ t,\ u,\ p,\ e)=
\left(\sum 1,\ \sum k,\ \sum k^2,\ \sum v,\ \sum kv,\ \sum\|v\|_2^2\right).
$$

共 $2d+4$ 個純量。遠域 = 總摘要 − 本塊 − 近域。

$$
\begin{aligned}
\langle p_i,p_j\rangle&=n\,a_i^\top a_j+s(a_i^\top b_j+b_i^\top a_j)+t\,b_i^\top b_j,\\
\langle p_i,V\rangle&=a_i^\top u+b_i^\top p,\qquad \|V\|^2=e.
\end{aligned}
$$

求得權重後，合併 $a_*=w_1a_L+w_2a_R$、$b_*=w_1b_L+w_2b_R$，再寫回 $a_*+b_*k_i$。工作量為 $O(NC+G_b\delta(C+H))$，兩折摘要共 $2G_bH(2d+4)$ 個純量，兩個密集投影每位置 $C(C+H)+C^2$ 次乘加。

**數據**：

| 任務 | 動態 CVRM | 固定各半 | 六組中最佳平均表現 |
| --- | ---: | ---: | --- |
| 手寫數字 | 96.67% | 96.89% | 固定各半與逐通道卷積，96.89% |
| 口說數字 | 97.02% | 96.91% | 無混合，97.23% |
| 活動辨識 | 90.66% | 91.36% | 完整注意力，91.46% |
| 人臉估齡 | 7.376 歲 | 7.411 歲 | 完整注意力，7.294 歲 |
| FordA 工程追測 | 80.43% | 85.56% | 固定各半，85.56% |

- 資料：手寫數字為 $8\times8$；口說數字為 13 維 MFCC 插值到 32 位置；活動訊號為 128 點按四點平均成 32；估齡為凍結骨幹特徵 $8\times8\times32$（256 通道每八個取平均）；FordA 為 3,601／1,320 筆、500 位置、6 輪。FordA：固定各半 85.56% ± 2.81、CVRM 80.43% ± 2.60、完整注意力 79.24% ± 3.42（三種子的樣本標準差）。
- 微基準（M1 Pro、FP32、單執行緒、batch 1、24 通道 3 頭）：32 位置時 CVRM 37.5 µs、注意力 25.8 µs；4,096 位置時 CVRM 603.0 µs、注意力 58,206.3 µs、逐通道卷積 223.2 µs；核心暫存 160.8 KiB。
- FordA 整流程中位延遲：固定各半 307.5、CVRM 315.4、注意力 1,291.0、逐通道卷積 276.6、無混合 206.9 µs。原生與 PyTorch 實作在 1,320 筆上類別都一致，最大絕對差 $1.67\times10^{-6}$。
- 凍結干預：決策平移一格，82.05%→79.02%；推論時改成固定各半，降到 51.74%。所以固定版本必須獨立訓練。
- 前版系統（不能歸給 CVRM）：部署 AP50 72.10%、固定 640 補邊 58.19%、YOLOv8n-face 67.22%。
- **想法／未完成**：以獨立訓練的固定各半為 FordA 起點，逐一移除近域、遠域與斜率。同解析度只替換一個區塊，拆開量小臉召回、定位點、固定誤認率下的接受率、估齡誤差。做等延遲比較。串流版要限制在可見前綴，並測試「改未來訊號，過去輸出不變」。圖或點雲要測重排等變。原型尚未涵蓋這些。
- **來源**：`reports/跨領域 辨識 算子設計.md`（實作：`experiments/cvrm/{operator.py,kernel.cpp,fused.py,checks.py,train.py,data.py,age_maps.py,demo.html}`；紀錄：`reports/CVRM.md`、`reports/cvrm_runs.json`、`reports/NATIVE.md`）

### E.10　文獻筆記：混合與回歸（research_notes/跨領域 辨識 算子設計/混合與回歸.md）

- **目的**：30 篇文獻，判斷局部／遠域回歸混合、以另一折誤差選專家的先例與保證。
- **公式（原文為純文字，照錄）**：
  - 加權矩：n=Σw、s=Σwk、t=Σwk²、u=Σwv、p=Σwkv。對 n>0，最小化平均擬合平方誤差加 λ‖a‖²，得 a=(p−su/n)/(t−s²/n+nλ)，b=u/n−a·s/n，預測 b+aq。用總和平方誤差時，分母最後一項改為 λ。注意：這裡 a 是斜率、b 是截距，與 CVRM 報告的記號相反。
  - 門控：E=‖V‖²，S=E+‖D‖²_F+10⁻⁶，J(w)=‖V−Dw‖²+ρS‖w‖²+2mE(w₁+w₂)，w≥0、w₁+w₂≤1，ρ=0.075、m=0.02。G=DᵀD+ρSI，b=DᵀV−mE·1。保證為 ‖V_B−D_Bw_B‖²≤J_B(w_B)≤J_B(0)=‖V_B‖²。反例 w₁≈0.852，誤差 1→3.43。
  - 嶺回歸留一殘差（Cawley）：普通殘差 /(1−hᵢᵢ)，不能套到依輸入重算的投影。
- **重點**：Guided Filter §3.1 式 3–8 是最直接的對照，Stacked Regressions 是最該加入的組合對照。Noise2Self 命題 1 的獨立性條件不能直接沿用。最小消融清單：無混合、均值、單支仿射、固定平均、同折門控、交叉門控、有無拒用、無懲罰堆疊、精確非負解。可證偽輸入包括單值、零方差、全遮罩、奇數長度、重複紋理、跨界棋盤等。
- **Gaps**：沒有證據支持「首創回歸式注意力」，也未排除專利。
- **來源**：`research_notes/跨領域 辨識 算子設計/混合與回歸.md`

### E.11　文獻筆記：跨模態與歸納偏好（research_notes/跨領域 辨識 算子設計/跨模態與歸納偏好.md）

- **目的**：26 篇，判斷序列、影像、集合／點雲／圖之間的遷移條件，以及如何防止被讀出或預處理誤導。
- **原文報告的數字（各作者條件）**：
  - TCN（約 70K 參數，打亂 MNIST）97.2% vs LSTM 85.7%；PTB 困惑度 88.68 vs 78.93。
  - Conformer dev-other：4.4% / 4.5% / 4.9%。
  - Emformer：test-other 8.37%→7.75%，RTF 0.30→0.33。
  - ConvNeXt：3×3→7×7 從 79.9% 到 80.6%。
  - Swin：+1.1 / +2.8 / +2.8。
  - VMamba：82.26% / 82.60%（有 DWConv），80.88% / 82.25%（無）。
  - Demystify Mamba：77.6%→78.4%，吞吐 1,152→743；CPE 81.7% / 1,099；無正規化 72.4%。
  - PointNet++ 點數 1,024→256，下降不到 1%。
  - ROCKET：32 勝 2 平 6 負。
  - CauKer：0.7810–0.7854，DotProduct 76.79%、RBF 78.07%。
  - TiCT 名次 3.13 / 5.01 / 2.04。
  - TimEE：78.21% vs 80.32%。
- **公式**：排列等變單元測試 $F(PX,PAP^T)=PF(X,A)$。
- **建議**：串流版用前綴，先查詢、再輸出、後寫入。視覺版測旋轉 90°、翻轉、視窗邊界。試驗矩陣要含錯置門控與只加輸出通道的負對照。辨識結果分領域報告，不用總平均掩蓋。
- **來源**：`research_notes/跨領域 辨識 算子設計/跨模態與歸納偏好.md`

### E.12　文獻筆記：輕量辨識與算子執行（research_notes/跨領域 辨識 算子設計/輕量辨識與算子執行.md）

- **目的**：27 篇，判斷先例（SimAM、GSoP、XCiT 等）、M1 Pro 延遲如何驗收，以及如何在人臉任務上證偽「全面領先」。
- **公式／估計（推導，非實測）**：區塊未中心化統計 G=Σkkᵀ、B=Σkvᵀ，以總量減本區得到背景。中心化時要連同計數、Σk、Σv 一起相減。每區解 (G+λI)A=B，成本約 O(N(r²+rd)+S(r³+r²d))，用 Cholesky 多右側求解；只保留統計時約 S(r²+rd) 個標量。
- **原文數字（各作者條件）**：
  - ECA k=3 77.43% vs SE-Var3 77.42%。
  - MobileNetV4：效率提升逾 20%，Top-1 −0.06。
  - FasterNet PConv：1/4 比例時 FLOPs 1/16、讀寫約 1/4。
  - EfficientNetV2：吞吐 155→216，全網 19.3M→132.0M 參數、82.8%→81.7%。
  - MobileOne：1.53 / 2.10 / 2.62 ms。
  - FastViT：延遲減少 25.1% / 43.9%。
  - EfficientViT：44.26% 時間花在記憶體操作。
  - FA-2：A100 312 TFLOP/s 對比 19.5 TFLOP/s。
  - SCRFD：78.93% 的臉小於 32×32，Hard 67.32→74.47→77.87。
  - RetinaFace：NME 2.72%→2.21%，失敗率 26.31%→9.37%。
  - DSFD：77.44% / 78.42%，Hard 90.1% / 88.6%。
  - MobileFaceNets：88.81% / 90.67%，49 / 50 ms。
  - FaceLiVTv2：0.63 / 0.54 ms。
- **建議**：分兩條評測線，(1) 固定解析度替換一個區塊，(2) 固定部署預算。框、五點、身分、估齡分開量。事先定義刪除條件：打散區塊不影響、對角近似同分、非排除版同樣穩定、同成本卷積更好、優勢只來自額外像素，任一成立就刪除對應部件。
- **Gaps**：沒有新算子在 Apple CPU／GPU／ANE 上的成對量測。本筆記沒有執行新實驗。
- **來源**：`research_notes/跨領域 辨識 算子設計/輕量辨識與算子執行.md`

### E.13　互動課程（research_notes/project_g_course_zh.html）

- 單檔 HTML（約 88.7 KB），標題為「從一張臉讀懂 Project G ｜14 堂互動課」。這是面向非專業讀者的中文互動教材，不是實驗紀錄，本次沒有從中擷取數據。
- 各課標題：找到臉、認出人、猜年齡；照片如何交給數學處理；小臉為何更容易漏；AP 的意義（「只喊一次，剛好喊對，算滿分嗎？」）；名字從哪裡來；估齡誤差；歷次改動；「框的大小已經對了，只差往右兩格」（對應幾何修正）；NMS 排序；誤報減少為何總分下降；「多了 0.0279 點，能宣布成功嗎？」（統計判讀）；「附近和遠方的線索，該相信哪一邊？」（對應 CVRM）；如何判讀下一份報告。
- **來源**：`research_notes/project_g_course_zh.html`
