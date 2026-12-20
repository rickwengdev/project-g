"""Produce the paged Chinese technical note from the final aggregate receipts."""

from html import escape

from .core import BASE, DIRECT
from .panels import SPLITS
from .report import LABELS, ORDER, dataset, read

STYLE = """
@page{size:A4;margin:0}
*{box-sizing:border-box}
body{margin:0;color:#162e3a;font:10.5pt/1.68 "PingFang TC","Noto Sans CJK TC","Microsoft JhengHei",sans-serif;font-variant-numeric:tabular-nums;background:#e4e9e9}
.page{display:block;position:relative;background:white;margin:0 auto 20px;width:210mm;height:297mm;padding:14mm 17mm 17mm;break-after:page}
.page:last-child{break-after:auto}header,footer{font:8.5pt/1.4 "Helvetica Neue","PingFang TC",sans-serif;display:flex;justify-content:space-between;letter-spacing:.025em;color:#486371}
header{border-top:2pt solid #133c4a;padding:3mm 0 6mm}
footer{position:absolute;bottom:10mm;left:17mm;right:17mm;border-top:.6pt solid #b0c5c6;padding-top:2mm}
h1{font-size:24pt;letter-spacing:-.03em;margin:0 0 1mm;line-height:1.29}
h2{font-size:18pt;line-height:1.4;margin:0 0 4mm;letter-spacing:-.02em}
h3{font-size:12pt;color:#006653;margin:4.6mm 0 1.4mm;line-height:1.45}
p{margin:0 0 2.5mm;text-align:justify}a{color:#09576c}
.sub{font-size:14pt;color:#016b5c;margin-bottom:5mm}
.lead{border-left:2.5pt solid #038876;padding:2.1mm 3mm 2.1mm 4mm;background:#f1f7f5;margin:3mm 0 4mm}
.num{font-family:"Helvetica Neue",Arial,sans-serif}
.meta{font-family:"Helvetica Neue","PingFang TC",sans-serif;font-size:8.6pt;line-height:1.52;color:#4b6270;margin:1.7mm 0 3mm}
table{width:100%;border-collapse:collapse;text-align:right;font-size:9.25pt;line-height:1.45;margin:2mm 0;font-variant-numeric:tabular-nums}
th{background:#e6f1ee;font-weight:600;color:#183a3d}
td,th{padding:1.45mm 1.45mm;border-bottom:.5pt solid #d0dcdc;white-space:nowrap}
td:first-child,th:first-child{text-align:left}
.wide{font-size:8.4pt;line-height:1.35}
.wide td,.wide th{padding:1.03mm .93mm}
.tight td,.tight th{padding:1.08mm 1.3mm}
tr.focus td{background:#f4f3e7;font-weight:600}
.formula{font-family:"Times New Roman","PingFang TC",serif;letter-spacing:.01em;text-align:center;font-size:12pt;padding:1.5mm 1mm;margin:1.3mm 0 2.5mm;background:#f1f5f6}
.pos{color:#006754}.neg{color:#9c3916}
svg{width:100%;height:auto;display:block;margin:2mm 0}
.legend{display:flex;gap:6mm;margin-bottom:2mm;font-size:9.6pt}
.dual{display:grid;grid-template-columns:1fr 1fr;gap:5mm}
.dual p{font-size:9.6pt}
.refs{font-size:8.7pt;line-height:1.48;margin-top:1.5mm;color:#405860}
.refs p{margin:1.1mm 0;text-align:left}
@media print{body{background:white}.page{margin:0}*{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
"""


def number(x):
    return f"{x:+.3f}"


def table(columns, rows, css="", highlights=()):
    h = "".join("<th>" + str(x) + "</th>" for x in columns)
    body = []
    for i, r in enumerate(rows):
        cells = "".join("<td>" + str(x) + "</td>" for x in r)
        body.append(
            "<tr"
            + (' class="focus"' if i in highlights else "")
            + ">"
            + cells
            + "</tr>"
        )
    return (
        '<table class="'
        + css
        + '"><thead><tr>'
        + h
        + "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table>"
    )


def chart(panels):
    # Relative positions encode only AP50. AP75 is numeric to avoid mixing axis scales.
    rows = [(s, k, panels[s]["macro"][k]) for s in SPLITS for k in DIRECT]
    limit = max(abs(b) for _, _, x in rows for b in x["vs_base"]["ci95_pp"]) * 1.1
    scale = lambda x: 287 + 132 * x / limit
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 670 255" role="img" aria-label="兩個主方法的平均 AP50 差值和區間">'
    ]

    def label(x, y, text, anchor="start", color="#183c48", weight="450"):
        svg.append(
            f'<text x="{x}" y="{y}" font-family="Helvetica Neue, PingFang TC, sans-serif" font-size="12" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(text))}</text>'
        )

    svg.append('<rect width="670" height="26" fill="#e6f1ee"/>')
    for pos, txt in [
        (7, "面板"),
        (115, "方法"),
        (196, "AP50 差值與 95% 區間"),
        (432, "差值"),
        (513, "區間"),
        (612, "AP75 Δ"),
    ]:
        label(pos, 17, txt, weight="600")
    for i in [1, 3]:
        svg.append(f'<rect y="{26 + i * 55}" width="670" height="55" fill="#f4f7f8"/>')
    svg.append(
        '<path d="M287,26V246" stroke="#869eaa" stroke-width="0.8" stroke-dasharray="3,2"/>'
    )
    for i, (s, k, v) in enumerate(rows):
        r = v["vs_base"]
        lo, hi = r["ci95_pp"]
        y = 43 + i * 27.5
        color = "#2d60a6" if k == "pure" else "#00715c"
        if i % 2 == 0:
            label(
                7,
                y + 16,
                {"extra": "Make ML", "oi": "Open Images"}.get(s, LABELS[s]),
                weight="600",
            )
        label(128, y + 3, "A" if k == "pure" else "B", "middle", color, "700")
        svg.append(
            f'<line x1="{scale(lo)}" x2="{scale(hi)}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="2.5"/>'
        )
        svg.append(f'<circle cx="{scale(r["pp"])}" cy="{y}" r="4" fill="{color}"/>')
        label(468, y + 4, number(r["pp"]), "end", color, "600")
        label(539, y + 4, f"[{number(lo)}, {number(hi)}]", "middle")
        label(662, y + 4, number(v["ap75_pp"]), "end")
    return "".join(svg) + "</svg>"


def write():
    d = dataset()
    p = d["data"]
    dec = d["decision"]
    macro = {s: r["macro"]["adapt"] for s, r in p.items()}
    gate = "、".join(k for k in DIRECT if dec[k]["passes"])
    result = (
        ("符合預設門檻的方法為 " + gate + "。")
        if gate
        else "兩個方法均未通過預設的跨域標準。"
    )
    info = d["info"]

    def head(i, text):
        return f'<section class="page"><header><b>PROJECT G　 /　 人臉偵測研究</b><span>{text}　 ·　 研究草稿</span></header><article>'

    def foot(i):
        return f"</article><footer><span>權重自適應　 /　 weight-transfer-v1　 /　 尚未同儕審查</span><span>{i:02d}　／　05</span></footer></section>"

    a = [
        '<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>人臉偵測頭的權重自適應與跨架構實驗</title><style>'
        + STYLE
        + "</style><body>"
    ]
    a += [
        head(1, "研究問題與主要結果"),
        """
<h1>人臉偵測頭的權重自適應</h1>
<div class="sub">跨架構零校準的效益與可辨識邊界</div>
<p><b>摘要</b>　本研究檢驗在部署前只能取得目標偵測器的權重與解碼規格時，能否修正系統性的定位偏差。方法 A 純由權重推導偏移。方法 B 只從其他架構家族的標註統計學習，再依目標權重分配修正幅度。兩者均離線寫入既有卷積，保持單一骨幹、640 × 640 輸入及相同的神經網路運算量。</p>
""",
        f'<div class="lead"><b>{result}</b> 20 份原始權重分屬八個家族。B 在 UFDD 和 Make ML 有正向證據，但未穩定優於來源等權平均。目標權重資訊的獨立貢獻{"通過" if dec["weight_specific"] else "未通過"}等權與打亂對照的聯合檢驗。</div>',
        '<h3>圖 1　四個留出面板上的平均變化</h3><div class="legend"><b style="color:#2d60a6">A　純權重</b><b style="color:#00715c">B　跨家族學習</b></div>',
        chart(p),
        """<p class="meta">各值為相對同一權重原版的 AP 百分點。線段為 AP50 單項 95% 配對區間，虛線為零。模型在家族內等權，再對家族等權。AP75 是匹配條件更嚴格的診斷，未與 AP50 共用橫軸。</p>
<h3>研究設計</h3>
<p>四組留出面板各 256 張，共 2,373 個有效臉框、273 張空圖。以 4,000 次影像配對重抽建立區間。先鎖定兩個方法與四個面板的八項比較，再用單側 0.05 / 8 分位數作下界。通過要求每組下界大於零、至少五個家族進步，而且每組平均 AP75 下降不得超過 1 個百分點。</p>
<p>目標權重在轉換時沒有用照片校準。預訓練權重本身可能使用過有標註資料，舊開發照片另作數值驗收。研究只評估人臉框與分數，不推論身分辨識或年齡估計的有效性。</p>
<h3>公開驗證與獨立盲測的差異</h3>
<p>YOLOv7 的 B 版在 WIDER 公開驗證的兩個推論後端均達到預設三項精度目標，但需要 51.715G 卷積乘加。24G 上限內沒有模型同時達標。單一骨幹的改善不代表各家族或資料域都有同樣收益。</p>""",
        foot(1),
    ]
    a += [
        head(2, "方法"),
        """
<h2>1　如何從權重算出修正量</h2>
<p>每個步幅 8、16、32 分別輸出水平和垂直相對位移、兩個對數尺度，以及一個分數斜率。用中心 c、寬高 w 和 h 表示，理想框變換為</p>
<div class="formula">c′<sub>x</sub> = c<sub>x</sub> + d<sub>x</sub>w　　 c′<sub>y</sub> = c<sub>y</sub> + d<sub>y</sub>h　　 w′ = w exp(u)　　 h′ = h exp(v)</div>
<p>在零特徵處將回歸頭微分，以相對中心和對數尺寸統一各個解碼器的單位。對每個輸入通道的方向向量做正規化，再彙整四個能量比例、六個夾角、五個有效支撐度、四個幾何參考值和分類偏置。每層得到 20 維描述子。這類設計受權重空間的置換等變性研究啟發 [1]。</p>
<h3>1.1　純權重 A</h3>
<p>用其他方向無法線性解釋的能量和通道支撐度形成信任係數 T。以零特徵的偏置 b 作小幅反向修正，尺寸係數固定為零，僅衰減分類支撐較弱之層。信任係數只表示結構上的可分離程度，沒有校準成正確機率。</p>
<div class="formula">d<sub>j</sub> = −0.018 T<sub>j</sub> tanh(b<sub>j</sub> / 0.10)　　 ρ<sub>ℓ</sub> = 0.06 (T<sub>ℓ,s</sub> − max<sub>i</sub> T<sub>i,s</sub>)</div>
<p>對無分類支撐的層令 ρ 為零。純權重版的執行不需要來源統計檔。不同權重可以得到相同係數，尤其當參考偏置飽和時。</p>
<h3>1.2　排除目標家族的 B</h3>
<p>每個來源各使用 64 張 WIDER 訓練圖及 64 張舊 UFDD 圖的匿名匹配統計，獨立擬合五個重抽版本，取元素中位數。訓練效用同時考慮 IoU、跨越 0.50 與 0.75 的平滑收益及成對分數排序。優化固定 160 步，沒有重訓骨幹。</p>
<p>每個目標排除同家族的全部來源。先讓各來源家族等權，再用描述子距離分配權重，保留 20% 等權成分。合成的尺寸偏移必須得到兩個來源域之區間的同向支持，否則停用該方向，再用信任係數縮減更新。此規則在 22 份權重中的 20 份停用了全部尺寸調整。</p>
<h3>1.3　離線合併的條件</h3>
<p>若同一線性頭可表示通道變換 Az + a，則 W′ = AW、b′ = Ab + a。共享及分組卷積須遵守原有結構 [2]。SCRFD 的對邊距離可以直接線性合併 [3]。對非線性解碼使用數值積分或聯合邊距分布的一階投影。即使係數 u、v 為零，近似仍可能改變解碼後的實際寬高。</p>""",
        foot(2),
    ]
    a += [
        head(3, "消融與統計"),
        "<h2>2　權重資訊是否提供額外價值？</h2>",
        "<p>完整 A、B 都在每張圖上執行實體 ONNX。其餘消融使用原始輸出的稀疏快取重放。以下差值為 B 減對照，單位為 AP50 百分點。下界採單側 0.05 / 8，八次歸因比較和主假設分開檢驗。各方法都沿用相同提案門檻與非極大值抑制設定。</p>",
        "<h3>表 1　資訊歸因與尺度保護</h3>",
    ]
    rows = []
    for s in SPLITS:
        v = macro[s]
        cells = [LABELS[s]]
        for c in ["equal", "shuffle"]:
            cells += [number(v["vs_" + c]["pp"]), number(v["vs_" + c]["lower8_pp"])]
        rows.append(
            cells
            + [number(v["vs_no_guard"]["pp"]), number(v["vs_legacy_projection"]["pp"])]
        )
    a += [
        table(
            ["面板", "減等權", "下界", "減打亂", "下界", "減無保護", "減舊投影"], rows
        ),
        """<p class="meta">等權控制同時停用相似度和結構信任。打亂控制保留目標信任，只改變描述子與來源專家的配對。最後兩欄為描述性對照，正值代表完整 B 較高。</p>
<h3>表 2　組合效應與穩定性</h3>""",
    ]
    rows = []
    for s in SPLITS:
        c = p[s]["components"]["ap50"]
        d["diag"][s]
        r = read("diagnosis")["panels"][s]["seed_macro_pp"]
        rows.append(
            [
                LABELS[s],
                *[number(c[t]) for t in ("center", "scale", "rank")],
                f"{min(r):+.3f} 至 {max(r):+.3f}",
            ]
        )
    a += [
        table(["面板", "中心", "尺寸", "排序", "五次來源重抽"], rows),
        """<p class="meta">將三個因素依全部六種順序加入，平均邊際貢獻之和等於 B 的總增益。重抽版本共用相同預訓練模型，範圍只反映來源統計的敏感度。</p>
<h3>表 3　更準確的投影是否對應更好的偵測？</h3>
<p>在原始候選和固定語義指令下，比較解碼後的框與理想框。表列相對邊界 RMSE，先對各方向及提案計算，再對版本與面板取中位數，單位為原邊長百分比。投影誤差衡量是否忠實執行指令，與指令是否符合新標註分開判斷。</p>""",
    ]
    a += [
        table(
            ["解碼族", "原投影", "本輪投影", "變化"],
            [
                [k, f"{r['old']:.5f}", f"{r['new']:.5f}", f"{r['new'] - r['old']:+.5f}"]
                for k, r in read("diagnosis")["projection_median"].items()
            ],
            "tight",
        ),
        '<p class="meta">分離式分類與回歸頭無法假設特徵通道逐一對齊。離散分布接近單點時，可調整的邊距梯度會減弱。合成測試還發現，YuNet 若只含較大尺度，平均近似誤差可反向增加。</p>',
        foot(3),
    ]
    a += [
        head(4, "公開驗證與部署"),
        """
<h2>3　跨架構公開驗證與實機成本</h2>
<p>WIDER FACE 公開驗證共 3,226 張，原版及修正版均為單骨幹、單次前向。每列比較相同模型與輸入，權重之外的圖保持一致。以下列出 Hard AP50 百分比和相對原版的差值。較大的權重只用於遷移驗證，保留 24G 的部署上限。</p>
<h3>表 4　公開精度與 Core ML 延遲</h3>""",
    ]
    rows = []
    for k in ORDER:
        y = d["public"][k]
        meta = info[k]
        rows.append(
            [
                k + ("∗" if y["cached"] else ""),
                f"{meta['mac']:.3f}",
                f"{100 * y['base']['hard']:.3f}",
                *[number((y[v]["hard"] - y["base"]["hard"]) * 100) for v in DIRECT],
                *[f"{meta['time'][v]['p50_ms']:.2f}" for v in ("base", *DIRECT)],
            ]
        )
    a += [
        table(
            ["權重", "卷積 G", "原版 AP", "A Δ", "B Δ", "原版 ms", "A ms", "B ms"],
            rows,
            "wide",
        ),
        """<p class="meta">∗ 為沿用同模型雜湊、同 GPU 及 ONNX Runtime 版本的前期分數。每個新版本均重新推論。這是公開驗證，未提交 WIDER 隱藏測試。y5p 是剪枝衍生版，yolo12l 為額外權重。兩者不計入主要估計。</p>
<h3>測速範圍</h3>
<p>精度在 NVIDIA L4 評估。延遲由 Apple M1 Pro 的 Core ML 量測，可回退 CPU。每組另暖機六張，再以三個版本的六種順序各跑十張，包括輸入預處理、網路、解碼和 NMS。網路 MAC 不變仍可能有耗時差異。相機、身分比對和外觀估齡都不在本次範圍。</p>""",
        foot(4),
    ]
    a += [
        head(5, "可辨識邊界與限制"),
        """
<h2>4　權重不能唯一決定的資訊</h2>
<h3>4.1　單一候選的界</h3>
<p>令 J 是兩個正面積矩形的交併比，B 和 B′ 是同一候選的原框及修正框，T 是固定標註。由 Jaccard 距離的三角不等式 [4] 得</p>
<div class="formula">| J(B,T) − J(B′,T) | ≤ 1 − J(B,B′).</div>
<p>當原配對的 IoU 距門檻大於右式，修正不能改變該次匹配是否過線。取 T = B 即達上界。這個界只處理指定配對，不能保證重新指派真值、順序改變或非極大值抑制後的 AP。</p>
<p><b>反例。</b> 對任意不同的矩形 B、B′ 和門檻 τ，若 B′ 面積較大，在 B 內選取面積為原來 τ 倍的帶狀矩形作真值。原框剛好通過，修正框低於門檻。面積相等時，從原框未完全被覆蓋的一側取帶，仍得嚴格不等式。若 B′ 面積較小，改取與 B 同中心且面積為原來 1 / τ 倍的外框，即有相同結論。這是連續、未裁切矩形的最壞情形，不能直接推論特定資料域的平均表現。</p>
<h3>4.2　高分條件可能無解</h3>
<p>附加研究在共享讀出上尋找滿足高分約束的最小能量特徵。對能追溯至 ReLU 的輸入，加入非負限制後，576 組條件有 532 個非零解、8 個原點解及 36 個不可行證書。三個 SCRFD 錨框的分類權重全負，偏置使其分數上限低於 0.447。資訊不足時可以保留原權重。這些探索性分析未替換主假設。</p>
<h3>4.3　外推限制與結論</h3>
<p>測試圖片已排除已知相同檔案，不能排除近似照片和第三方預訓練重疊。FDDB 採橢圓緊包矩形，Make ML 合併三種口罩狀態，可能漏標背景人臉。需另用相同原圖、不同標註規則的配對設計，分離影像差異與標註偏差。現有證據只足以支持相容計算圖的編譯與部分場景的精度改善。</p>
<h3>4.4　接近門檻的事後複核</h3>
<p>YOLOv7 的 B 版在 NVIDIA L4 上的 Easy、Medium、Hard 為 96.917%、95.501%、88.196%。同一批影像在 Mac 上為 96.929%、95.546%、88.211%。按 61 類事件重抽，Hard 相對同一骨幹原版提高 0.265 個百分點，95% 配對區間為 [+0.165, +0.347]。這是跨後端重現，不能當作新的獨立測試。</p>
<h3>參考文獻與證據</h3>
<div class="refs"><p>[1] <a href="https://arxiv.org/abs/2302.14040">Permutation Equivariant Neural Functionals</a>, NeurIPS 2023.</p>
<p>[2] <a href="https://arxiv.org/abs/2101.03697">RepVGG: Making VGG-style ConvNets Great Again</a>, CVPR 2021.</p>
<p>[3] <a href="https://arxiv.org/abs/2105.04714">Sample and Computation Redistribution for Efficient Face Detection</a>, 2021.</p>
<p>[4] <a href="https://arxiv.org/abs/1612.02696">A note on the triangle inequality for the Jaccard distance</a>, 2016.</p>
<p>配套資料包括預先規則、逐模型 AP50 / AP75、1,584 筆條件彙總、1,760 筆來源互換與離線轉換器。所有統計均為本專案的實驗結果，尚未驗證方法首創性。 </p></div>""",
        foot(5),
    ]
    a += [
        """<script>document.documentElement.dataset.clearance=[...document.querySelectorAll('.page')].map(s=>Math.floor(s.querySelector('footer').getBoundingClientRect().top-s.querySelector('article').getBoundingClientRect().bottom)).join(',')</script></body></html>"""
    ]
    dst = BASE / "output/pdf"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "adaptive-head-study-zh.html").write_text("".join(a))


if __name__ == "__main__":
    write()
