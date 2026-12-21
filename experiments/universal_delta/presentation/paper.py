"""Printable and editable Traditional Chinese research note, driven by published aggregates."""

from __future__ import annotations

import sys
from html import escape

import numpy as np

from ..common import BASE, OUT, digest, save
from .data import DOMAINS, DSETS, HERE, MODELS, SPLITS, data, exists, result

PAGES = []
LABELS = {
    "base": "原版",
    "constant4": "原圖固定修正",
    "canonical": "畫布固定修正",
    "ideal_before": "抑制前套用畫布修正",
    "folded": "權重版",
    "average": "平均解權重版",
    "frozen_members": "權重版保留原候選",
    "relocated": "座標版",
}
GREEN = "#007469"
ORANGE = "#ae4d35"


def f(x, n=3):
    return f"{x:.{n}f}"


def sign(x, n=3):
    return f"{x:+.{n}f}"


def ci(x, n=3):
    return "[" + f(x[0], n) + ", " + f(x[1], n) + "]"


def table(labels, rows, *, mark=(), kind=""):
    h = "".join(f"<th>{t}</th>" for t in labels)
    parts = []
    for i, r in enumerate(rows):
        if len(r) != len(labels):
            raise ValueError((r, labels))
        tr = ' class="emph"' if i in mark else ""
        parts.append(f"<tr{tr}>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>")
    return (
        f'<table class="{kind}"><thead><tr>{h}</tr></thead><tbody>'
        + "".join(parts)
        + "</tbody></table>"
    )


def stats(*rows):
    return (
        '<section class="stats">'
        + "".join(
            f'<div><label>{title}</label><div class="value {c}">{v}</div><div class="desc">{hint}</div></div>'
            for title, v, hint, c in rows
        )
        + "</section>"
    )


def note(s, negative=False):
    return (
        '<div class="callout' + (" caution" if negative else "") + '">' + s + "</div>"
    )


def header(k, title, lead):
    return f'<div class="pretitle">{escape(k)}</div><h2>{title}</h2><p class="lead">{lead}</p>'


def fig(w, h, parts):
    return (
        f'<figure><svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">'
        + "".join(parts)
        + "</svg></figure>"
    )


def text(x, y, label, anchor="start", style=""):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" class="{style}">{escape(str(label))}</text>'


def curve(v, axis, x0):
    a, b = x0 + 40, x0 + 310

    def x(p):
        return a + (b - a) * (p + 1) / 2

    def y(p):
        return 39 + (11 - p) * (170 / 18)

    val = v["plot"]
    m = v["bonferroni_sup95"]
    region = [(x(i), y(t + m)) for i, t in val] + [
        (x(i), y(t - m)) for i, t in reversed(val)
    ]
    series = " ".join(f"{x(i):.2f},{y(t):.2f}" for i, t in val)
    points = " ".join(f"{u:.2f},{v:.2f}" for u, v in region)
    lines = [text(a, 17, "水平位移" if axis == "x" else "垂直位移", style="heading")]
    for h in (-5, 0, 5, 10):
        lines.extend(
            (
                text(a - 10, y(h) + 4, str(h), "end"),
                f'<path d="M{a} {y(h)} H{b}" stroke="#dbe3e0"/>',
            )
        )
    for t in (-1, -0.5, 0, 0.5, 1):
        lines.append(text(x(t), 222, f"{t:g}", "middle"))
    lines.extend(
        (
            f'<polygon points="{points}" fill="#c6e7df" opacity=".85"/>',
            f'<path d="M{a} {y(0)} H{b}" stroke="#9d3f2d" stroke-dasharray="4 3"/>',
            f'<polyline points="{series}" stroke="{GREEN}" stroke-width="2" fill="none"/>',
        )
    )
    if axis == "x":
        t = v["radius"]
        lines.extend(
            (
                f'<circle cx="{x(t)}" cy="{y(0)}" r="4" fill="{ORANGE}"/>',
                text(x(t) + 7, y(0) - 7, "0.387", "start", "tag"),
            )
        )
    return lines


def line(rows, labels, colors, *, height=180, lo=0, hi=100, step=20):
    width = 670
    points = []
    xs = np.linspace(47, 635, len(rows[0]))

    def y(p):
        return 32 + (hi - p) / (hi - lo) * height

    for t in range(lo, hi + 1, step):
        points.extend(
            (
                f'<path d="M47 {y(t)} H635" stroke="#dbe3e0"/>',
                text(36, y(t) + 4, str(t), "end"),
            )
        )
    for i, v in enumerate(labels):
        points.append(text(xs[i], height + 53, v, "middle"))
    for r, c in zip(rows, colors, strict=True):
        data = " ".join(f"{x:.1f},{y(q):.1f}" for x, q in zip(xs, r, strict=True))
        points.append(
            f'<polyline points="{data}" fill="none" stroke="{c}" stroke-width="2.3"/>'
        )
        for x, q in zip(xs, r, strict=True):
            points.append(f'<circle cx="{x}" cy="{y(q)}" r="3.6" fill="{c}"/>')
    return fig(width, height + 60, points)


def page(tag, body):
    PAGES.append((tag, body))


def intro(d):
    x = d["rows"]["all"]
    z = d["external"]["confirm"]["averages"]
    demo = d["prune"]["all"]["arms"]
    body = '<div class="pretitle">技術報告　/　2026 年 12 月　/　研究草稿</div>'
    body += '<h1>什麼樣的 δ 值得寫回模型？</h1><p class="lead">人臉定位、結構剪枝與無資料重建中的共同收益、標註偏差及拒絕條件</p>'
    body += '<p class="coverline">同一個求解框架可以修正不同算子。能否改善實際任務，取決於手上有什麼證據能指出偏移方向。</p>'
    body += stats(
        (
            "WIDER Hard AP75",
            sign(x["relocated"][1][2] - x["base"][1][2]),
            "26 個模型，九家族等權",
            "accent",
        ),
        (
            "外部複驗 AP50",
            sign(z["folded"][0] - z["base"][0]),
            "零目標標註，原權重版",
            "negative",
        ),
        (
            "重度剪枝後的準確率",
            sign(demo["subset_joint"]["accuracy"] - demo["ols"]["accuracy"]),
            "24 個時序任務，相對 OLS",
            "accent",
        ),
    )
    body += "<h3>主要發現</h3>"
    body += table(
        ["研究問題", "觀測結果", "目前判斷"],
        [
            [
                "修正放在哪裡",
                "把可直接表示的位移和縮放移至解碼座標，補回大部分非線性投影損失。",
                "在 WIDER 上確認，與固定修正差距小。",
            ],
            [
                "新資料需要什麼",
                "四個來源各用 16 張有標註照片，直接中位數校準將複驗 AP75 從 19.32% 提到 65.13%。",
                "主要收益來自取得當地框定義，直接法已很強。",
            ],
            [
                "如何防止失真",
                "保護校準資料的任意大型子集，測試超標率從 45.49% 降到 5.56%。",
                "同風險下輸出誤差較小，準確率差異不明顯。",
            ],
            [
                "權重能提供什麼",
                "從濾波器方向與正規化統計估計缺失通道的二階矩，直接更新下一層。",
                "須在相同通道遮罩下，和線性重建比較。",
            ],
        ],
        kind="compare",
    )
    body += note(
        "本文所有 AP 與準確率差值都以百分點表示。驗證集、外部複驗與事後診斷分開解讀。沒有證據支持全面超越主流偵測器，也不能由偵測框改善推論身分辨識或估齡同步改善。",
        True,
    )
    body += '<div class="titlebox"><span class="token">PROJECT G　 /　 RESEARCH SERIES</span><p class="caption">報告附有可執行求解器、座標改寫工具和重建實驗。分割與方法採本機版本封存，尚未經外部註冊、同儕審查或獨立團隊重現。</p></div>'
    page("研究摘要", body)


def math():
    body = header(
        "01　/　共同收益",
        "求解前，先定義哪一種錯誤要變小",
        "令 d 是能寫回既有參數的位移。在每個情境 i，以局部二次式估計相同位移帶來的收益。量度不同，最佳修正也會改變。",
    )
    body += '<div class="formula">qᵢ(d) = gᵢᵀd − ½ dᵀHᵢd　　max<sub>d</sub> min<sub>i</sub> qᵢ(d)</div>'
    body += "<p>若希望輸出與目前輸出相差 r，局部導數為 J，則可採 g = JᵀWr，H = JᵀWJ + λI。W 決定重視的資料和座標，λ 抑制不穩定方向。需要正定曲率和明確的參照來源。</p>"
    body += "<h3>有限情境的共同解</h3><p>引入非負、和為 1 的係數 α。以它們加權平均得到 H̄ 與 ḡ。固定係數時消去位移，只需在單純形中求對偶最小值。直接代入所有情境取得下界，對偶值則是上界。</p>"
    body += '<div class="formula">α* = arg min<sub>α</sub> ½ ḡᵀH̄⁻¹ḡ　　 d* = H̄⁻¹ḡ</div>'
    body += "<p>當所有曲率相同，問題等價於在白化後的梯度凸包中找最近原點的點，與多梯度下降有直接關聯。未達數值容許誤差、沒有正收益或真實非線性輸出不通過驗收時，可以拒絕更新。</p>"
    body += "<h3>若所有教師都往同一邊偏</h3><p>假設每個梯度都帶有同一個未知偏差 e，在逆度量下的範數不超過 ρ。最差收益須再扣掉 ρ 乘以 d 在原度量下的範數。保證非零改善的臨界半徑為</p>"
    body += '<div class="formula">ρ* = min<sub>α</sub> ‖Σ αᵢ gᵢ‖<sub>M⁻¹</sub></div>'
    body += "<p>若 ρ 已達臨界值，取負的最近點即可抵消加權梯度，非零方向仍有正的二次成本。若 ρ 嚴格較小，最近點給出的分離方向具有正的線性收益。沿該方向走足夠小的一步即可改善全部局部情境。</p>"
    body += note(
        "成立條件包括有限情境、正定曲率與可行的小步長。臨界值表達的是可容忍誤差，沒有提供真實誤差的上界。教師彼此一致也可能共同偏離標註。"
    )
    body += '<p class="caption">完整假設與證明見隨附的 theory.md。數學形式與既有凸優化相容，評估重點放在可觀察訊號、風險和部署效果。</p>'
    page("方法與可辨識性", body)


def detection(d):
    core = result("face/coordinate/results")
    a = core["mean"]
    body = header(
        "02　/　公開驗證",
        "Hard 的定位改善跨越九個家族",
        "WIDER FACE 驗證集共 3,226 張圖。Easy、Medium、Hard 分別有 7,211、13,319、31,958 個有效目標。先對家族內的檔案取平均，再讓九個家族各占相同權重。",
    )
    body += table(
        ["方法", "Easy 50", "Med. 50", "Hard 50", "Easy 75", "Med. 75", "Hard 75"],
        [
            [LABELS[k], *[f(v) for t in a[k] for v in t]]
            for k in ("base", "constant4", "average", "folded", "relocated")
        ],
        mark=(4,),
    )
    body += '<p class="caption">50 和 75 分別表示 IoU 門檻 0.50 與 0.75。固定單次 640 方形輸入、分數大於 0.05、抑制門檻 0.4。這是本機協定，不能把 AP75 當作官方榜單數字。</p>'
    body += "<h3>Hard 相對原版的差值</h3>"
    family = []
    for k, q in core["families"].items():
        label = (
            f"{k} ({sum(d['meta'][name]['family'] == k for name in core['models'])})"
        )
        family.append(
            [
                label,
                sign(q["relocated"][0][2] - q["base"][0][2]),
                *[
                    sign(q[a][1][2] - q["base"][1][2])
                    for a in ("constant4", "folded", "relocated")
                ],
            ]
        )
    body += table(
        ["家族與權重數", "座標版 AP50", "原圖固定 AP75", "權重版 AP75", "座標版 AP75"],
        family,
        kind="dense",
    )
    body += "<p>在 26 份權重上，權重版與座標版的 Hard AP50 和 AP75 分別都超過自身原版。座標版的 Easy 和 Medium AP50 各只有 14 份改善。檔案之間可能共享訓練與選模流程，不能將勝場當作 26 次獨立試驗。</p>"
    w = core["paired"]["relocated-base"]
    body += note(
        f"按 61 個事件類別配對重抽 4,000 次，座標版相對原版的 Hard AP50 差值為 {sign(w['ap50']['hard'])}，95% 區間 {ci([w['lower95'][0][-1], w['upper95'][0][-1]])}。Hard AP75 差值為 {sign(w['ap75']['hard'])}，區間 {ci([w['lower95'][1][-1], w['upper95'][1][-1]])}。這些區間只反映固定方法及驗證樣本的變動。"
    )
    body += '<p class="caption">校準使用 WIDER 訓練側 160 張有標註的其他家族參照和 160 張無標註的目標回應。沒有外部目標域標註，不代表沒有任何標註或模型輸入。另測的兩份大型 YOLOv6 見附表。</p>'
    page("單骨幹人臉偵測", body)


def mechanism():
    q = result("face/coordinate/results")
    m = q["models"]["yolo8n"]
    parts = q["engineering"]
    total = sum(t["fixed_error"]["rows"] for t in parts.values())
    mismatch = sum(t["fixed_vs_ideal"]["images"] for t in parts.values())
    worst = max(v["fixed_error"]["max"] for v in parts.values())
    body = header(
        "03　/　因果拆解",
        "把修正放回能精確表達它的位置",
        "每份模型各跑四個實體版本，再固定候選名單或改變修正次序。原始及舊權重版的輸入與預測雜湊都須和前次相符。後續結果是同一開發集的事後分析。",
    )
    names = [
        "base",
        "canonical",
        "frozen_members",
        "folded",
        "average",
        "ideal_before",
        "relocated",
    ]
    body += table(
        ["操作順序", "全體 Hard 50", "全體 Hard 75", "8n Hard 50", "8n Hard 75"],
        [
            [LABELS[k], *[f(v[-1]) for v in q["mean"][k]], *[f(v[-1]) for v in m[k]]]
            for k in names
        ],
        mark=(6,),
    )
    body += '<p class="caption">8n 指 YOLOv8n-face。保留原候選一列使用權重版的座標，但仍選擇原版 NMS 留下的同一批候選。畫布固定修正是在抑制後使用理想平移與縮放。</p>'
    body += "<h3>損失出現在哪裡</h3>"
    body += "<p>保持原 NMS 名單，將理想修正換成舊的非線性讀出投影，整體 Hard AP75 下降 0.166 點。放開名單重跑 NMS，只回升 0.002 點。YOLOv8n 的投影損失接近 0.95 點，顯示同一個幾何目標未必能由有限的讀出參數準確實現。</p>"
    body += table(
        ["配對差值", "Hard AP50", "Hard AP75", "AP75 點對點 95% 區間"],
        [
            [
                title,
                sign(t["ap50"]["hard"]),
                sign(t["ap75"]["hard"]),
                ci([t["lower95"][1][2], t["upper95"][1][2]]),
            ]
            for title, t in [
                ("舊權重版減平均解", q["paired"]["folded-average"]),
                ("座標版減舊權重版", q["paired"]["relocated-folded"]),
                ("座標版減原圖固定修正", q["paired"]["relocated-constant4"]),
            ]
        ],
    )
    body += "<h3>部署時改了哪些地方</h3><p>座標版優先使用解碼器已有的先驗框、網格和尺寸倍率。有些模型仍需改寫讀出矩陣與扣除補邊的常數。沒有新增神經網路節點，部分型號需多存約 101 至 202 KB，動態網格版固定為 640 輸入。</p>"
    body += note(
        f"在 {total:,} 個抑制前候選上，座標版和理想修正的最大差為 {worst:.6f} 像素。共有 {mismatch} 個模型與影像組合的抑制名單不同。與簡單四參數法比較，整體增益區間仍包含零。"
    )
    page("座標與權重控制", body)


def external(d):
    body = header(
        "04　/　外部初測與複驗",
        "WIDER 的優勢未延伸到四個新來源",
        "依場景分割初測和複驗，兩批無共同的已辨識場景或相同像素。以同一張照片配對、家族等權，最後平均四個來源。每欄差值均由權重版減原版。",
    )
    rows = []
    for name, stage, ns in [
        ("初測", "primary", [143, 593, 2950, 141]),
        ("複驗", "confirm", [61, 254, 1266, 59]),
    ]:
        data = d["external"][stage]
        for k, n in zip(DOMAINS, ns, strict=True):
            values = data["panels"][k]["averages"]
            a, b = values["base"], values["folded"]
            rows.append(
                [
                    name,
                    DOMAINS[k],
                    f"{n:,}",
                    f(a[0], 2),
                    sign(b[0] - a[0]),
                    f(a[1], 2),
                    sign(b[1] - a[1]),
                ]
            )
        a, b = data["averages"]["base"], data["averages"]["folded"]
        rows.append(
            [
                name,
                "四來源平均",
                f"{sum(ns):,}",
                f(a[0], 2),
                sign(b[0] - a[0]),
                f(a[1], 2),
                sign(b[1] - a[1]),
            ]
        )
    body += table(
        ["分組", "來源", "圖片", "原 AP50", "差值", "原 AP75", "差值"],
        rows,
        mark=(4, 9),
        kind="dense",
    )
    body += '<p class="caption">初測 3,819 個場景、6,468 張有效臉。複驗 1,635 個場景、2,794 張有效臉。四組並非四個獨立標註團隊。未知的預訓練交集與大幅裁切的近似影像仍可能存在。</p>'
    body += "<h3>預先封存的四個 AP75 對照</h3>"
    order = [
        ("worst4-base", "多情境四參數減原版"),
        ("worst4-constant4", "多情境減固定四參數"),
        ("folded-base", "權重版減原版"),
        ("worst_affine-affine4", "多情境減線性對照"),
    ]
    pairs = []
    for k, t in order:
        values = [
            d["external"][v]["contrasts"][k]["AP75"] for v in ("primary", "confirm")
        ]
        pairs.append(
            [t, *[a for v in values for a in [sign(v["pp"]), sign(v["lower8"])]]]
        )
    body += table(
        ["比較", "初測差值", "校正下界", "複驗差值", "校正下界"], pairs, kind="dense"
    )
    body += note(
        "八項檢驗都沒有通過。判定同時要求四個來源的 AP75 都提升，單側 0.05/8 校正下界為正，且整體 AP50 不低於原版超過 0.1 點。複驗 AP75 的普通 95% 區間雖在零上方，校正後的下界仍低於零。",
        True,
    )
    v = result("face/outside/primary")["panels"]["mmd"]["averages"]
    body += f"<p>Medical Mask 的初測 AP50 下降 4.594 點。移除碰邊、配件對應可疑等圖片後，嚴格子集仍下降 {v['base']['strict'][0] - v['folded']['strict'][0]:.3f} 點。漏標或遮擋可以影響絕對分數，這次篩除不足以解釋退步。</p>"
    page("零目標標註", body)


def few(d):
    e = d["external"]["confirm"]
    rep = d["repeats"]
    body = header(
        "05　/　標註訊號的影響",
        "每個來源 16 張校準圖，已改變整體判斷",
        "從初測各來源依固定雜湊順序取圖。只把互為最佳配對的人臉框拿來估計四維中位數，直接用於另一批複驗圖的 NMS 後座標。分數與候選名單保持不變。",
    )
    needed = ("base", "direct16", "peers_after16", "direct64", "peers_after64")
    body += table(
        ["複驗 AP75", "原版", "直接 16", "跨家族 16", "直接 64", "跨家族 64"],
        [
            [title, *[f(row[k][1], 2) for k in needed]]
            for title, row in [
                *[(DOMAINS[k], t["averages"]) for k, t in e["panels"].items()],
                ("四來源平均", e["averages"]),
            ]
        ],
        mark=(4,),
    )
    body += '<p class="caption">數字是每個來源各自的有標註圖數。跨家族版先按 WIDER 座標校準，再由其他模型家族估計各來源的框定義。它不使用目標家族在這批標註圖上的預測，仍然需要目標域的標註。</p>'
    body += "<h3>換 256 組校準照片再試</h3>"
    body += table(
        ["每來源標註數", "直接 AP75", "校準抽樣範圍", "跨家族 AP75", "只需一組配對"],
        [
            [
                str(n),
                f(rep["averages"]["direct"][i]["average"][1], 2),
                ci(rep["averages"]["direct"][i]["random_calibration"][1], 2),
                f(rep["averages"]["peer_after"][i]["average"][1], 2),
                f(rep["averages"]["direct_one"][i]["average"][1], 2),
            ]
            for i, n in enumerate(rep["budgets"])
        ],
        mark=(4,),
        kind="dense",
    )
    body += "<p>預設要有四組有效臉框配對才更新。每來源 16 張時，直接法相對原版平均提升 45.48 點，全部 256 次為正。再抽測試場景後的經驗範圍為 [42.08, 47.60]。這是同一批照片的抽樣敏感度，沒有增加獨立驗證次數。</p>"
    body += note(
        "跨家族版相對直接法在 16 張時平均多 0.30 點，但同時重抽校準與測試時，範圍為 [-0.54, 1.13]。主要效果來自取得標註定義，不能記作多情境求解器的個別貢獻。"
    )
    body += '<p class="caption">直接法不設定新增網路，仍有逐框處理成本。這裡使用相對中心位移與對數寬高。WIDER 校準的固定像素位移和本頁的相對中心位移具有不同單位。</p>'
    page("少量標註的獨立複驗", body)


def guards(d):
    g = d["guard"]
    added = result("face/outside/presence")
    body = header(
        "06　/　拒絕機制",
        "校準證據越嚴，代價可能越高",
        "Open Images 在直接使用 16 張標註時平均退步。以下診斷使用相同 256 組抽樣，對照需要多少配對、是否檢出非零偏差，以及能否保證整個更新改善。這一頁是事後分析。",
    )
    body += "<p>一張照片內先對配對臉取中位數，再以場景為單位，對兩個中心位移與兩個對數尺寸分別建立中位數區間。符號檢驗以 0.05/4 控制四維誤判，至少須有 8 個有效場景。令四維區間為 B。</p>"
    body += '<div class="formula">L(d) = min<sub>b ∈ B</sub> (2 bᵀ d − ‖d‖²)　　 d* = proj<sub>B</sub>(0)</div>'
    rows = []
    for label, a in [
        ("直接中位數", "direct"),
        ("至少八個場景", "count8"),
        ("偏移範數超過 0.1", "fixed_norm"),
        ("整體收益下界為正", "certified"),
        ("最近點保守投影", "projection"),
        ("檢出偏差後直接更新", "any_direct"),
    ]:
        r = added["summary"] if a == "any_direct" else g["aggregate"]
        cases = added["details"] if a == "any_direct" else g["details"]
        coverage = g["aggregate"]["coverage"]["projection" if a == "any_direct" else a][
            2
        ]
        row = r["values"][a][2]["average"]
        rows.append(
            [
                label,
                f(coverage, 2),
                f(row[0], 2),
                f(row[1], 2),
                f(cases["oi"]["values"][a][2]["average"][1], 2),
            ]
        )
    body += table(
        ["16 張時採用的規則", "採用率 %", "平均 AP50", "平均 AP75", "OI AP75"],
        rows,
        mark=(5,),
    )
    body += '<p class="caption">OI 原版 AP75 為 60.35%。直接中位數要求至少四組有效臉框配對。採用率為分來源、家族與重抽樣本等權的非零更新比例。</p>'
    body += "<h3>對「有偏差」和「修正有利」分別驗證</h3><p>若零向量不在區間裡，可拒絕完全無偏的假設。這不足以證明整個經驗位移在每一個合理值下都會改善。要求整體平方距離收益下界為正，會保留 Open Images 原值，卻同時拒絕不少有用的 PASCAL 和 Medical Mask 修正。</p>"
    body += note(
        "檢出偏差後直接更新，整體 AP75 比直接中位數高 0.478 點，但校準與測試一起重抽的經驗範圍為 [-0.606, 3.713]。相對只要求八個場景也僅高 0.131 點。兩個差值都不能支持獨立優勢。",
        True,
    )
    body += '<p class="caption">符號區間要求匹配後的場景近似獨立同分布。此條件、偏差定義以及估計之後的真實 AP 都需要另外確認。區間未控制所有模型與所有資料來源的整體錯誤率。</p>'
    page("標註統計與拒絕", body)


def annotation(d):
    body = header(
        "07　/　同一規則下的排名",
        "不到半像素就能改變一次領先",
        "只改評分標註，不移動模型輸出。以先前固定的四路動態融合和 V2 比較。這是多路方法，與 640 單模型主表分開。",
    )
    t = d["sweep"]
    parts = curve(t["x"]["75"], "x", 0) + curve(t["y"]["75"], "y", 338)
    body += fig(669, 232, parts)
    body += '<p class="caption">橫軸為共同標註位移，單位是像素。縱軸為 V2 減動態版的 Hard AP75，單位是百分點。色帶由 61 個事件類別配對重抽 4,000 次，用整條曲線的最大絕對偏差並校正四條曲線。圖每 0.01 像素取樣，界限按完整事件序列求解。</p>'
    items = []
    for axis, name in [("x", "水平"), ("y", "垂直")]:
        for iou in ("50", "75"):
            r = t[axis][iou]
            items.append(
                [
                    name + " AP" + iou,
                    sign(r["nominal"]),
                    sign(r["minimum"]),
                    sign(r["maximum"]),
                    "> 1" if r["radius"] is None else f(r["radius"], 5),
                ]
            )
    body += table(
        ["方向與分數", "無位移", "最小差值", "最大差值", "失去領先的距離下界"],
        items,
        kind="dense",
    )
    body += "<p>Hard AP75 的水平臨界位置約為 0.387 像素，將同時帶反轉為距離範圍，得到約 0.153 至 0.610 像素。最早的反轉出現在開區間，邊界本身仍領先。AP50 的帶更寬，不能給相同精度的翻轉距離結論。</p>"
    body += '<h3>直接求解不連續的 AP</h3><div class="formula">max<sub>|d| ≤ 1.5</sub> min<sub>|b| ≤ 0.5</sub> [ F(b − d) − F(b) ]</div>'
    body += "<p>沿單軸，重疊面積是分段線性函數。逐一找出門檻接觸、最大配對更替與重複框歸屬的有理數事件。對有限個位移假設求上界，對當前解完整掃描得到下界。在 160 張訓練圖上，52 個單軸問題的上下界都吻合，含 49 次零更新。</p>"
    body += note(
        "只有 YOLOv7、YOLOv7s、YOLOv8n 的垂直方向通過。其驗證集最差 Hard AP75 仍分別高 1.067、0.607、0.589 點。這是特定標註位移集合下的結果，並非對新標註規則的保證。"
    )
    page("連續位移與 AP", body)


def revisions(d):
    r = result("ranking/revision")
    m = d["matching"]
    body = header(
        "08　/　自然標註修訂",
        "同一批照片，改用另一版真實框",
        "讀取 AFW 和 PASCAL-Faces 的兩套歷史標註。固定模型輸出、有效目標數和忽略旗標。新舊框 IoU 至少 0.45 且兩邊都各只有一個符合條件的對象，才將修訂版有效框換成早期矩形。",
    )
    rows = []
    for k, v in r["results"].items():
        stage, ds = k.split("_")
        row = v["meta"]
        c = v["all_pairs"]["75"]["geometry"]
        rows.append(
            [
                DOMAINS[ds],
                "初測" if stage == "primary" else "複驗",
                row["valid"],
                row["matched_valid"],
                f(row["median"][4]),
                c["changed"],
                c["material"],
            ]
        )
    body += table(
        ["來源", "批次", "有效臉", "可配對", "中位 IoU", "翻轉對數", "差距 ≥1 點"],
        rows,
        kind="dense",
    )
    body += "<h3>是否由相同的模型對重現？</h3>"
    line_items = []
    for ds in ("afw", "pascal"):
        for level in ("50", "75"):
            v = m["results"][ds][level]
            z = v["geometry"]
            line_items.append(
                [
                    DOMAINS[ds] + " AP" + level,
                    z["both_changed"],
                    z["same_reversal"],
                    z["same_reversal_material"],
                    z["verified_both"],
                ]
            )
    body += table(
        ["來源與分數", "兩批都翻轉", "方向一致", "兩批均 ≥1 點", "同時帶確認"],
        line_items,
        mark=(3,),
        kind="dense",
    )
    body += "<p>26 份權重共有 325 組模型配對。PASCAL 的 AP75 有 42 對兩批都同向翻轉，其中 12 對在每個批次、每種標註下都相差至少 1 點。即使將舊框原點同時向兩軸平移一像素，仍有部分重現。AFW 的初期框和修訂框接近，配對 IoU 的中位數在兩批都高於 0.995。</p>"
    body += "<p>另將原版整套標註換回去，PASCAL 兩批同向翻轉增加到 73 對，包含 26 對大於或等於 1 點。此比較同時改變了框座標、標註數量與忽略規則，不能單獨解釋為定位偏差。</p>"
    body += note(
        "先指定的七組系統比較經 168 項同時推論，沒有一對達到穩定翻轉的要求。擴展到 325 對模型、5,200 個同時評估量，也沒有一對在兩批都得到兩側非零、方向相反的區間。點估計翻轉不能替代這項檢驗。",
        True,
    )
    body += '<p class="caption">兩份標註是歷史版本，未推定標註團隊獨立。模型配對共享相同照片及權重，325 不是獨立樣本量。這項補充分析在第一批結果已知後設計。</p>'
    page("同圖雙版本對照", body)


def compress(d):
    q = d["prune"]["all"]
    rows = []
    body = header(
        "09　/　時序算子",
        "保護校準資料中任意大型子集",
        "另取 12 個 UCR 單變量和 12 個 UEA 多變量任務。固定資料原切分，用兩種骨幹、三個種子，訓練 144 個來源模型。每個模型分別裁切一層混合器與一層前饋網路，合計 288 次干預。",
    )
    for name, k in [
        ("原模型", "original"),
        ("直接裁切", "naive"),
        ("普通最小平方法", "ols"),
        ("不加限制的平均解", "mean"),
        ("保護三組總量", "bounded"),
        ("預留餘裕至 3%", "buffer"),
        ("子集限制下縮步", "subset_radial"),
        ("子集限制下平均解", "subset_mean"),
        ("子集限制下多情境解", "subset_joint"),
    ]:
        t = q["arms"][k]
        rows.append(
            [
                name,
                f(t["accuracy"]),
                f(t["agreement"], 2),
                f(t["logit"], 4),
                f(t["worst_logit"], 4),
                f(t["violation"], 2),
            ]
        )
    body += table(
        ["方法", "準確率 %", "同意率 %", "平均誤差比", "最差誤差比", "超標 %"],
        rows,
        mark=(8,),
        kind="dense",
    )
    body += '<p class="caption">輸出誤差為相對完整模型的中心化 logits 平方誤差，以 OLS 為 1。每個干預先算各視角的誤差比，再依試驗和任務等權平均。若任一視角的中間層平方誤差超過 OLS 的 1.05 倍，該干預記為超標。</p>'
    body += "<h3>把 5% 的保護寫成可檢查的不等式</h3><p>每個樣本取更新後的中間層誤差，減去 OLS 誤差的 1.05 倍。只要最大的 m 個超額量之和不為正，任意至少 m 個樣本的子集都符合限制。這裡 m 是樣本量的 85% 向上取整，保護只及於已觀察樣本。</p>"
    tests = [
        ("準確率高於 OLS，百分點", 0),
        ("超標率低於只保護總量，百分點", 1),
        ("平均輸出誤差比低於子集縮步", 2),
        ("最差輸出誤差比低於子集平均解", 3),
    ]
    body += table(
        ["四項預設比較，正值有利", "差值", "單側校正下界"],
        [
            [s, f(q["tests"][i]["mean"], 4), f(q["tests"][i]["lo4"], 4)]
            for s, i in tests
        ],
        kind="dense",
    )
    body += note(
        "以完整任務為單位分層重抽 10,000 次，四項單側檢驗均通過。但是沒有任何一項要求分類準確率高於同限制的平均解。兩者準確率差為 +0.012 點，95% 區間 [-0.035, 0.055]。"
    )
    page("重度剪枝", body)


def frontier(d):
    r = d["risk"]
    body = header(
        "10　/　強對照",
        "相同風險下，複雜方法多換到什麼？",
        "只把整組校準上限從 5% 縮到 3%，也能降低測試超標率。為區分額度和求解方向，在相同的 24 個任務、288 次剪枝與見證樣本上重算十個額度。",
    )
    rows = []
    for a, label in (
        ("budget_200", "整組 2.00%"),
        ("budget_300", "整組 3.00%"),
        ("budget_350", "整組 3.50%"),
        ("budget_375", "整組 3.75%"),
        ("budget_400", "整組 4.00%"),
        ("budget_500", "整組 5.00%"),
        ("equal_cap", "同等校準額度"),
        ("project", "先求整組解再縮步"),
        ("subset", "完整子集約束"),
    ):
        v = r[a]
        rows.append(
            [
                label,
                f(v["accuracy"]),
                f(v["violation"], 2),
                f(v["logit"], 4),
                f(v["worst_logit"], 4),
                f(v["stress_violation"], 2),
            ]
        )
    body += table(
        ["候選", "準確率 %", "超標 %", "平均誤差比", "最差誤差比", "壓力超標 %"],
        rows,
        mark=(8,),
        kind="dense",
    )
    body += '<p class="caption">壓力測試另用訓練時沒有的振幅放大、平移與 0.30 標準差噪聲。一般條件使用原輸入、振幅縮小與平移、0.15 標準差噪聲。每次剪枝的 OLS 和方向估計只用訓練圖樣。</p>'
    body += "<h3>三種可區分的比較</h3>"
    body += table(
        ["對照", "準確率差", "平均輸出誤差比差", "超標率差"],
        [
            [
                s,
                sign(t["difference"]["accuracy"], 4),
                sign(t["difference"]["logit"], 4),
                sign(t["difference"]["violation"], 2),
            ]
            for s, t in [
                ("同額度求解", result("frontier")["paired"]["equal_cap"]),
                ("先求整組解再縮步", result("frontier")["paired"]["project"]),
                ("事後等風險插值", d["matched"]["contrasts"]),
            ]
        ],
    )
    body += "<p>相同校準額度下，子集方法的測試超標率比整組法低 6.25 點，但平均輸出誤差沒有更低。直接將已受限的整組方向縮步，超標率同為 5.56%，子集求解的平均輸出誤差比少 0.0057，95% 區間 [-0.0082, -0.0029]。</p>"
    body += "<p>以 3.50% 和 3.75% 的整組方法在測試風險上作事後插值，準確率差只剩 0.007 點。改用其餘 23 個任務挑選最接近的混合比例，逐一留出任務後，準確率差仍只有 0.006 點。</p>"
    body += note(
        "可重現的額外收益集中在控制失真與保留原輸出。要主張提高辨識準確率，仍需在相同風險下超過強對照。事後插值使用了測試風險，只能作機制分析。",
        True,
    )
    page("等風險對照", body)


def classifiers(d):
    g = d["low"]
    body = header(
        "11　/　分類器轉移",
        "教師提供的資訊和求解器分開計分",
        "四個預訓練影像骨幹各自擬合一個仿射分類器。每類 10 張標註，三輪標註樣本互不重疊。用另外三個骨幹在不重疊的無標註輸入上產生修正方向，再寫回單一分類器。",
    )
    keys = ("base", "guard_mean", "pooled_multi", "joint_multi", "three")
    rows = [
        [name, *[f(g[k][a]) for a in keys]]
        for k, name in [*DSETS.items(), ("all", "等權平均")]
    ]
    body += table(
        ["資料集", "單模型原版", "單方向平均", "多方向平均", "多情境解", "三網路集成"],
        rows,
        mark=(5,),
        kind="dense",
    )
    body += "<p>多情境解在五組都勝過各自原版，平均多 1.084 點，固定面板上的配對影像區間為 [0.992, 1.171]。但相對同樣三個方向的普通合併解，平均少 0.048 點。集成同時跑三個骨幹，不能算同成本勝利。</p>"
    body += '<p class="caption">DTD 有 7 張測試圖的處理後像素與標註或查詢集合相同。排除它們後，五組的原版、多情境、多方向平均分別為 79.282%、80.369%、80.417%。其餘四組未發現完全相同像素。</p>'
    body += "<h3>保留 1,000 類，改動內部算子</h3>"
    values = d["early"]["networks"]
    body += table(
        ["MatchedFrequency", "完整", "直接剪枝", "OLS", "Adam", "受限解"],
        [
            [
                name,
                *[
                    f(v[t]["top1"], 2)
                    for t in ("original", "naive", "ols", "adam", "white_bound")
                ],
            ]
            for name, v in [
                *[(MODELS[k], r) for k, r in values.items()],
                ("四模型平均", d["early"]["macro"]),
            ]
        ],
        mark=(4,),
        kind="dense",
    )
    body += "<p>先在 1,024 張 STL-10 無標註影像上校準，之後才讀取 ImageNet-V2 MatchedFrequency 的 10,000 張測試影像。原樣使用 1,000 類讀出，對照 14 個條件。全網乘加量只下降 1.49% 至 2.59%。</p>"
    body += note(
        "受限解相對 OLS 的 Top-1 差為 -0.0025 點，95% 區間 [-0.040, 0.035]。同一批模型中，MobileNetV3-L 直接剪掉一半末端擴展通道會損失近 25 點。這是下一輪單獨研究通道先驗的原因。",
        True,
    )
    page("兩類影像任務", body)


def moments(d):
    p = d["mobile"]
    body = header(
        "12　/　權重與通道統計",
        "沒有校準圖，如何估計遺失的通道？",
        "假設輸入可拆成保留通道 K 與移除通道 D。若已知激活的二階矩 C，就能把遺失通道對下一層的作用投影回保留通道。",
    )
    body += '<div class="formula">W′<sub>K</sub> = W<sub>K</sub> + (C<sub>KK</sub> + λI)⁻¹ C<sub>KD</sub> W<sub>D</sub></div>'
    body += "<p>沒有影像時，先以濾波器夾角近似預激活相關矩陣 R，再用通道的正規化尺度、平移和激活函數估計各階 Hermite 係數。每個階數對應一個半正定外積和相關矩陣的逐元素冪乘積。</p>"
    body += '<div class="formula">C<sup>(L)</sup> = Σ<sub>ℓ = 0…L</sub> (c<sub>ℓ</sub> c<sub>ℓ</sub>ᵀ) ⊙ R<sup>⊙ℓ</sup></div>'
    body += "<p>使用第 0 至 8 階與 160 點高斯求積。若後接 7 × 7 全域平均池化，中心化二階矩除以 49。這假設各空間位置互相獨立。實際激活可能有明顯的偏態與空間相關，因此必須也測試簡單的一階近似。</p>"
    body += "<h3>先查核原本最差的 MobileNetV3-L</h3>"
    rows = []
    for title, k in [
        ("單來源激活能量", "stl_energy"),
        ("混合來源激活能量", "mix_energy"),
        ("只看後層權重", "stl_outgoing"),
        ("正規化尺度與權重", "stl_gamma"),
    ]:
        rows.append(
            [
                title,
                *[
                    f(p[k][a]["accuracy"], 2)
                    for a in ("naive", "ols", "ridge10", "pooled_gaussian", "joint")
                ],
            ]
        )
    body += table(
        ["保留通道方式", "未修復", "OLS", "嶺迴歸 0.1", "八階先驗", "多情境解"],
        rows,
        mark=(0, 3),
        kind="dense",
    )
    body += "<p>固定舊的通道名單，把 OLS 改為先驗投影，準確率從 42.44% 升到 49.30%。改換保留名單後，完全只讀權重的版本為 52.09%。這兩項改動的效應不能全數歸因於同一公式。</p>"
    controls = d["mobile_controls"]
    body += note(
        f"同一組 480 個通道，一階先驗為 {f(controls['linear']['top1'], 2)}%，論文 UDFC 的線性重建式為 {f(controls['udfc']['top1'], 2)}%。結合類別梯度的混合候選在多次探索中達 53.56%。以上都重用同一測試集，完整模型仍有 63.06%。",
        True,
    )
    body += '<p class="caption">UDFC 對照沿用既定遮罩與批次統計，依論文的剪枝方程實作，秩虧時取最小範數解。沒有重現原論文的剪枝順序、量化或完整訓練流程。</p>'
    page("無資料的結構修復", body)


def analytic(d):
    a = d["analytic"]
    body = header(
        "13　/　預訓練模型驗證",
        "八份權重，三種未用過的影像條件",
        "MobileNetV3、EfficientNet、ResNet、ConvNeXt 各兩份模型。每個模型裁掉一處內部寬度的一半，先封存只讀權重解，再取得校準影像建立對照。每份模型只用一張裁切視角，統一判斷原始 1,000 類。",
    )
    if a is None:
        page("跨資料集驗證", body + note("此頁待三批測試全數驗收後產生。"))
        return
    names = ["original", "naive", "ols", "linear", "analytic"]
    body += table(
        ["測試來源", "影像數", "完整", "未修復", "OLS", "一階", "八階"],
        [
            [
                SPLITS[k],
                f"{p['summary']['retained']:,}",
                *[f(p["mean"][a], 2) for a in names],
            ]
            for k, p in a["panels"].items()
        ]
        + [["三來源平均", "", *[f(a["macro"][v], 2) for v in names]]],
        mark=(3,),
        kind="dense",
    )
    body += '<p class="caption">Threshold 排除與既有 MatchedFrequency 和 STL-10 校準集處理後像素相同的影像。不能排除近似影像或上游訓練重疊。ImageNet-R 為 200 個類別，主表仍在完整 1,000 類中評分。</p>'
    body += "<h3>逐模型平均 Top-1</h3>"
    rows = []
    for k in a["models"]:
        v = {
            name: float(
                np.mean(
                    [p["models"][k][name]["accuracy"] for p in a["panels"].values()]
                )
            )
            for name in names
        }
        rows.append(
            [MODELS[k], *[f(v[i], 2) for i in names], sign(v["analytic"] - v["ols"], 2)]
        )
    body += table(
        ["模型", "完整", "未修復", "OLS", "一階", "八階", "八階減 OLS"],
        rows,
        kind="dense",
    )
    body += "<h3>四個預設比較</h3>"
    titles = {
        "naive": "直接剪枝",
        "ols": "實測 OLS",
        "linear": "一階先驗",
        "energy_ols": "激活能量選通道後 OLS",
    }
    body += table(
        ["八階先驗相對於", "差值", "95% 區間", "校正下界", "通過"],
        [
            [
                titles[k],
                sign(a["contrasts"][k]["difference"]),
                ci(a["contrasts"][k]["ci95"]),
                sign(a["contrasts"][k]["lower4"]),
                "是" if a["decisions"][k] else "否",
            ]
            for k in titles
        ],
        kind="dense",
    )
    body += note(
        "同一類別的倍率用於所有模型和資料集，共 10,000 次類別配對重抽。單側下界採 0.05/4。這是對固定八份權重和三個面板的條件式比較，無法代表未見骨幹的母體。"
    )
    page("跨資料集驗證", body)


def regularity(d):
    body = header(
        "14　/　追加線性對照",
        "和已發表的線性重建式直接比較",
        "六份帶 BatchNorm 的模型用同一遮罩重作 UDFC 方程。另兩份 ConvNeXt 缺少 BN 統計，僅作仿射延伸。資料、實際移除通道和類別評分都與前一頁相同。這幾項重跑共享同一批測試圖。",
    )
    u = d["analytic_control"]
    z = d["directed"]
    if u is None or z is None:
        page("公式控制", body + note("待追加對照量測完成。"))
        return
    a = u["groups"]["6"]
    b = z["groups"]["6"]
    rows = []
    for panel, label in SPLITS.items():
        c = u["scores"][panel]["6"]
        one = list(z["scores"][panel].values())[:6]
        h = np.mean([v["half"] for v in one])
        rows.append(
            [
                label,
                *[
                    f(c[k], 2)
                    for k in ("original", "udfc", "udfc_ridge", "linear", "analytic")
                ],
                f(h, 2),
            ]
        )
    rows.append(
        [
            "等權平均",
            *[
                f(a["mean"][k], 2)
                for k in ("original", "udfc", "udfc_ridge", "linear", "analytic")
            ],
            f(b["mean"]["half"], 2),
        ]
    )
    body += table(
        ["六份 BN 模型", "完整", "UDFC 式", "加阻尼", "一階", "八階", "方向混合"],
        rows,
        mark=(3,),
        kind="dense",
    )
    body += "<h3>類別方向的假設</h3><p>令 Σ 是中心化通道協方差，j 是下游一個類別對通道的局部梯度。下列位移在單位協方差橢球中最能提高該類別的線性分數。</p>"
    body += '<div class="formula">v<sub>c</sub> = Σ j<sub>c</sub> / √(j<sub>c</sub>ᵀ Σ j<sub>c</sub>)</div>'
    body += "<p>對位移的外積取平均，將跡對齊到原協方差，以 90% 新矩陣和 10% 原估計做重建。方向混合再把重建結果和固定遮罩 UDFC 公式各取一半。係數在先前的 MatchedFrequency 探索中選出，新資料不再調整。</p>"
    tests = []
    for name, cell in [
        ("八階減 UDFC", a["comparisons"]["analytic-udfc"]),
        ("八階減 UDFC 加阻尼", a["comparisons"]["analytic-udfc_ridge"]),
        ("最差情境減平均解，八模型", u["groups"]["8"]["comparisons"]["joint-mean"]),
        ("方向混合減 UDFC", b["contrasts"]["udfc"]),
        ("方向混合減普通八階混合", b["contrasts"]["naive_half"]),
        ("方向混合減普通二階混合", b["contrasts"]["quadratic_half"]),
    ]:
        gain = cell.get("pp", cell.get("difference"))
        tests.append(
            [
                name,
                sign(gain),
                ci(cell["ci95"]),
                sign(cell["lower3"]),
                "是" if cell["pass"] else "否",
            ]
        )
    body += table(
        ["追加對照", "差值", "95% 區間", "校正下界", "通過"], tests, kind="dense"
    )
    body += note(
        "前三項與後三項各在自己的三項假設內校正。其餘相依比較均為描述性結果，沒有對全部探索步驟作單一全域校正。"
    )
    page("公式控制", body)


def single(d):
    body = header(
        "15　/　部署與延遲",
        "同一個運算圖大小，不等於同一個速度",
        "以 Apple M1 Pro 上的 ONNX Runtime CPU 路徑測試。單執行緒、單張 640、三輪 16 張校準圖片，方法順序平衡輪換。每個方案另暖機三次，網路載入、影像檔案讀取和一次性編譯不計入。",
    )
    perf = d["timing"]
    if not perf:
        page("裝置實測", body + note("待裝置量測完成。"))
        return
    rows = []
    for k in (
        "yunet",
        "scrfd05",
        "scrfd1g",
        "yolo8n",
        "m6s",
        "scrfd34plain",
        "yolo12l",
        "y7",
    ):
        v = perf["models"][k]
        rows.append(
            [
                k,
                *[
                    f(v[a]["median_ms"]["total"], 2)
                    for a in ("base", "static_post", "folded", "relocated")
                ],
                f(v["relocated"]["p95_ms"], 2),
                f(v["relocated"]["paired_ratio"], 4),
            ]
        )
    body += table(
        ["模型", "原版", "固定修正", "權重版", "座標版", "座標 P95", "配對比"],
        rows,
        kind="dense",
    )
    body += '<p class="caption">毫秒，包含中心補邊、網路、座標解碼與 NMS。配對比為同影像座標版相對於原版時間的中位數。選列涵蓋不同家族和大小，26 個模型均有完整原始記錄。</p>'
    t = perf["ratios"]["relocated"]
    body += note(
        f"26 份模型配對比的中位數為 {f(t[2], 4)}，四分位範圍 [{f(t[1], 4)}, {f(t[3], 4)}]。這是本機量測，不代表跨裝置等延遲。較重的模型必須另外量測加速器，不宜直接沿用較小管線的即時速度。"
    )
    body += "<h3>實際交付</h3>"
    body += table(
        ["功能", "使用範圍", "注意事項"],
        [
            [
                "仿射與非線性 δ",
                "NumPy、PyTorch 及 28 份 ONNX 讀出變換",
                "離線取得可靠目標，拒絕時保留原值。",
            ],
            [
                "精確座標實現",
                "26 份 640 模型的專用解碼規則",
                "部分需搭配解碼器，不能只換模型檔。",
            ],
            [
                "權重式壓縮",
                "八份原始 torchvision 權重",
                "只裁切一處，不能將局部寬度減半描述成全網加速一倍。",
            ],
            [
                "框慣例校準",
                "本機圖片與相機",
                "使用獨立校準集，輸出不保存照片、姓名或臉部特徵。",
            ],
        ],
        kind="compare",
    )
    page("裝置實測", body)


def appendix(d):
    body = header(
        "A　/　逐模型結果",
        "同一測試設定的 28 份權重",
        "WIDER FACE 驗證集，各欄為百分比，最後一欄為權重版相對原版的 Hard AP75 百分點差。G MAC 是十億次乘加，補充的兩份 YOLOv6 不參與前 26 份平均。",
    )
    items = []
    for k in sorted(
        d["meta"], key=lambda k: (k in ("m6m", "m6l"), d["meta"][k]["cost"], k)
    ):
        v = d["rows"][k]
        items.append(
            [
                k,
                f(d["meta"][k]["cost"], 2),
                f(v["base"][0][2], 2),
                *[f(z, 2) for z in v["folded"][0]],
                f(v["relocated"][0][2], 2) if "relocated" in v else "未測",
                f(v["folded"][1][2], 2),
                sign(v["folded"][1][2] - v["base"][1][2], 2),
            ]
        )
    body += table(
        [
            "模型",
            "G MAC",
            "原 H50",
            "權 E50",
            "權 M50",
            "權 H50",
            "座 H50",
            "權 H75",
            "差 H75",
        ],
        items,
        mark=(26, 27),
        kind="appendix",
    )
    body += '<p class="caption">E、M、H 分別代表 Easy、Medium、Hard。權為權重版，座為座標版。17 分箱的 M、L 各自只接受兩個尺度的讀出修正。不同模型雖然輸入相同，全網運算量與訓練歷史各異。</p>'
    page("附表", body)


def references():
    body = header(
        "B　/　方法來源與限制",
        "相關研究和重現入口",
        "研究結果由 Project G 的實驗檔案產生。下列論文與資料來源用來定位本研究的技術範圍。連結可直接開啟。",
    )
    refs = [
        (
            "Face Detection without Bells and Whistles, ECCV 2014",
            "https://projet.liris.cnrs.fr/imagine/pub/proceedings/ECCV-2014/papers/8692/86920720.pdf#page=5",
            "人臉框定義適配與修訂標註。",
        ),
        (
            "WIDER FACE, CVPR 2016, §5.1",
            "https://arxiv.org/pdf/1511.06523#page=6",
            "資料集規約與既有的線性轉換。",
        ),
        (
            "Sensitivity of Average Precision to Bounding Box Perturbations",
            "https://arxiv.org/abs/2206.10107",
            "座標擾動對評分的影響。",
        ),
        (
            "Noise-Aware Evaluation of Object Detectors, WACV 2025",
            "https://openaccess.thecvf.com/content/WACV2025/papers/Llerena_Noise-Aware_Evaluation_of_Object_Detectors_WACV_2025_paper.pdf",
            "含噪標註的評估界限。",
        ),
        (
            "Multiple-gradient descent algorithm, 2012",
            "https://www.numdam.org/item/CRMATH_2012__350_5-6_313_0/",
            "共同上升方向與梯度凸包。",
        ),
        (
            "Distributionally Robust Losses for Latent Covariate Mixtures",
            "https://arxiv.org/abs/2007.13982",
            "分布移動與高風險子群。",
        ),
        (
            "Channel Pruning for Accelerating Very Deep Neural Networks",
            "https://arxiv.org/abs/1707.06168",
            "結構裁切及重建。",
        ),
        (
            "Optimal Brain Compression",
            "https://arxiv.org/abs/2208.11580",
            "二階補償方法與比較基礎。",
        ),
        (
            "Toward Deeper Understanding of Neural Networks",
            "https://arxiv.org/abs/1602.05897",
            "激活函數的 Hermite 展開。",
        ),
        (
            "Unified Data-Free Compression, ICCV 2023",
            "https://arxiv.org/abs/2308.07209",
            "無資料線性通道重建式。",
        ),
        (
            "UCR Time Series Archive",
            "https://www.cs.ucr.edu/~eamonn/time_series_data_2018/",
            "單變量任務與保留切分。",
        ),
        (
            "The UEA Multivariate Time Series Classification Archive",
            "https://arxiv.org/abs/1811.00075",
            "多變量任務。",
        ),
        (
            "ImageNet-V2 and CIFAR-10.1",
            "https://github.com/modestyachts/ImageNetV2",
            "公開複驗影像。",
        ),
        (
            "ImageNet-R",
            "https://github.com/hendrycks/imagenet-r",
            "以不同媒材再現的物體。",
        ),
        (
            "ImageNet-Sketch",
            "https://github.com/HaohanWang/ImageNet-Sketch",
            "跨風格分類。",
        ),
        (
            "Historical AFW and PASCAL-Faces annotation records",
            "https://github.com/zzmcdc/face-eval/tree/d5f4d0b1bef7ee55c84cc177a3172105ab63a243/annotations",
            "兩套歷史框版本。",
        ),
    ]
    body += (
        '<ol class="refs">'
        + "".join(
            f'<li><a href="{link}">{title}</a>　{note}</li>'
            for title, link, note in refs
        )
        + "</ol>"
    )
    body += "<h3>重現與研究定位</h3><p>隨附 reports/universal_delta 的互動報告、數學說明、逐模型 CSV 和雜湊鎖。實驗入口位於 experiments/universal_delta。雜湊能查驗檔案一致性，不代表外部預註冊或完全沒有上游資料重疊。</p>"
    body += note(
        "固定平移、二次優化、通道重建與 Hermite 核都有先例。值得再驗證的部分包括同標註規則下的成對排名界限、可核對的子集失真限制及跨讀出格式的精確實現。未完成全量新穎性審查。"
    )
    page("參考資料", body)


def render(preview):
    d = data()
    if not preview and (
        not all([d["analytic"], d["analytic_control"], d["directed"], d["timing"]])
        or not exists("face/coordinate/external_confirm")
    ):
        raise ValueError("Incomplete final data")
    PAGES.clear()
    intro(d)
    math()
    detection(d)
    mechanism()
    external(d)
    few(d)
    guards(d)
    annotation(d)
    revisions(d)
    compress(d)
    frontier(d)
    classifiers(d)
    moments(d)
    analytic(d)
    regularity(d)
    single(d)
    appendix(d)
    references()
    sections = []
    for i, (tag, body) in enumerate(PAGES, 1):
        sections.append(
            f'<section class="sheet"><header><div class="wordmark"><i>δ</i>PROJECT G</div><div class="category">{tag}</div></header><main>{body}</main><footer><span>實驗報告　·　2026.12　·　研究草稿</span><b>{i:02d} / {len(PAGES):02d}</b></footer></section>'
        )
    path = BASE / ("tmp/pdfs" if preview else "output/pdf") / "delta-study-zh.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    css = (HERE / "paper.css").read_text()
    path.write_text(
        '<!doctype html><html lang="zh-Hant"><head><meta charset="UTF-8"><title>Project G | 什麼樣的 δ 值得寫回模型？</title><style>'
        + css
        + "</style></head><body>"
        + "".join(sections)
        + "</body></html>"
    )
    if not preview:
        save(
            OUT / "paper.json",
            {"html": digest(path), "pages": len(sections), "figures": digest(__file__)},
        )
    print(path, len(sections), flush=True)


if __name__ == "__main__":
    render("--preview" in sys.argv)
