"""Draw the data charts and structure diagrams of the final report as PNGs in course_final/figures/.

    .venv/bin/python course_final/figures.py            # read the result files, write the PNGs and the gallery
    .venv/bin/python course_final/figures.py --where    # rebuild repair_where.json from the local raw cut records

Standard library only. The PNGs are rendered by a headless Chrome or Chromium: set CHROME to its path if it is not found.
"""
import csv, glob, html, json, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "figures"
CNN, OPS = "reports/course/cnn_v2/", "reports/operator_routes/"
INK, SOFT, RULE, GREY = "#14213D", "#5B6677", "#DDE2EA", "#9AA5B8"
BLUE, WARM, GREEN = "#2f6db5", "#c2410c", "#0f8f7a"
SIZES = ["#8fb6e3", "#4a86cc", "#1f4f8f"]
W, M = 1200, 56
FONT = "'PingFang TC','Noto Sans TC','Noto Sans CJK TC','Microsoft JhengHei',sans-serif"
FIGURES = []


def load(path):
    return json.loads((ROOT / path).read_text())


def width(s, size):
    return sum(1.0 if ord(c) > 0x2E80 else 0.58 for c in s) * size


def num(v, digits=2, sign=False):
    s = f"{abs(v):,.{digits}f}"
    zero = float(s.replace(",", "")) == 0
    return ("−" if v < 0 and not zero else "+" if sign and not zero else "") + s


def text(x, y, s, size=20, anchor="start", color=INK, weight=400):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{weight}">{html.escape(s)}</text>'


def line(x1, y1, x2, y2, color=RULE, w=1, dash=""):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{w}"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>"


def dot(x, y, color, r=7):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="#fff" stroke-width="2"/>'


def bar(x0, x1, y, h, color):
    """Horizontal bar from the baseline x0 to x1, rounded only at the data end."""
    r = min(4, abs(x1 - x0))
    d = 1 if x1 >= x0 else -1
    return (f'<path d="M{x0:.1f} {y:.1f}H{x1 - d * r:.1f}Q{x1:.1f} {y:.1f} {x1:.1f} {y + r:.1f}V{y + h - r:.1f}'
            f'Q{x1:.1f} {y + h:.1f} {x1 - d * r:.1f} {y + h:.1f}H{x0:.1f}Z" fill="{color}"/>')


def wrap(s, size, room):
    rows, row = [], ""
    for part in re.findall(r"[\x21-\x7e−]+\s*|.", s):
        if row and width(row + part, size) > room and part not in "，。、；：）」":
            rows.append(row.rstrip()); row = ""
        row += part
    return rows + [row.rstrip()]


def legend(items, y, x=M):
    out = []
    for name, color in items:
        out += [f'<rect x="{x}" y="{y - 13}" width="15" height="15" rx="3" fill="{color}"/>', text(x + 23, y, name, 19, color=SOFT)]
        x += 23 + width(name, 19) + 30
    return out


def figure(name, title, sub, body, height, source, label="資料"):
    """body(top) returns SVG parts drawn below y = top; height is the room they need."""
    source = f"{label}：{source}"
    heads, subs, notes = wrap(title, 32, W - 2 * M), wrap(sub, 20, W - 2 * M), wrap(source, 16, W - 2 * M)
    parts, y = [], 58
    for s in heads:
        parts.append(text(M, y, s, 32, weight=600)); y += 42
    y -= 4
    for s in subs:
        parts.append(text(M, y, s, 20, color=SOFT)); y += 29
    top = y + 6
    parts += body(top)
    y = top + height + 26
    for s in notes:
        parts.append(text(M, y, s, 16, color=SOFT)); y += 23
    full = round(y + 14)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{full}" viewBox="0 0 {W} {full}" font-family="{FONT}">'
           f'<rect width="{W}" height="{full}" fill="#fff"/>{"".join(parts)}</svg>')
    FIGURES.append((f"{len(FIGURES) + 1:02d}_{name}", title, sub, source, svg, full))


def bars(rows, cols, series, tops, digits, left=250, thick=20, unit=""):
    """Small multiples. rows: (label, note, values[col][series]); every column starts at zero."""
    n, gap = len(series), 24
    step = max(n * (thick + 2) + 24, 60)
    head = 40 if any(cols) else 8
    key = 40 if n > 1 else 0
    room = (W - 2 * M - left - gap * (len(cols) - 1)) / len(cols)

    def draw(top):
        out = legend(series, top + 18) if n > 1 else []
        y0 = top + key + head
        for c, name in enumerate(cols):
            x = M + left + c * (room + gap)
            if name:
                out.append(text(x, top + key + 22, name, 19, weight=600))
            out.append(line(x, y0, x, y0 + step * len(rows), SOFT, 1.5))
        for r, (label, note, values) in enumerate(rows):
            mid = y0 + step * (r + .5)
            if r:
                out.append(line(M, y0 + step * r, W - M, y0 + step * r))
            out.append(text(M, mid + (0 if note else 7), label, 20))
            if note:
                out.append(text(M, mid + 23, note, 16, color=SOFT))
            for c in range(len(cols)):
                x, longest = M + left + c * (room + gap), max(width(num(v, digits[c]) + unit, 18) for row in rows for v in row[2][c])
                for s, v in enumerate(values[c]):
                    y = mid - n * (thick + 2) / 2 + s * (thick + 2) + 1
                    end = x + v / tops[c] * (room - longest - 12)
                    color = series[s][1] if n > 1 or not callable(series[0][1]) else series[0][1](r)
                    out += [bar(x, end, y, thick, color), text(end + 8, y + thick / 2 + 6, num(v, digits[c]) + unit, 18)]
        return out
    return draw, key + head + step * len(rows)


def axis(lo, hi, ticks, x0, x1, y0, y1, digits=0, sign=False, unit=""):
    X = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)
    out = []
    for t in ticks:
        zero = sign and t == 0
        out += [line(X(t), y0, X(t), y1, SOFT if zero else RULE, 1.5 if zero else 1), text(X(t), y1 + 24, num(t, digits, sign) + unit, 17, "middle", SOFT)]
    return X, out


def dots(rows, lo, hi, ticks, digits=2, left=330, right=330, sign=False, tick_digits=0, step=52, extra="", x_name=""):
    """Dot plot. rows: (label, value, low, high, text on the right, colour); low is None when there is no interval."""
    def draw(top):
        y0, y1 = top + (30 if extra else 6), top + (30 if extra else 6) + step * len(rows)
        X, out = axis(lo, hi, ticks, M + left, W - M - right, y0, y1, tick_digits, sign)
        if extra:
            out.append(text(W - M - right + 34, top + 16, extra, 17, color=SOFT))
        if x_name:
            out.append(text((M + left + W - M - right) / 2, y1 + 50, x_name, 17, "middle", SOFT))
        for r, (label, v, low, high, note, color) in enumerate(rows):
            y = y0 + step * (r + .5)
            out.append(text(M, y + 7, label, 20))
            if low is not None:
                out.append(line(X(low), y, X(high), y, color, 3))
            out += [dot(X(v), y, color, 8), text(W - M - right + 34, y + 7, note, 19)]
        return out
    return draw, step * len(rows) + (30 if extra else 6) + (54 if x_name else 30)


def curves(series, xs, ticks_x, lo, hi, ticks_y, box, digits=0, log=False, names=None, x_name="", points=False):
    """Lines inside box = (x0, y0, x1, y1). series: (name, values, colour)."""
    import math
    x0, y0, x1, y1 = box
    f = (lambda v: math.log2(v)) if log else (lambda v: v)
    X = lambda v: x0 + (f(v) - f(xs[0])) / (f(xs[-1]) - f(xs[0])) * (x1 - x0)
    Y = lambda v: y1 - (v - lo) / (hi - lo) * (y1 - y0)
    out = []
    for t in ticks_y:
        base = t == max(lo, 0)
        out += [line(x0, Y(t), x1, Y(t), SOFT if base else RULE, 1.5 if base else 1), text(x0 - 10, Y(t) + 6, num(t, digits), 17, "end", SOFT)]
    for i, t in enumerate(ticks_x):
        out.append(text(X(t), y1 + 26, names[i] if names else str(t), 17, "middle", SOFT))
    if x_name:
        out.append(text((x0 + x1) / 2, y1 + 54, x_name, 17, "middle", SOFT))
    for _, values, color in series:
        out.append(f'<polyline points="{" ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(xs, values))}" fill="none" stroke="{color}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>')
        if points:
            out += [dot(X(a), Y(b), color, 6) for a, b in zip(xs, values)]
    return X, Y, out


# ---------------------------------------------------------------- the detector

def detector():
    pct = lambda v: 100 * v
    ev = {k: load(CNN + f"{k}_eval.json") for k in ("full", "no_fpn", "no_ciou", "no_mosaic")}
    long, fuse_w, fuse_f = load(CNN + "long/eval.json"), load(CNN + "consensus/wider.json"), load(CNN + "consensus/fddb.json")
    rest, coco = load(CNN + "consensus/fddb_remaining.json"), load(CNN + "consensus/independent.json")
    hard, fddb = (lambda d: pct(d["wider_ap50"]["hard"])), (lambda d: pct(d["fddb_pooled"]["ap50"]))
    full, l_hard, l_fddb = ev["full"], pct(long["wider_ap50"]["hard"]), pct(long["fddb_fixed"]["ap50"])
    note = "CNN 每組設定只訓練一個隨機種子，沒有誤差範圍。"

    rows = [("加上 FPN", hard(full) - hard(ev["no_fpn"]), fddb(full) - fddb(ev["no_fpn"])),
            ("CIoU 取代 Smooth L1", hard(full) - hard(ev["no_ciou"]), fddb(full) - fddb(ev["no_ciou"])),
            ("加上 Mosaic", hard(full) - hard(ev["no_mosaic"]), fddb(full) - fddb(ev["no_mosaic"])),
            ("多訓練 96 輪", l_hard - hard(full), l_fddb - fddb(full)),
            ("六視角融合", pct(fuse_w["graded50"]["hard"]) - l_hard, pct(fuse_f["ap50"]) - l_fddb)]

    def overview(top):
        y0, step = top + 40, 70
        X, out = axis(-8, 12, range(-8, 13, 4), M + 300, W - M - 60, y0, y0 + step * 5, 0, True)
        out = legend([("WIDER Hard", BLUE), ("FDDB", WARM)], top + 18) + out
        for r, (name, *pair) in enumerate(rows):
            mid = y0 + step * (r + .5)
            out.append(text(M, mid + 7, name, 20))
            for s, v in enumerate(pair):
                y = mid - 22 + s * 22
                out += [bar(X(0), X(v), y, 20, (BLUE, WARM)[s]), text(X(v) + (8 if v >= 0 else -8), y + 16, num(v, 2, True), 18, "start" if v >= 0 else "end")]
        return out
    figure("overview", "六視角融合在兩份資料上的影響都最大", "人臉偵測 CNN 上五種方式對 AP50 的影響，單位是百分點", overview, 40 + 350 + 30,
           f"{CNN} 的 *_eval.json、long/eval.json、consensus/。WIDER Hard 用分組 AP，FDDB 用統一計分。前三項在第 16 輪比較，融合與第 112 輪的單一模型比較。{note}")

    data = [("WIDER 訓練", "更新權重", 12362, 151279), ("WIDER 保留", "選分數門檻", 192, load(CNN + "long/calibration.json")["faces"]),
            ("WIDER 驗證", "評估", full["wider_hard_pooled"]["images"], full["wider_hard_pooled"]["faces"]),
            ("FDDB", "跨資料集驗證", full["fddb_pooled"]["images"], full["fddb_pooled"]["faces"]), ("COCO-WholeBody", "獨立驗證", coco["baseline"]["images"], coco["baseline"]["faces"])]
    figure("data_counts", "人臉偵測 CNN 用到的五份資料", "影像數與人臉數，兩欄各自的刻度都從 0 開始",
           *bars([(a, b, [[c], [d]]) for a, b, c, d in data], ["影像數", "人臉數"], [("", BLUE)], [12362, 151279], [0, 0]),
           f"{CNN} 的評估結果檔與 long/calibration.json；WIDER 訓練的張數與框數見 COURSE.md。FDDB 有 852 張參與過選門檻。")

    groups = [("WIDER 驗證", full["wider_hard_pooled"]), ("FDDB", full["fddb_pooled"]), ("COCO-WholeBody", coco["baseline"])]

    def sizes(top):
        out, x0, room = legend([("不到 10 像素", SIZES[0]), ("10 到 32 像素", SIZES[1]), ("32 像素以上", SIZES[2])], top + 18), M + 260, W - 2 * M - 260
        for r, (name, d) in enumerate(groups):
            y, x = top + 52 + r * 72, x0
            counts = [c[1] for c in d["recall_counts_by_short_side_lt10_10to32_ge32"]]
            out += [text(M, y + 13, name, 20), text(M, y + 36, f"{sum(counts):,} 張臉", 16, color=SOFT)]
            for i, c in enumerate(counts):
                w, label = c / sum(counts) * room, f"{100 * c / sum(counts):.0f}%"
                if w > 3:
                    out.append(f'<rect x="{x:.1f}" y="{y}" width="{w - 2:.1f}" height="28" rx="4" fill="{SIZES[i]}"/>')
                if w > width(label, 18) + 16:
                    out.append(text(x + 10, y + 21, label, 18, color=INK if i == 0 else "#fff"))
                x += w
        return out
    figure("face_sizes", "WIDER 多半是小臉，FDDB 幾乎都是大臉", "各資料的人臉依短邊分組的比例，以 640 像素的輸入計算", sizes, 52 + 3 * 72 - 20,
           f"{CNN} 的 full_eval.json 與 consensus/independent.json。FDDB 不到 10 像素的只有 1 張。")

    arms = [("完整模型", "full"), ("拿掉 FPN", "no_fpn"), ("CIoU 換成 Smooth L1", "no_ciou"), ("拿掉 Mosaic", "no_mosaic")]
    table = [(n, "", [[pct(ev[k]["wider_ap50"]["easy"])], [hard(ev[k])], [pct(ev[k]["wider_ap75"]["hard"])], [fddb(ev[k])], [pct(ev[k]["fddb_pooled"]["ap75"])]]) for n, k in arms]
    figure("ablation", "沒有任何一組設定在五個指標上全部最好", "第 16 輪的 AP（%），每次只拿掉一個東西。每欄各自的刻度都從 0 開始",
           *bars(table, ["Easy AP50", "Hard AP50", "Hard AP75", "FDDB AP50", "FDDB AP75"], [("", lambda r: GREY if r else BLUE)], [max(r[2][c][0] for r in table) for c in range(5)], [2] * 5, left=230),
           f"{CNN} 的四個 *_eval.json。Easy 與 Hard 是 WIDER 的分組 AP。{note}")

    a, b = (ev[k]["wider_hard_pooled"]["recall_counts_by_short_side_lt10_10to32_ge32"] for k in ("no_fpn", "full"))
    figure("fpn_face_size", "FPN 多找到小臉，少找到大臉", "WIDER 驗證集在門檻 0.50 找到的臉，依短邊分組",
           *bars([(n, f"共 {p[1]:,} 張", [[p[0], q[0]], [100 * p[0] / p[1], 100 * q[0] / q[1]]]) for n, p, q in zip(("不到 10 像素", "10 到 32 像素", "32 像素以上"), a, b)],
                 ["找到的臉數", "佔該組的比例（%）"], [("沒有 FPN", GREY), ("有 FPN", BLUE)], [max(q[0] for q in b), 100], [0, 1]),
           f"{CNN}no_fpn_eval.json 與 full_eval.json，第 16 輪。{note}")

    loss, loss_n = ([e["loss"] for e in load(CNN + f)] for f in ("full.json", "no_fpn.json"))

    def fpn_loss(top):
        X, Y, out = curves([("", loss_n, GREY), ("", loss, BLUE)], list(range(1, 17)), [1, 4, 8, 12, 16], 1, 3.5, [1, 1.5, 2, 2.5, 3, 3.5], (M + 60, top + 10, W - M - 190, top + 370), 1, x_name="訓練輪數")
        for v, c, n in ((loss_n[-1], GREY, "沒有 FPN"), (loss[-1], BLUE, "有 FPN")):
            out += [dot(X(16), Y(v), c), text(X(16) + 16, Y(v) + (0 if c == GREY else 14), f"{n} {v:.3f}", 19)]
        return out
    figure("fpn_training_loss", "有 FPN 的版本，訓練損失一直比較低", "前 16 輪每一輪的平均訓練損失；兩組的損失函數與資料相同，可以直接比較", fpn_loss, 430,
           f"{CNN}full.json 與 no_fpn.json。縱軸從 1 開始。換損失或拿掉 Mosaic 的兩組，損失的定義或資料不同，不放在一起比。")

    run = loss + [e["loss"] for e in load(CNN + "long/training.json") if e["epoch"] > 16]

    def training(top):
        X, Y, out = curves([("", run, BLUE)], list(range(1, len(run) + 1)), [1, 16, 40, 64, 88, 112], .5, 3.5, [.5, 1, 1.5, 2, 2.5, 3, 3.5], (M + 60, top + 10, W - M - 30, top + 420), 1, x_name="訓練輪數")
        out.append(line(X(16), top + 10, X(16), top + 420, SOFT, 1.5, "6 4"))
        peak = max(range(16, len(run)), key=lambda i: run[i])
        out += [dot(X(16), Y(run[15]), BLUE), dot(X(112), Y(run[-1]), BLUE), dot(X(peak + 1), Y(run[peak]), BLUE, 5),
                text(X(16) + 16, top + 40, f"第 16 輪：損失 {run[15]:.3f}", 20, weight=600), text(X(16) + 16, top + 68, f"WIDER Hard {hard(full):.2f}%、FDDB {fddb(full):.2f}%", 19, color=SOFT),
                text(X(16) + 16, top + 96, "學習率從這裡重新開始", 19, color=SOFT),
                text(X(peak + 1) + 12, Y(run[peak]) - 14, f"第 {peak + 1} 輪回升到 {run[peak]:.3f}", 18, color=SOFT),
                text(X(112), Y(run[-1]) - 76, f"第 112 輪：損失 {run[-1]:.3f}", 20, "end", weight=600),
                text(X(112), Y(run[-1]) - 48, f"WIDER Hard {l_hard:.2f}%（{num(l_hard - hard(full), 2, True)}）、FDDB {l_fddb:.2f}%（{num(l_fddb - fddb(full), 2, True)}）", 19, "end", SOFT)]
        return out
    figure("training_curve", "訓練損失降到 0.951，FDDB 的 AP50 卻少了 6.52 點", "完整模型 112 輪的平均訓練損失，以及第 16 輪與第 112 輪的 AP50", training, 480,
           f"{CNN}full.json、long/training.json 與評估結果檔。縱軸從 0.5 開始。訓練時沒有記錄每一輪的驗證成績。")

    names = (("WIDER Easy", "easy"), ("WIDER Medium", "medium"), ("WIDER Hard", "hard"))
    table = [(n, "", [[pct(d[m][k]) for d in (full, long)] for m in ("wider_ap50", "wider_ap75")]) for n, k in names]
    table.append(("FDDB", "", [[pct(full["fddb_pooled"][m]), pct(long["fddb_fixed"][m])] for m in ("ap50", "ap75")]))
    figure("epochs_ap", "多訓練 96 輪：WIDER 三組都進步，FDDB 退步", "第 16 輪與第 112 輪的 AP（%）", *bars(table, ["AP50", "AP75"], [("第 16 輪", GREY), ("第 112 輪", BLUE)], [100, 100], [2, 2]),
           f"{CNN}full_eval.json 與 long/eval.json。WIDER 用分組 AP，FDDB 用統一計分。{note}")

    trio = lambda *ds: [[pct(d["precision"]) for d in ds], [pct(d["recall"]) for d in ds], [d["fp"] for d in ds]]
    heads = ["精確率（%）", "召回率（%）", "誤報數"]
    figure("epochs_errors", "多訓練之後找到更多臉，也多了誤報", "門檻固定 0.50，第 16 輪與第 112 輪", *bars([("WIDER Hard", "", trio(full["wider_hard_pooled"], long["wider_fixed"])), ("FDDB", "", trio(full["fddb_pooled"], long["fddb_fixed"]))],
           heads, [("第 16 輪", GREY), ("第 112 輪", BLUE)], [100, 100, long["wider_fixed"]["fp"]], [2, 2, 0], left=190), f"{CNN}full_eval.json 與 long/eval.json，統一計分。{note}")

    old = load("reports/course/cnn/eval.json")
    table = [(n, "", [[pct(d["wider_ap50"][k]) for d in (old, full, long)]]) for n, k in names] + [("FDDB", "", [[pct(old["fddb_pooled"]["ap50"]), fddb(full), l_fddb]])]
    figure("generations", "第二代在 WIDER Hard 上進步最多", "兩代人臉偵測 CNN 的 AP50（%）", *bars(table, [""], [("第一代，112 輪", GREY), ("第二代，16 輪", "#8fb6e3"), ("第二代，112 輪", BLUE)], [100], [2], left=230),
           f"reports/course/cnn/eval.json 與 {CNN}。兩代同時改了解析度、預測頭、損失、輸入、增強和批次大小，不是單一因素的對照。")

    pair = lambda one, two: [[pct(one[m]), pct(two[m])] for m in ("ap50", "ap75")]
    table = [("FDDB", "全部 2,838 張", pair(long["fddb_fixed"], fuse_f)), ("FDDB", "未參與選門檻的 1,986 張", pair(rest["single"], rest["fused"]))]
    table += [(n, "分組 AP", [[pct(long["wider_ap50"][k]), pct(fuse_w["graded50"][k])], [pct(long["wider_ap75"][k]), pct(fuse_w["graded75"][k])]]) for n, k in names]
    table.append(("COCO-WholeBody", "獨立驗證，1,168 張", pair(coco["baseline"], coco["consensus"])))
    figure("fusion_ap", "六視角融合在三份資料上的 AP50 都上升", "單一模型（第 112 輪）與六視角融合的 AP（%）", *bars(table, ["AP50", "AP75"], [("單一模型", GREY), ("六視角融合", BLUE)], [100, 100], [2, 2], left=270),
           f"{CNN}long/eval.json 與 consensus/。融合同時改了候選下限、候選數和門檻，是整套設定的比較。COCO 的臉框畫法不同，AP75 不到 1%。")

    table = [("FDDB", "全部 2,838 張", trio(long["fddb_fixed"], fuse_f)), ("FDDB", "未參與選門檻的 1,986 張", trio(rest["single"], rest["fused"])),
             ("WIDER Hard", "", trio(long["wider_fixed"], fuse_w)), ("COCO-WholeBody", "獨立驗證，1,168 張", trio(coco["baseline"], coco["consensus"]))]
    figure("fusion_errors", "融合之後找到更多臉，誤報也變少", "單一模型的門檻是 0.50，融合的門檻是 0.491", *bars(table, heads, [("單一模型", GREY), ("六視角融合", BLUE)], [100, 100, long["wider_fixed"]["fp"]], [2, 2, 0], left=260),
           f"{CNN}long/eval.json 與 consensus/，統一計分。COCO 的標註沒有涵蓋每一張臉，未配對的框不全是誤報。")

    lat = load(CNN + "consensus/latency.json")
    figure("fusion_latency", "融合的代價：推論時間變成 7 倍", "單張影像的推論時間（毫秒）", *bars([(n, "", [[lat["single"][k], lat["combined"][k]]]) for n, k in (("中位數", "p50_ms"), ("第 95 百分位", "p95_ms"))], [""],
           [("單一模型", GREY), ("六視角融合", BLUE)], [lat["combined"]["p95_ms"]], [2]), f"{CNN}consensus/latency.json。{lat['device']}，{lat['n']} 張，不含讀檔和後續的比對。")

    cal = load(CNN + "long/calibration.json"); grid = cal["grid"]; xs = [g["score"] for g in grid]

    def threshold(top):
        X, Y, out = curves([(n, [100 * g[k] for g in grid], c) for n, k, c in (("精確率", "precision", BLUE), ("召回率", "recall", WARM), ("F2", "f2", GREEN))], xs, [.2, .3, .4, .5, .6, .7, .8, .9][:sum(t <= xs[-1] for t in (.2, .3, .4, .5, .6, .7, .8, .9))],
                           0, 100, [0, 25, 50, 75, 100], (M + 60, top + 40, W - M - 30, top + 420), x_name="分數門檻")
        s = cal["selected"]
        out += [line(X(s["score"]), top + 40, X(s["score"]), top + 420, SOFT, 1.5, "6 4"), text(X(s["score"]) + 12, top + 62, f"選定的門檻 {s['score']:.2f}", 19, weight=600)]
        out += [dot(X(s["score"]), Y(100 * s[k]), c) for k, c in (("precision", BLUE), ("recall", WARM), ("f2", GREEN))]
        out += [text(X(s["score"]) + dx, Y(100 * s[k]) + dy, num(100 * s[k], 1), 18, a) for k, dx, dy, a in (("precision", 14, 24, "start"), ("recall", -12, 24, "end"), ("f2", 14, -12, "start"))]
        return legend([("精確率", BLUE), ("召回率", WARM), ("F2（偏重召回率）", GREEN)], top + 18) + out
    figure("threshold_curve", "門檻調高，精確率上升、召回率下降", "第 112 輪的權重在 WIDER 保留集（192 張）上的成績（%）", threshold, 480,
           f"{CNN}long/calibration.json。選法：精確率至少 75% 的門檻中，取 F2 最高的。")

    quad = lambda a, b: trio(a, b)[:2] + [[d["faces"] - d["tp"] for d in (a, b)], [d["fp"] for d in (a, b)]]
    table = [("WIDER Hard", "", quad(long["wider_fixed"], long["wider_tuned"])), ("FDDB", "", quad(long["fddb_fixed"], long["fddb_tuned"]))]
    figure("threshold_effect", "門檻從 0.50 調到 0.52：誤報變少，漏掉的臉變多", "第 112 輪的權重。每欄各自的刻度都從 0 開始", *bars(table, ["精確率（%）", "召回率（%）", "漏掉的臉", "誤報數"], [("門檻 0.50", GREY), ("門檻 0.52", BLUE)],
           [100, 100, table[0][2][2][1], table[0][2][3][0]], [2, 2, 0, 0], left=170), f"{CNN}long/eval.json，統一計分。調門檻不改變 AP。")

    c, p = long["close"], load(CNN + "long/portrait.json")
    table = [("16 輪，原圖", "門檻 0.50", c["old_standard"]), ("16 輪，縮到三分之一再補邊", "門檻 0.40", c["old_portrait"]), ("112 輪，原圖", "門檻 0.52", c["new_standard"]),
             ("112 輪，縮到三分之一再補邊", "門檻 0.52", c["new_portrait"]), ("112 輪，三種尺度擇優", "門檻 0.40，16 輪備援", p)]
    figure("closeup_fddb", "近照：把圖縮小再補邊，命中率變高", "FDDB 裁切出的 2,679 張近照的命中率（%）", *bars([(n, t, [[pct(d["recall"])], [d["misses"]]]) for n, t, d in table], ["命中率（%）", "漏掉的張數"],
           [("", lambda r: GREY if r in (0, 2) else BLUE)], [100, 1680], [2, 0], left=320), f"{CNN}long/eval.json 與 long/portrait.json。只有第 112 輪那一對的門檻相同。多尺度的規則是在這批照片上試出來的。")
    figure("closeup_coco", "換到獨立資料，多尺度近照的結果沒有那麼穩", "COCO-WholeBody 近照的命中率（%）", *bars([(n, f"{d['n']} 張", [[100 * d["old"] / d["n"], 100 * d["new"] / d["n"]]]) for n, d in (("置中裁切", coco["cropped"]), ("未裁切的大臉", coco["native"]))],
           [""], [("16 輪，單一尺度", GREY), ("多尺度含備援", BLUE)], [100], [2]), f"{CNN}consensus/independent.json。未裁切的大臉只有 51 張，分不出是不是真的退步。")


# ---------------------------------------------------------------- the small networks

def small():
    audit, where = load(OPS + "repair_audit/result.json"), load("course_final/repair_where.json")
    arm = audit["arms"]
    six = [("未裁切", "D0", INK), ("直接裁切", "D1", GREY), ("最小平方，無截距", "D3", GREEN), ("最小平方加截距", "D4", BLUE), ("較複雜的閉式方法", "D7", GREY), ("梯度蒸餾", "E2", WARM)]
    base = "24 個時序分類任務、144 個網路、288 次裁切的平均。"
    figure("repair_accuracy", "不重新訓練，就能修回大部分的損失", "剪枝後各種修復做法的正確率（%）；右欄是預測與原網路一致的比例", *dots([(n, arm[k]["accuracy"], None, None, f"{arm[k]['accuracy']:.2f}　　{arm[k]['agreement']:.2f}", c) for n, k, c in six],
           62, 68, range(62, 69), extra="正確率　　一致（%）", right=290, x_name="正確率（%），橫軸從 62 開始"), f"{OPS}repair_audit/result.json。{base}")

    ref, own = load(OPS + "referee/repair_intercept.json")["contrasts_recomputed"], audit["accuracy"]

    def ci(d, flip=1):
        lo, hi = sorted((flip * d["low"], flip * d["high"]))
        return flip * d["mean"], lo, hi
    pairs = [("最小平方，無截距", *ci(own["D4-D3"], -1), GREEN), ("較複雜的閉式方法", *ci(own["D7-D4"]), GREY), ("梯度蒸餾", *ci(own["E2-D4"]), WARM), ("未裁切", *ci(own["D0-D4"]), INK)]
    assert abs(ref["E2-D4"][0] - own["E2-D4"]["mean"]) < 1e-3
    span = lambda v, lo, hi: f"{num(v, 2, True)} [{num(lo)}, {num(hi)}]"
    figure("repair_differences", "四種修復做法裡，只有蒸餾勝過「最小平方加截距」", "各做法減去「最小平方加截距」的正確率差（百分點）與 95% 區間", *dots([(n, v, lo, hi, span(v, lo, hi), c) for n, v, lo, hi, c in pairs], -.5, 2, [-.5, 0, .5, 1, 1.5, 2], sign=True, tick_digits=1),
           f"{OPS}repair_audit/result.json。{base}區間來自 10,000 次任務重抽。")

    def places(top):
        y0, step = top + 40, 66
        X, out = axis(-10, 0, range(-10, 1, 2), M + 260, W - M - 390, y0, y0 + 4 * step, 0, True)
        out = legend([("直接裁切", GREY), ("最小平方加截距", BLUE), ("梯度蒸餾", WARM)], top + 18) + out
        out += [text(W - M - 350, y0 - 10, "蒸餾多出多少", 17, color=SOFT), text(W - M, y0 - 10, "省下的乘加", 17, "end", SOFT)]
        for r, d in enumerate(where["groups"]):
            y = y0 + step * (r + .5)
            out += [text(M, y + 7, d["name"], 20), line(X(d["cut"]), y, X(max(d["distil"], d["ls_b"])), y, RULE, 4)]
            out += [dot(X(d[k]), y, c, 8) for k, c in (("cut", GREY), ("ls_b", BLUE), ("distil", WARM))]
            out += [text(X(d["cut"]), y - 16, num(d["cut"]), 17, "middle", SOFT), text(W - M - 350, y + 7, span(*d["distil_minus_ls_b"]), 19), text(W - M, y + 7, f"{d['mac_saved_percent']:.0f}%", 19, "end")]
        return out
    figure("repair_where", "蒸餾多出來的部分，幾乎都來自裁混合層", "正確率相對於未裁切的差（百分點），依網路與裁切位置分組", places, 40 + 264 + 30,
           "course_final/repair_where.json，由 288 次裁切的原始紀錄彙整。方括號是 95% 區間；點重疊時蒸餾在最上面。這個分組是看過總結果之後才加做的，只能當線索。")

    per = {}
    for r in csv.DictReader((ROOT / OPS / "repair_audit/per_task.csv").open()):
        per.setdefault(r["task"], {})[r["arm"]] = float(r["accuracy"])
    tasks = sorted(((t, *(a[k] - a["D0"] for k in ("D1", "D4", "E2"))) for t, a in per.items()), key=lambda r: r[1])

    def by_task(top):
        y0, step = top + 40, 34
        lo = 5 * int(min(min(t[1:]) for t in tasks) // 5)
        X, out = axis(lo, 5, range(lo, 6, 5), M + 290, W - M - 20, y0, y0 + step * len(tasks), 0, True)
        out = legend([("直接裁切", GREY), ("最小平方加截距", BLUE), ("梯度蒸餾", WARM)], top + 18) + out
        for r, (t, *v) in enumerate(tasks):
            y = y0 + step * (r + .5)
            out += [text(M, y + 6, t, 18), line(X(min(v)), y, X(max(v)), y, RULE, 4)] + [dot(X(a), y, c, 7) for a, c in zip(v, (GREY, BLUE, WARM))]
        return out
    figure("repair_by_task", "24 個任務中有 22 個，最小平方加截距比直接裁切好", "每個任務的正確率相對於未裁切的差（百分點），依直接裁切的損失排序", by_task, 40 + 34 * 24 + 30,
           f"{OPS}repair_audit/per_task.csv。每個任務對兩種網路、三個種子與兩個裁切位置取平均；點重疊時蒸餾在最上面。")

    rows = load("course_final/ablation_result.json")["rows"]
    keys = (("cut", "直接裁切", GREY), ("ls", "最小平方，無截距", GREEN), ("ls_b", "最小平方加截距", BLUE), ("distil", "梯度蒸餾", WARM))

    def sweep(key, values, fixed, chosen, y_acc, y_kl, x_name, log):
        cells = [[r["arms"] for r in rows if r[key] == v and r[fixed[0]] == fixed[1]] for v in values]
        mean = lambda c, a, i: sum(x[a][i] for x in c) / len(c)

        def draw(top):
            out = legend([(n, c) for _, n, c in chosen], top + 18)
            for p, (name, (lo, hi, ticks, digits), f) in enumerate((("正確率相對於未裁切的差（百分點）", y_acc, lambda c, a: mean(c, a, 0) - mean(c, "full", 0)), ("輸出誤差（KL 散度）", y_kl, lambda c, a: mean(c, a, 1)))):
                x0 = M + 60 + p * 560
                out.append(text(x0 - 50, top + 62, name, 19, weight=600))
                X, Y, part = curves([(n, [f(c, a) for c in cells], color) for a, n, color in chosen], values, values, lo, hi, ticks, (x0, top + 86, x0 + 460, top + 386), digits, log, x_name=x_name, points=True)
                out += part
            return out
        return draw, 446
    figure("ablation_keep", "留下一半以上的通道時，各種修復幾乎沒有差別", "卷積網路的前饋層原有 48 個通道，改變留下的數量，128 筆校準輸入", *sweep("keep", [6, 12, 24, 36], ("budget", 128), keys, (-4, .5, [-4, -3, -2, -1, 0], 0), (0, .2, [0, .05, .1, .15, .2], 2), "留下的通道數", False),
           "course_final/ablation_result.json，24 個任務、2 個種子。看過主要結果後加做的探索。")
    cut = [sum(r["arms"]["cut"][1] for r in rows if r["budget"] == n and r["keep"] == 12) / 48 for n in (8, 16, 32, 64, 128)]
    figure("ablation_calibration", "校準輸入只有 8 筆時，截距讓輸出誤差少一半以上", "同一層留 12 個通道，改變校準輸入的筆數", *sweep("budget", [8, 16, 32, 64, 128], ("keep", 12), keys[1:], (-1, .25, [-1, -.75, -.5, -.25, 0, .25], 2), (0, .06, [0, .02, .04, .06], 2), "校準輸入的筆數", True),
           f"course_final/ablation_result.json，24 個任務、2 個種子。直接裁切沒有畫出，它的 KL 散度是 {min(cut):.2f} 到 {max(cut):.2f}。看過主要結果後加做的探索。")

    group = load(OPS + "interchange/where.json"); al = group["all 44"]
    mixers = [("逐通道卷積", "conv", WARM), ("區塊預測，動態權重", "cross", BLUE), ("區塊預測，固定權重", "equal", BLUE), ("自注意力", "attention", BLUE)]
    figure("mixers", "只有逐通道卷積穩定勝過不混合", f"各混合層減去「不混合」（{al['macro']['none']:.2f}%）的正確率差（百分點）與 95% 區間", *dots([(n, *al["minus_none"][k], f"{al['macro'][k]:.2f}　{span(*al['minus_none'][k])}", c) for n, k, c in mixers],
           -2.5, 1.5, [-2, -1, 0, 1], sign=True, extra="正確率（%）　差值與區間", right=370, left=250), f"{OPS}interchange/where.json。44 個任務、每種 5 個種子，共 1,100 個網路；區間來自 20,000 次任務重抽。")

    def facets(top):
        out = []
        for i, (name, key) in enumerate((("訓練樣本不到 200 筆", "train below 200"), ("訓練樣本 200 筆以上", "train 200 or more"), ("單通道訊號", "32 univariate"), ("多通道訊號", "12 multichannel"))):
            x0, y0 = M + (i % 2) * 560, top + (i // 2) * 250
            X, part = axis(-4, 2, [-4, -2, 0, 2], x0 + 200, x0 + 510, y0 + 40, y0 + 200, 0, True)
            out += part + [text(x0, y0 + 24, f"{name}（{group[key]['tasks']} 個任務）", 19, weight=600)]
            for r, (n, k, c) in enumerate(mixers):
                v, lo, hi = group[key]["minus_none"][k]; y = y0 + 40 + 40 * (r + .5)
                out += [text(x0, y + 6, n, 18), line(X(lo), y, X(hi), y, c, 3), dot(X(v), y, c)]
        return out
    figure("mixers_by_group", "自注意力在訓練樣本少的任務上落後最多", "各混合層減去「不混合」的正確率差（百分點）與 95% 區間，兩種分法各自涵蓋全部 44 個任務", facets, 485,
           f"{OPS}interchange/where.json。事後的分組，每組任務不多，只能當線索。")

    vote = load(OPS + "interchange/confirm.json")["macro_arms"]
    figure("voting", "多訓練幾個種子來投票，比換混合層有用", "多數決投票的正確率（%）", *dots([(n, vote[k], None, None, f"{vote[k]:.2f}　{num(vote[k] - vote['single'], 2, True) if k != 'single' else ''}", c) for n, k, c in
           (("單一網路，不投票", "single", GREY), ("同一種混合層的 5 個種子", "vote_same", BLUE), ("五種混合層各一個", "vote_mixed", BLUE), ("只用卷積的 5 個種子", "vote_best_single", WARM))], 69, 72.5, [69, 70, 71, 72], extra="正確率　和不投票的差", right=290, x_name="正確率（%），橫軸從 69 開始"),
           f"{OPS}interchange/confirm.json。44 個任務等權；第二列是五種混合層的平均。")

    demo = load("course_final/demo_result.json")
    names = {"none": "混合層：不混合", "conv": "混合層：逐通道卷積", "attention": "混合層：自注意力"}
    rows = [("修復：" + k, v[0], None, None, f"{v[0]:.2f}", {"直接裁切": GREY, "未裁切": INK, "梯度蒸餾": WARM, "最小平方": GREEN}.get(k, BLUE)) for k, v in demo["repair"].items()]
    rows += [(names[k], v, None, None, f"{v:.2f}", WARM if k == "conv" else BLUE) for k, v in demo["mixers"].items()]
    rows += [("投票：同一種混合層", demo["vote_same"], None, None, f"{demo['vote_same']:.2f}", BLUE), ("投票：不同混合層", demo["vote_mixed"], None, None, f"{demo['vote_mixed']:.2f}", BLUE)]
    figure("demo", "示範程式的輸出", "demo.py 用 4 個任務、3 個種子訓練 36 個小網路的平均正確率（%）", *dots(rows, 57, 66, [57, 60, 63, 66], step=44, right=130, left=320, x_name="正確率（%），橫軸從 57 開始"),
           "course_final/demo_result.json。這是現場示範用的縮小版，數字和完整實驗不同。")

    table = next(s for s in (ROOT / "reports/box_convention/README.md").read_text().splitlines() if s.startswith("| 一般做法"))
    ap = [tuple(map(float, m)) for m in re.findall(r"([\d.]+)／([\d.]+)", table)]

    def boxes(top):
        X, Y, out = curves([("", [a for a, _ in ap], GREY), ("", [b for _, b in ap], BLUE)], list(range(7)), list(range(7)), 0, 100, [0, 25, 50, 75, 100], (M + 60, top + 40, W - M - 30, top + 400), names=["0", "1", "2", "4", "8", "16", "64"], x_name="每個來源用來校準的影像數", points=True)
        out += [text(X(i) + (12 if i == 0 else 0), Y(ap[i][k]) + (28 if i == 0 else -16), f"{ap[i][k]:.1f}", 18, "start" if i == 0 else "middle") for i in (0, 5) for k in (0, 1)]
        return legend([("AP50", GREY), ("AP75", BLUE)], top + 18) + out
    figure("box_convention", "用 16 張照片校準框的畫法，AP75 從 19.3% 升到 64.8%", "現成的人臉偵測器在四個資料來源上的平均 AP（%），不含 FDDB 與 COCO", boxes, 460,
           "reports/box_convention/README.md。這是另一項分析，還沒有用在本報告的 CNN 上。橫軸不是等比例。")


# ---------------------------------------------------------------- structure

def box(x, y, w, h, title, lines=(), hot=False, left=False):
    """Rounded box with a bold first line; hot marks the part the report changes or explains."""
    at, anchor = (x + 20, "start") if left else (x + w / 2, "middle")
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{"#eaf1fa" if hot else "#fff"}" stroke="{BLUE if hot else "#b9c4d6"}" stroke-width="{2.5 if hot else 2}"/>']
    first = y + h / 2 + 7 - 13.5 * len(lines)
    out.append(text(at, first, title, 20, anchor, weight=600 if lines else 400))
    return out + [text(at, first + 27 * (i + 1), s, 17, anchor, SOFT) for i, s in enumerate(lines)]


def arrow(x1, y1, x2, y2, color="#8a97ab", w=2):
    """Straight horizontal or vertical arrow."""
    dx, dy = (x2 > x1) - (x2 < x1), (y2 > y1) - (y2 < y1)
    a, b = 5 + w, 9 + w
    head = f"{x2},{y2} {x2 - b * dx - a * dy},{y2 - b * dy - a * dx} {x2 - b * dx + a * dy},{y2 - b * dy + a * dx}"
    return [line(x1, y1, x2 - (b - 1) * dx, y2 - (b - 1) * dy, color, w), f'<polygon points="{head}" fill="{color}"/>']


def diagrams():
    def cnn(top):
        x, wide, h, step = (M, 250, 562, 826), (150, 256, 208, 318), 88, 136
        out = box(x[0], top, wide[0], h, "輸入", ["640 × 640 灰階"]) + arrow(x[0] + wide[0], top + h / 2, x[1], top + h / 2)
        for i, (stride, grid, channels, face, cells) in enumerate(((8, 80, 48, "小臉 · 長邊不到 40 像素", 6400), (16, 40, 80, "中臉 · 長邊 40 到 96 像素", 1600), (32, 20, 128, "大臉 · 長邊 96 像素以上", 400))):
            y = top + i * step
            out += box(x[1], y, wide[1], h, f"骨幹第 {i + 1} 階 · 步長 {stride}", [f"{grid} × {grid} 格 · {channels} 通道"])
            out += box(x[2], y, wide[2], h, "1 × 1 卷積", ["投影到 48 通道"], hot=True) + box(x[3], y, wide[3], h, face, [f"{cells:,} 格，每格 5 個數字"])
            out += arrow(x[1] + wide[1], y + h / 2, x[2], y + h / 2) + arrow(x[2] + wide[2], y + h / 2, x[3], y + h / 2)
            if i:
                out += arrow(x[1] + wide[1] / 2, y - step + h, x[1] + wide[1] / 2, y) + arrow(x[2] + 50, y, x[2] + 50, y - step + h, BLUE, 3.5)
                out.append(text(x[2] + 68, y - (step - h) / 2 + 6, "上採樣後相加", 17, weight=600))
        return out
    figure("detector_structure", "三個尺度各自預測，FPN 把深層特徵往淺層送", "人臉偵測 CNN 的結構。FPN 是圖中兩個向上的箭頭，不增加任何參數；消融實驗拿掉的就是它們", cnn, 2 * 136 + 88,
           "cnn2.py 的 Detector。每格的 5 個數字是人臉分數、中心偏移兩個、對數寬與對數高。合計 8,400 格，499,615 個參數。", "程式")

    def fusion(top):
        out = box(M, top + 144, 152, 88, "一張照片", ["640 × 640"]) + arrow(M + 152, top + 188, 252, top + 188)
        out.append(f'<rect x="252" y="{top}" width="450" height="376" rx="10" fill="none" stroke="{RULE}" stroke-width="2"/>')
        for y, head, views in ((0, "第 112 輪的權重 · 四個視角", ("原圖", "水平翻轉", "縮小一半", "縮小一半＋翻轉")), (220, "第 16 輪的權重 · 兩個視角", ("原圖", "水平翻轉"))):
            out.append(text(276, top + y + 38, head, 18, weight=600))
            for i, v in enumerate(views):
                out += box(276 + 206 * (i % 2), top + y + 56 + 70 * (i // 2), 196, 58, v)
        x, w = 756, W - M - 756
        out += arrow(702, top + 56, x, top + 56)
        out += box(x, top, w, 112, "1　配對", ["還原到原圖座標，IoU 0.35 以上", "視為同一張臉"], left=True) + arrow(x + w / 2, top + 112, x + w / 2, top + 138)
        out += box(x, top + 138, w, 112, "2　融合分數", ["0.65 × 加權平均 ＋ 0.35 × 最高分", "沒看到這個框的視角算 0 分"], hot=True, left=True) + arrow(x + w / 2, top + 250, x + w / 2, top + 276)
        return out + box(x, top + 276, w, 100, "3　輸出", ["去掉重複的框，分數 0.491 以上才留下"], left=True)
    figure("fusion_flow", "多個視角都看到的框，才拿得到高分", "六視角融合的流程。兩份權重各看原圖與翻轉，第 112 輪的權重再看縮小一半的圖；共六次推論，不必重新訓練", fusion, 376,
           f"consensus.py 的 fusion，門檻見 {CNN}consensus/policy.json。", "程式")

    def series(top):
        w, gap, y, h = 188, 37, top + 74, 124
        parts = (("輸入序列", ["32 到 256 個位置", "1 到 61 個通道"]), ("前端", ["兩層一維卷積", "核寬 3，GELU"]), ("混合層", ["讓不同位置", "交換資訊"]), ("前饋層", ["24 → 48 → 24", "逐位置計算"]), ("讀出", ["平均與最大池化", "兩層分類器"]))
        notes = {2: ("剪枝：裁到三分之一", "比較：換成五種之一"), 3: ("剪枝：裁到四分之一",)}
        out = []
        for i, (title, rows) in enumerate(parts):
            x = M + i * (w + gap)
            out += box(x, y, w, h, title, rows, hot=i in notes)
            if i:
                out += arrow(x - gap, y + h / 2, x, y + h / 2)
            if i in notes:
                a, b, up = x - 16, x + w + 8, y - 38
                out += [f'<path d="M{a} {y + h / 2}V{up}H{b}V{y + h / 2 - 12}" fill="none" stroke="#8a97ab" stroke-width="2" stroke-dasharray="6 4"/>', f'<polygon points="{b},{y + h / 2 - 3} {b - 6},{y + h / 2 - 14} {b + 6},{y + h / 2 - 14}" fill="#8a97ab"/>']
                out += [text(x + w / 2, up - 12, "殘差連接", 17, "middle", SOFT), line(x + w / 2, y + h, x + w / 2, y + h + 22, BLUE, 2.5)]
                out += [text(x + w / 2, y + h + 46 + 27 * j, s, 18, "middle") for j, s in enumerate(notes[i])]
        return out
    figure("small_network_structure", "剪枝和混合層比較，動的都是中間兩層", "小型時序分類網路的結構，以及兩個實驗各自改動的位置", series, 74 + 124 + 80,
           "結構同 course_final/demo.py 的 Net；完整實驗用 24 個任務（剪枝）與 44 個任務（混合層）。", "程式")


# ---------------------------------------------------------------- files

def rebuild_where():
    """Group the 288 recorded cuts by network and place; needs the raw records, which stay out of the repository."""
    import numpy as np
    raw = ROOT / "data/operator_routes/repair_audit/raw.csv"
    acc, ucr = {}, load("reports/universal_delta/unseen.json")
    for r in csv.DictReader(raw.open()):
        if r["view"] == "clean":
            acc.setdefault((r["network"], r["layer"], r["arm"], r["task"]), []).append(100 * float(r["correct"]) / float(r["count"]))
    tasks = list(ucr); kind = np.array([ucr[t]["group"] == "UCR" for t in tasks]); rng = np.random.default_rng(5)
    draws = np.stack([np.concatenate([rng.choice(g, len(g)) for g in (np.flatnonzero(kind), np.flatnonzero(~kind))]) for _ in range(10000)])
    saved = {}
    for f in glob.glob(str(ROOT / "data/universal_delta/subset_recovery/*.json")):
        d = json.loads(Path(f).read_text())
        for layer, v in d["layers"].items():
            saved.setdefault((d["network"], layer), []).append(100 * (1 - v["mac"][1] / v["mac"][0]))
    out = []
    for name, net, layer in (("注意力，裁混合層", "attention", "mixer"), ("卷積，裁混合層", "conv", "mixer"), ("注意力，裁前饋層", "attention", "ff"), ("卷積，裁前饋層", "conv", "ff")):
        v = {a: np.array([np.mean(acc[net, layer, a, t]) for t in tasks]) for a in ("D0", "D1", "D4", "E2")}
        gap = v["E2"] - v["D4"]
        out.append(dict(name=name, network=net, layer=layer, mac_saved_percent=round(float(np.median(saved[net, layer])), 1), cut=round(float((v["D1"] - v["D0"]).mean()), 4), ls_b=round(float((v["D4"] - v["D0"]).mean()), 4),
                        distil=round(float((v["E2"] - v["D0"]).mean()), 4), distil_minus_ls_b=[round(float(x), 4) for x in (gap.mean(), *np.quantile(gap[draws].mean(1), [.025, .975]))]))
    doc = dict(note="Accuracy in percentage points against the uncut network, 24 tasks weighted equally. Intervals: 10,000 task resamples within UCR and UEA, seed 5.", raw_sha256=load(OPS + "repair_audit/result.json")["raw"]["sha256"], groups=out)
    (HERE / "repair_where.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")


def browser():
    home = Path.home()
    found = [os.environ.get("CHROME", "")] + [shutil.which(n) or "" for n in ("google-chrome", "chromium", "chrome")]
    found += sorted(map(str, home.glob("Library/Caches/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell")), reverse=True)
    found += ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]
    return next((f for f in found if f and Path(f).exists()), None) or sys.exit("No Chrome or Chromium found; set CHROME to its path.")


def main():
    if "--where" in sys.argv:
        return rebuild_where()
    detector(); small(); diagrams()
    OUT.mkdir(exist_ok=True)
    chrome = browser()
    with tempfile.TemporaryDirectory() as tmp:
        for name, _, _, _, svg, height in FIGURES:
            page = Path(tmp) / f"{name}.html"
            page.write_text(f'<!doctype html><meta charset="utf-8"><style>body{{margin:0}}svg{{display:block}}</style>{svg}')
            subprocess.run([chrome, "--headless", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2", f"--user-data-dir={tmp}/profile", f"--window-size={W},{height}",
                            f"--screenshot={OUT / (name + '.png')}", page.as_uri()], check=True, capture_output=True, timeout=120)
    lines = ["# 報告數據的圖檔", "", f"共 {len(FIGURES)} 張 PNG，寬 2,400 像素、白底，可以直接貼進文件或投影片。前 {len(FIGURES) - 3} 張是數據圖，由 `course_final/figures.py` 讀結果檔畫出；最後 3 張是結構圖。重新產生：", "",
             "```bash", ".venv/bin/python course_final/figures.py", "```", ""]
    for name, title, sub, source, _, _ in FIGURES:
        lines += [f"## {name[:2]}　{title}", "", f"{sub}。{source}", "", f"![{title}]({name}.png)", ""]
    (OUT / "README.md").write_text("\n".join(lines))
    print(len(FIGURES), "figures")


if __name__ == "__main__":
    main()
