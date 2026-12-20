"""Generate the internal English manuscript from the checked aggregate JSON files."""

import json
from pathlib import Path
from statistics import mean

from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "reports/phase2"


def read(key):
    return json.loads((DIR / (key + ".json")).read_text())


panel = read("transfer")
other = read("extension")
legacy = read("legacy")["results"]
diagnosis = read("witness")
meta = read("datasets")
cpu = read("cpu_arm64")
gpu = read("mps_arm64")
macro = panel["macro"]
contrast = panel["anchored_minus"]["equal"]

dest = ROOT / "output/pdf/cvrm-transfer-study.pdf"
dest.parent.mkdir(exist_ok=True, parents=True)
W, H = 612, 792
x0, x1 = 51, 561
blue = "#102C45"
teal = "#006D67"
red = "#B54429"
body = "#203348"
grey = "#486073"
line = "#CFDCE1"
pale = "#E9F4F2"
paler = "#F3F6F8"
c = canvas.Canvas(str(dest), pagesize=(W, H), pageCompression=1)
c.setTitle("When does local validation transfer? A controlled study of residual mixing")
c.setAuthor("Project G research draft")
base = Path("/System/Library/Fonts/Supplemental")
if (base / "Georgia.ttf").exists():
    for n, font in [
        ("Book", "Georgia.ttf"),
        ("BookBold", "Georgia Bold.ttf"),
        ("Sans", "Arial.ttf"),
        ("SansBold", "Arial Bold.ttf"),
    ]:
        pdfmetrics.registerFont(TTFont(n, str(base / font)))
else:
    import reportlab

    fontdir = Path(reportlab.__file__).parent / "fonts"
    for n, font in [
        ("Book", "Vera.ttf"),
        ("BookBold", "VeraBd.ttf"),
        ("Sans", "Vera.ttf"),
        ("SansBold", "VeraBd.ttf"),
    ]:
        pdfmetrics.registerFont(TTFont(n, str(fontdir / font)))
pdfmetrics.registerFontFamily("Book", normal="Book", bold="BookBold")
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="SansBold")


def color(col):
    return HexColor(col)


def txt(x, y, s, size=10, font="Sans", col=body, align="left"):
    c.setFillColor(color(col))
    c.setFont(font, size)
    fn = {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}[align]
    fn(x, H - y, str(s))


def rule(y, a=x0, b=x1, col=line, w=0.6):
    c.setStrokeColor(color(col))
    c.setLineWidth(w)
    c.line(a, H - y, b, H - y)


def rect(x, y, w, h, col):
    c.setFillColor(color(col))
    c.rect(x, H - y - h, w, h, stroke=0, fill=1)


def para(y, s, size=10.8, leading=15.5, x=x0, w=510, font="Book", col=body):
    s = s.replace("^T", "<super>T</super>")
    p = Paragraph(
        s,
        ParagraphStyle(
            "para",
            fontName=font,
            fontSize=size,
            leading=leading,
            textColor=color(col),
            splitLongWords=True,
        ),
    )
    _, height = p.wrap(w, 720)
    p.drawOn(c, x, H - y - height)
    return y + height


def section(y, s):
    txt(x0, y + 14, s, 13, "SansBold", teal)
    return y + 22


def caption(y, s):
    return para(y, s, 9.3, 12.4, font="Sans", col=grey)


def start(page, name, title):
    c.bookmarkPage("p" + str(page))
    c.addOutlineEntry(name, "p" + str(page))
    txt(x0, 32, "PROJECT G    /    METHODS", 8.6, "SansBold", teal)
    txt(x1, 32, "RESEARCH DRAFT     /     " + name.upper(), 8.6, "SansBold", grey, "right")
    rule(43, col=blue, w=0.9)
    rule(751)
    txt(x0, 769, "CVRM     /     EXPERIMENTAL SERIES 02", 8.5, "SansBold", grey)
    txt(x1, 769, f"{page:02d}    /    07", 9, "SansBold", blue, "right")
    if title:
        txt(x0, 80, title, 20, "BookBold", blue)
        return 99
    return 63


def finish(y):
    print(c.getPageNumber(), round(y, 1), flush=True)
    if y > 742:
        raise ValueError("Content reaches page footer")
    c.showPage()


def table(y, headers, rows, widths, height=20, size=9.6, marks=()):
    assert sum(widths) == 510
    for i, row in enumerate([headers] + rows):
        bg = blue if i == 0 else pale if i - 1 in marks else paler if i % 2 == 0 else "#FFFFFF"
        rect(x0, y, 510, height, bg)
        x = x0
        for j, (s, w) in enumerate(zip(row, widths, strict=True)):
            font = "SansBold" if i == 0 or i - 1 in marks else "Sans"
            fs = min(
                size if i else size - 0.2,
                (w - 11) * size / max(1, pdfmetrics.stringWidth(str(s), font, size)),
            )
            txt(
                x + 6 if j == 0 else x + w - 6,
                y + height / 2 + fs * 0.34,
                s,
                fs,
                font,
                "#FFFFFF" if i == 0 else body,
                "left" if j == 0 else "right",
            )
            x += w
        y += height
    rule(y)
    return y


def eq(y, rows):
    rect(x0, y, 510, len(rows) * 19 + 16, paler)
    for j, s in enumerate(rows):
        para(y + 7 + 19 * j, s, 11.2, 15, x0 + 12, 485, "Book", blue)
    return y + 19 * len(rows) + 22


y = start(1, "Overview", None)
txt(x0, 77, "ARTICLE     /     SEQUENCE RECOGNITION", 10, "SansBold", teal)
txt(x0, 123, "When does local validation transfer?", 25, "BookBold", blue)
txt(x0, 153, "A controlled study of residual mixing", 20, "Book", blue)
txt(x0, 181, "Five paired seeds, 15 primary tasks and a ten-task transfer check", 11, "Sans", grey)
rule(197)
y = section(212, "Abstract")
y = para(
    y,
    "A local predictor can fit a held-out region of a signal yet make a neighboring region worse. We study this failure in a residual mixer that predicts a target block from near and distant supports. The model uses one half of the block to choose a mixture for the other. We derive a descent bound for the regularized validation objective and an exact criterion for transfer to the target. A task-trained coefficient lets each head depart from equal weighting.",
)
y = para(
    y + 8,
    f"On 15 fixed archive splits the task-trained variant scored {macro['anchored'] * 100:.2f}% mean accuracy against {macro['equal'] * 100:.2f}% for equal weighting. The paired difference was {contrast['mean_pp']:+.3f} percentage points (95% dataset bootstrap interval {contrast['ci95_pp'][0]:+.3f} to {contrast['ci95_pp'][1]:+.3f}). A MiniRocket classifier reached {macro['minirocket'] * 100:.2f}%. Across ten additional datasets, replacing one of two feature banks with context residuals did not improve mean accuracy. The clearest gain was computational. Our optimized CPU path reduced layer latency by 2.49x at 4,096 sites relative to our prior implementation.",
)
y = section(y + 19, "1    The empirical question")
y = para(
    y,
    "Local regression and test-time memory provide ways to combine observations [1-3]. A separate decision is how much trust to place in each source. We ask whether held-out feature reconstruction can guide a recognition model better than a fixed average. Holding the stem and readout design fixed helps us separate the value of the predictor from that of its routing rule.",
)
y += 21
for j, (tag, text1, text2) in enumerate(
    [
        ("01   FIT", "Two affine maps", "Neighboring and distant blocks"),
        ("02   VALIDATE", "A selects for B", "A constrained two-weight fit"),
        ("03   WRITE", "B receives the update", "Repeat with A and B reversed"),
    ]
):
    x = x0 + j * 173
    rect(x, y, 164, 79, pale if j == 1 else paler)
    txt(x + 10, y + 18, tag, 8.8, "SansBold", teal)
    txt(x + 10, y + 40, text1, 10.8, "SansBold", blue)
    txt(x + 10, y + 60, text2, 9.1, "Sans", grey)
y = caption(
    y + 89,
    "Figure 1. The two fits exclude the entire target block. Validation uses hidden features of this sample, without test labels. The outer network retains an identity path.",
)
y = para(
    y + 16,
    "Scope. This draft concerns small offline classifiers. It does not claim a new state of the art, independence between neighboring positions, or an improvement in the deployed face recognition system.",
    10.0,
    14.6,
    font="Sans",
    col=grey,
)
finish(y)

y = start(2, "Method", "2    An affine predictor with two sources")
y = para(
    y,
    "Partition a sequence into equal blocks. For a target block T, let L contain its immediate neighbors and R all remaining blocks outside T and L. In images, L uses the four axial neighbors. Split T into two alternating folds A and B. Per head, project each input into a scalar key k in (-1, 1) using tanh and a vector v of dimension d. The keys are shared across the two fits.",
)
y = section(y + 13, "2.1    Block statistics")
y = para(
    y,
    "On each support, minimize mean squared reconstruction error plus 0.1 times the squared slope norm. Average over valid positions only.",
)
y = eq(
    y + 9,
    ["b = (mean(kv) - mean(k) mean(v)) / (var(k) + 0.1)", "a = mean(v) - b mean(k),      p(k) = a + bk"],
)
y = para(
    y,
    "An empty support predicts zero. One pass accumulates the count and sums of k, k squared, v, kv and the squared norm of v. Adding neighbors and subtracting their statistics and T from global totals yields both supports. A scalar key is inexpensive but cannot represent arbitrary content-dependent similarity [1-3].",
)
y = section(y + 13, "2.2    Cross-fitted routing")
y = para(
    y,
    "Stack predictions on B into two columns of D and flatten the values into y. We choose a nonnegative pair w with sum at most one. This permits a zero update. The regularized objective is",
)
y = eq(
    y + 8,
    [
        "J(w) = ||y - Dw||² + r ||w||² + 0.04 ||y||² (w₁ + w₂)",
        "r = 0.075 (||y||² + ||D||²<sub>F</sub> + 0.000001)",
    ],
)
y = para(
    y,
    "F denotes the Frobenius norm. The regularized Gram matrix is positive definite. We check the free minimizer, nonnegative axes and budget boundary using the six statistics. In particular, the dot product of affine predictions a+bk and c+fk equals n(a·c) + sum(k)(a·f+b·c) + sum(k²)(b·f). This eliminates the need to store two full prediction maps. Cross-validation and constrained stacking have prior art [4].",
)
y = section(y + 13, "2.3    A trainable departure from equal weighting")
y = para(
    y,
    "Let w* minimize J on fold B, and let w0 = (0.5, 0.5). On A we apply w0 + t(w* - w0), then exchange the folds. Fixed mixing sets t = 0 and cross-fitting sets t = 1. The anchored model learns t = tanh(s) for each head from classification loss, starting at s = 0. A negative value allows extrapolation and may exceed the original unit budget. The next result only covers t between zero and one.",
)
y = section(y + 12, "2.4    Execution cost")
y = para(
    y,
    "For N sites, C channels and G blocks with bounded degree, mixing costs O(NC + GC). Dense projections cost O(NC²). A head of width d stores 2d + 4 numbers per fold. The packed CPU path reuses its workspace across samples and heads. This accounting excludes materialized projections, inputs and results.",
    10.35,
    14.2,
)
finish(y)

y = start(3, "Theory", "3    An improvement that may not transfer")
y = section(y, "Proposition 1    Regularized improvement on the witness fold")
y = para(
    y,
    "For the witness fold B, write H = D^T D + rI and let d = w* - w0. For any feasible initial point w0 and any t in [0, 1], the update w(t) = w0 + td satisfies",
)
y = eq(y + 9, ["J(w0) - J(w(t)) ≥ t(2 - t) d^T H d."])
y = para(
    y,
    "<b>Proof.</b> First-order optimality on the convex feasible set gives grad J(w*) · (w0 - w*) ≥ 0. Since grad J(w0) = grad J(w*) - 2Hd, we have grad J(w0) · d ≤ -2d^T H d. Expanding the quadratic exactly gives the result. No distributional or independence assumptions enter this argument.",
)
y = section(y + 14, "Corollary    Exact target-side test")
y = para(
    y,
    "On A, hold d fixed and define u = D<sub>A</sub>d and e = y<sub>A</sub> - D<sub>A</sub>w0. For positive t, the unregularized target error improves strictly if and only if the following inequality holds.",
)
y = eq(y + 9, ["2(e · u) > t ||u||²"])
y = para(
    y,
    "This follows from expanding ||e||² - ||e - tu||². It is an offline diagnostic. Using the target values to choose t at inference would defeat the split. As a counterexample, take the same two predictions (1, 0) on both folds, y<sub>B</sub> = 1 and y<sub>A</sub> = -1. With the stated penalties w* is about (0.852, 0). The target squared error rises from 2.25 at equal weights to about 3.43.",
)
y = section(y + 14, "3.1    A check on frozen models")
tasks = {
    "digits": "Digits",
    "speech": "Arabic digits",
    "activity": "Human activity",
    "age": "Age estimation",
    "ford": "FordA",
}
y = table(
    y + 3,
    ["Task", "Decisions", "Bound violations", "Worse than equal", "SSE gain"],
    [
        [
            tasks[t],
            f"{r['n']:,}",
            str(r["violations"]),
            f"{r['worse_than_equal'] / r['n']:.2%}",
            f"{r['total_gain'] / r['total_baseline_sse']:+.2%}",
        ]
        for t, r in diagnosis.items()
    ],
    [126, 86, 97, 109, 92],
    19,
    9.4,
    marks=(2,),
)
y = caption(
    y + 7,
    "Table 1. One decision is a sample-block-fold-head tuple. A violation is a witness bound gap below -0.0000001 at t = 1. The final two columns concern unregularized target error. SSE gain is total squared-error reduction divided by total equal-mixture error.",
)
y = para(
    y + 11,
    "All 609,216 checks use seed 137 from the first study. Human activity has frequent but small errors. The fraction of worse decisions is therefore not a proxy for the net change in error. These decisions are correlated within each recording.",
    10.4,
    14.2,
)
finish(y)

y = start(4, "Transfer panel", "4    Does task supervision help routing?")
y = para(
    y,
    "Before fitting, we committed a 15-task subset of the UCR archive [5], five paired seeds and a primary contrast (Git 00d559a). This was an internal protocol, not an independent preregistration. Neural inputs were resampled to the nearest multiple of eight, with a minimum of 32. Blocks contained eight sites. Only training rows determined normalization. MiniRocket retained original lengths [6].",
)
y = section(y + 10, "4.1    Accuracy by dataset")


def label(t):
    return t.replace("SonyAIBORobotSurface1", "Sony robot 1")


def pct(v):
    return f"{100 * v:.2f}"


modes = ["anchored", "equal", "cross", "conv", "attention", "minirocket"]
rows = []
for t, d in panel["datasets"].items():
    rows.append(
        [label(t), str(meta[t]["train"]) + "/" + str(meta[t]["test"])]
        + [pct(d[m]["mean"]) for m in modes]
    )
rows.append(["Macro average", ""] + [pct(macro[m]) for m in modes])
y = table(
    y,
    ["Dataset", "Train/test", "Anchor", "Equal", "Cross", "Conv", "SDPA", "MiniRocket"],
    rows,
    [103, 65, 58, 52, 52, 53, 54, 73],
    17.7,
    9.25,
    marks=(15,),
)
y = caption(
    y + 7,
    "Table 2. Test accuracy in percent. Each row averages seeds 137, 281, 523, 733 and 947. The final row weights datasets equally. SDPA denotes three-head softmax attention. Sony robot 1 denotes SonyAIBORobotSurface1. The convolution control is depthwise followed by pointwise mixing.",
)
y = section(y + 10, "4.2    Paired inference")
y = para(
    y,
    "The anchor won on 5 datasets, tied on 3 and lost on 7 against equal mixing (two-sided exact sign test, p = 0.774). We resampled 15 dataset means with replacement 20,000 times using seed 1729. Ties are omitted in the sign test. The percentile interval on page 1 describes variation over this selected panel. It cannot establish equivalence. The median absolute value of t was 0.031 across fitted heads.",
    10.45,
    14.5,
)
y = para(
    y + 8,
    "The original cross-fitted model had the highest neural macro average. Its exploratory advantage over equal mixing was 0.62 points (95% interval -0.18 to +1.58). The much larger difference between all neural variants and MiniRocket suggests that encoding sequential structure is a more pressing issue than fine adjustment of the gate.",
    10.45,
    14.5,
)
finish(y)

y = start(5, "Controls", "5    What survives stronger controls?")
y = section(y, "5.1    Removing components")
secondary = [
    ("Near only", "near"),
    ("Far only", "far"),
    ("Means only", "mean"),
    ("No mixer", "none"),
    ("Linear attn.", "linear"),
    ("Mamba block", "mamba"),
]
y = table(
    y,
    [n for n, k in secondary],
    [[pct(macro[k]) for n, k in secondary]],
    [84, 80, 82, 84, 84, 96],
    21,
    9.5,
)
y = caption(
    y + 6,
    "Table 3. Macro accuracy (%) over the same 15 tasks. The mean-only variant sets the regression slope to zero. Linear attention uses a positive ELU+1 map [7]. We added one selective state-space block [8] using mambapy 1.2.0, state width 4 and expansion 1. This causal module is an exploratory control in a noncausal model.",
)
y = para(
    y + 12,
    "All neural models used two width-24 convolutional layers, one mixing stage, a feed-forward residual and the same form of pooled readout. We trained for 40 epochs with AdamW (weight decay 0.01), batch 64 and cosine decay from 0.003 to 0.0003. Evaluation used the final epoch. The anchor adds three scalars. No architecture-specific tuning was performed.",
    10.4,
    14.3,
)
y = section(y + 12, "5.2    Changes in width")
wid = ["anchored", "equal", "attention"]
scale = panel["scale"]
y = table(
    y,
    ["Channels", "Anchor", "Equal", "Attention", "Anchor parameters"],
    [
        [str(w)]
        + [
            pct(sum(record[str(w)][method]["mean"] for record in scale.values()) / len(scale))
            for method in wid
        ]
        + [f"{scale['GunPoint'][str(w)]['anchored']['runs'][0]['parameters']:,}"]
        for w in (12, 24, 48)
    ],
    [85, 90, 80, 90, 165],
    19,
    9.5,
)
y = caption(
    y + 7,
    "Table 4. Three-task means (%) over ECG200, GunPoint and SyntheticControl. Parameter counts use the binary GunPoint head. Increasing width helped all three variants on average. This narrow sweep does not establish a scaling law.",
)
y = section(y + 11, "5.3    A second bank with a fixed feature budget")
y = para(
    y,
    "We added ten datasets. Two MiniRocket banks used 5,040 and 4,956 features. The first used raw samples. The second used raw samples, differences or residuals from eight blocks. We used the standardized signal as value and tanh of its three-point moving average as key. We scaled features without centering and fit ridge by training-only cross-validation (ten log-spaced penalties, 0.001 to 1,000).",
    10.4,
    14.3,
)
y = table(
    y + 9,
    ["Single raw", "Twin raw", "Difference", "Equal residual", "Cross residual"],
    [[pct(other["mean"][k]) for k in ("original", "twin", "difference", "equal", "cross")]],
    [95, 90, 95, 115, 115],
    20,
    9.6,
)
y = caption(
    y + 7,
    "Table 5. Mean accuracy (%). All five controls have 9,996 features. Equal residuals lost 1.29 points against twin raw (95% interval -3.62 to +0.43). The difference bank shortens the series by one sample. Context subtraction did not reliably improve the specialist pipeline.",
)
y += 15
txt(x0, y + 8, "Equal residual minus twin raw, percentage points per dataset", 9.5, "SansBold", blue)
for j, (key, row) in enumerate(other["tasks"].items()):
    x = x0 + (j // 5) * 260
    yy = y + 22 + (j % 5) * 14
    base = x + 155
    val = 100 * (mean(row["runs"]["equal"]) - mean(row["runs"]["twin"]))
    txt(x, yy, key, 9.1, "Sans", grey)
    w = abs(val) * 6
    if w > 0.0001:
        rect(base - w if val < 0 else base, yy - 7, w, 6, red if val < 0 else teal)
    rect(base, yy - 11, 0.6, 14, grey)
    txt(
        x + 244,
        yy,
        f"{val:+.2f}",
        9.1,
        "SansBold",
        red if val < -0.001 else teal if val > 0.001 else grey,
        "right",
    )
finish(y + 86)

y = start(6, "Runtime", "6    The cost of estimating two contexts")
y = para(
    y,
    "We kept the affine fits and the output projection unchanged. The packed C++ kernel reads values directly from the projection, reuses per-head scratch space, and compiles for head widths 4, 8 or 16. Equal mixing needs one summary per block and no validation energy. The Metal path uses two shaders around a reduction. The GPU uses FP32. C++ accumulates statistics in FP64 and stores the final affine coefficients in FP32.",
)


def layer(d, n):
    return next(item["times"] for item in d["layers"] if item["N"] == n and item["C"] == 24)


def timing(row, key):
    return f"{row[key]['median_us']:.1f}"


y = section(y + 12, "6.1    Layer latency by context length")
systems = ["equal", "cross", "anchored", "conv", "linear", "attention"]
rows = []
for device, bench in [("CPU", cpu), ("Metal", gpu)]:
    for n in (32, 256, 500, 1024, 4096):
        r = layer(bench, n)
        rows.append([device, f"{n:,}"] + [timing(r, k) for k in systems])
y = table(
    y,
    ["Device", "Length", "Equal", "Cross", "Anchor", "Conv", "Linear", "SDPA"],
    rows,
    [58, 54, 64, 64, 66, 62, 66, 76],
    18.4,
    9.5,
    marks=(4, 9),
)
y = caption(
    y + 6,
    "Table 6. Median microseconds, batch 1, width 24, three heads, one M1 Pro. Inputs were already resident on the device. We interleaved 41 measurements after eight warm-ups and synchronized each GPU call. Timings include both projections. These controls use their own implementation paths.",
)
r = layer(cpu, 4096)
y = para(
    y + 12,
    f"At 4,096 positions, packing reduced CPU latency for equal mixing from {timing(r, 'equal_v1')} to {timing(r, 'equal')} microseconds ({r['equal_v1']['median_us'] / r['equal']['median_us']:.2f}x). The comparable depthwise-plus-pointwise control took {timing(r, 'conv')} microseconds. The ranking changes on Metal, where the convolution control is faster. Timing a single request favors low launch overhead.",
    10.5,
    14.5,
)
y = section(y + 12, "6.2    Does this matter for a complete classifier?")
rows = []
for key, bench in [("CPU", cpu), ("Metal", gpu)]:
    for m in bench["models"]:
        rows.append(
            [key, m["dataset"]]
            + [timing(m["times"], k) for k in ("equal", "anchored", "conv", "attention")]
        )
y = table(
    y,
    ["Device", "Dataset", "Equal", "Anchor", "Conv", "SDPA"],
    rows,
    [62, 130, 80, 80, 74, 84],
    18.6,
    9.5,
)
y = caption(
    y + 6,
    "Table 7. Median microseconds for 128 resident samples, seed 137. All test predictions on these two datasets matched the CPU reference for both backends. Measurements exclude loading and host transfer. No x86 host, NVIDIA hardware, training kernel or power measurement was available.",
)
finish(y)

y = start(7, "Interpretation", "7    Evidence and limits")
y = section(y, "7.1    Earlier tasks revisited")
names = ["anchored", "equal", "cross", "conv", "attention", "linear"]
y = table(
    y,
    ["Task", "Anchor", "Equal", "Cross", "Conv", "SDPA", "Linear"],
    [
        [tasks[k]] + [(f"{v[m]['mean']:.3f}" if k == "age" else pct(v[m]["mean"])) for m in names]
        for k, v in legacy.items()
    ],
    [120, 66, 63, 63, 63, 67, 68],
    19.3,
    9.4,
)
y = caption(
    y + 6,
    "Table 8. Five-seed averages for the prior panel. Values are percentages except for mean absolute error in years on AgeDB. The age probe reads compressed, frozen intermediate features. No face detector, enrollment threshold or production model was retrained in this study.",
)
y = para(
    y + 12,
    f"FordA motivated the initial focus on equal mixing. Its five-seed accuracy is {pct(legacy['ford']['equal']['mean'])}% against {pct(panel['exploratory_ford']['mean'])}% for MiniRocket. Reusing these five tasks tests reproducibility only. They did not enter the 15-task primary contrast.",
    10.5,
    14.8,
)
y = section(y + 11, "7.2    Interpretation")
y = para(
    y,
    "The mathematical guarantee is about a penalized proxy on held-out locations inside a single sample. It need not transfer to a different set of locations, let alone to classification labels. Adjacent positions may also share information through the stem. The operator reads the whole sequence and is unsuitable for causal deployment without a redesigned support rule.",
    10.5,
    14.6,
)
y = para(
    y + 7,
    "Our tests support a narrower contribution through a low-cost implementation and a reproducible example of uneven transfer. Fixed splits, short training, small networks and nonrandom dataset selection limit generalization. A future trial should compare fixed-budget methods at several capacities and predefine a practically meaningful equivalence margin.",
    10.5,
    14.6,
)
y = section(y + 13, "References and reproducibility")
refs = [
    (
        "He, Sun & Tang. Guided Image Filtering. ECCV, 2010.",
        "https://people.csail.mit.edu/kaiming/publications/eccv10guidedfilter.pdf",
    ),
    (
        "Wang, Shi & Fox. Test-time regression. arXiv 2501.12352, 2025.",
        "https://arxiv.org/abs/2501.12352",
    ),
    ("Zuo et al. Local Linear Attention. arXiv 2510.01450, 2025.", "https://arxiv.org/abs/2510.01450"),
    (
        "Breiman. Stacked Regressions. Machine Learning 24, 1996.",
        "https://statistics.berkeley.edu/sites/default/files/tech-reports/367.pdf",
    ),
    (
        "Dau et al. The UCR Time Series Archive. arXiv 1810.07758, 2018.",
        "https://arxiv.org/abs/1810.07758",
    ),
    ("Dempster, Schmidt & Webb. MiniRocket. KDD, 2021.", "https://arxiv.org/abs/2012.08791"),
    ("Katharopoulos et al. Transformers are RNNs. ICML, 2020.", "https://arxiv.org/abs/2006.16236"),
    ("Gu & Dao. Mamba. arXiv 2312.00752, 2023.", "https://arxiv.org/abs/2312.00752"),
]
for i, (name, link) in enumerate(refs):
    txt(x0, y + 10, f"[{i + 1}]", 9.4, "SansBold", teal)
    txt(x0 + 23, y + 10, name, 9.4, "Sans", blue)
    txt(x1, y + 10, "Source", 9.1, "SansBold", teal, "right")
    c.linkURL(link, (x0, H - y - 13, x1, H - y + 1), relative=0, thickness=0)
    y += 14.2
y = caption(
    y + 8,
    "The companion repository contains archive hashes, split definitions, code, checks and per-run aggregate metrics under experiments/phase2 and reports/phase2. The AgeDB probe uses local research-only weights. No images or personal templates are distributed.",
)
finish(y)
c.save()
