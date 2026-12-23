"""Evaluate the classroom build without overwriting upstream research reports."""
import json
from pathlib import Path
import evaluate

OUT = Path(__file__).resolve().parent / "reports" / "course"


def report():
    d = json.loads((OUT / "deep_age.json").read_text())
    h = json.loads((OUT / "heldout.json").read_text())
    history = d["history"]
    best = d["best_epoch"]
    lo = min(r["tune_mae"] for r in history) - .1
    hi = max(r["tune_mae"] for r in history) + .1

    def point(r):
        return 40 + 710*(r["epoch"]-1)/max(len(history)-1, 1), 25 + 132*(hi-r["tune_mae"])/(hi-lo)

    points = " ".join("%.1f,%.1f" % point(r) for r in history)
    x, y = point(history[best-1])
    age = "".join(f'<tr><td>{name}</td><td>{d[k]["mae"]:.2f} 歲</td><td>{d[k]["within_5"]:.1%}</td></tr>'
                  for k, name in [("original","預訓練估齡"),("ridge","Ridge"),("deep","殘差 MLP")])
    labels = {"project_g":"Project G · INT8", "project_g_fp32":"Project G · FP32",
              "raw_mobilefacenet":"MobileFaceNet · INT8 偵測", "raw_mobilefacenet_fp32":"MobileFaceNet · FP32 偵測",
              "yunet_sface":"YuNet + SFace", "yolo_sface":"YOLO + SFace", "yunet_lbph":"YuNet + LBPH"}
    identity = "".join(f'<tr><td>{labels[k]}</td><td>{r["rank1"]:.2%}</td><td>{r["dir"]:.2%}</td><td>{r["fpir"]:.2%}</td></tr>'
                       for k,r in h["identity"].items())
    main = h["identity"]["project_g"]
    html = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Project G｜期末實驗</title>
<style>
body{{margin:0 auto;padding:4vw;max-width:860px;color:#163247;background:#f6f8fa;font:16px/1.7 'Microsoft JhengHei',sans-serif}}
h1,h2{{line-height:1.25}}h2{{margin-top:2em}}b,h2{{color:#006959}}header{{border-top:6px solid #008370;padding-top:20px}}
table{{width:100%;background:white;border-collapse:collapse;font-variant-numeric:tabular-nums}}
th,td{{text-align:right;border-bottom:1px solid #d8e3e8;padding:10px}}td:first-child,th:first-child{{text-align:left}}
th{{background:#153449;color:white}}svg{{width:100%;background:white}}
section{{break-inside:avoid}}@media print{{body{{font-size:12px;padding:0}}}}
</style><header><b>DEEP LEARNING　 /　 PROJECT G</b>
<h1>人臉辨識與外觀年齡估計</h1>
<p>固定預訓練骨幹後，小型神經網路能否改善估齡？在相同的 {d["deep"]["n"]:,} 張測試照片上，殘差 MLP 比 Ridge 的平均絕對誤差低 <b>{d["ridge"]["mae"]-d["deep"]["mae"]:.2f} 歲</b>。</p></header>
<section><h2>01　分組與訓練</h2>
<p>AgeDB 去重後共 16,331 張照片，567 人按身分分組。訓練 341 人、調參 56 人、校準 57 人、測試 113 人。INT8 偵測在 3,287 張測試照片中有 18 張未檢出，估齡比較排除這些照片。</p>
<p>凍結 MobileFaceNet 與估齡骨幹，串接 512 維辨識特徵、256 維估齡特徵與原始年齡預測。以 769 → 128 → 32 → 1 的 MLP 學習年齡殘差。使用 ReLU、Dropout 0.35、AdamW、學習率 0.001、批次 128 與 Smooth L1 損失。硬體為 {d["hardware"]}。</p>
<svg viewBox="0 0 800 201" role="img" aria-label="調參集平均絕對誤差曲線">
<path stroke="#acc3cb" d="M40 25V157H750" fill="none"/><polyline points="{points}" fill="none" stroke="#008370" stroke-width="3"/>
<circle cx="{x}" cy="{y}" r="5" fill="#d66b22"/><g fill="#153449" font-size="14">
<text x="4" y="30">{hi:.1f}</text><text x="4" y="157">{lo:.1f}</text><text x="40" y="183">第 1 輪</text>
<text x="691" y="183">第 {len(history)} 輪</text><text x="{x-80}" y="{y-37}">最佳 {best} 輪 · {history[best-1]["tune_mae"]:.2f} 歲</text>
<text x="300" y="20">調參集 MAE（歲）↓</text></g></svg></section>
<section><h2>02　估齡測試</h2><table><tr><th>方法</th><th>平均絕對誤差 ↓</th><th>誤差 ≤ 5 歲 ↑</th></tr>{age}</table>
<p>MLP 的絕對誤差中位數為 {d["deep"]["median_absolute_error"]:.2f} 歲。校準集得出的區間半徑為 {d["deep"]["radius"]:.2f} 歲，測試覆蓋率為 {d["deep"]["coverage"]:.1%}。個別預測仍可能有較大誤差。</p></section>
<section><h2>03　開放集身分辨識</h2>
<p>兩組測試各登錄 36 人，每人 3 張照片。共 {main["known_probes"]} 次已登錄者查詢與 {main["unknown_probes"]} 次陌生人查詢。各方法以校準集 1% 誤接受率為目標設定門檻。</p>
<table><tr><th>方法</th><th>Rank-1 ↑</th><th>DIR ↑</th><th>FPIR ↓</th></tr>{identity}</table>
<p>Rank-1 衡量正確身分排第一的比例。DIR 另要求通過門檻。FPIR 是陌生人被誤認的比例。MLP 只影響估齡。</p></section>
<h2>04　結論範圍</h2><p>上述為單次固定切分的結果。AgeDB 已在專案中使用過，資料集外的泛化尚待獨立驗證。此處的 INT8 指偵測器量化。模型僅供課程研究，請勿用估齡結果驗證真實年齡。</p>
</html>"""
    (OUT / "index.html").write_text(html, encoding="utf8")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    evaluate.REPORTS = OUT
    evaluate.evaluate(evaluate.DATA / "features_int8.npz")
    report()
