from pathlib import Path
import json
out = Path(__file__).resolve().parent/'reports/course/cnn'


def render():
    history = json.loads((out/'training.json').read_text())
    r = json.loads((out/'eval.json').read_text())
    assert len(history)==112
    pts = ' '.join(f"{40+i*6},{184-31*a['loss']:.1f}" for i,a in enumerate(history))
    rows = bins = ''
    for k,name in [('wider_hard_pooled','WIDER Hard'),('fddb_pooled','FDDB')]:
        d = r[k]
        rows += f'<tr><td>{name}</td><td>{d["images"]:,}</td><td>{d["faces"]:,}</td>'
        rows += ''.join(f'<td>{d[m]:.2%}</td>' for m in ('ap50','ap75','precision','recall'))+'</tr>'
        bins += f'<tr><td>{name}</td>'
        for a,b in d['recall_counts_by_short_side_lt10_10to32_ge32']:
            bins += f'<td>{a/max(1,b):.1%} ({a}/{b})</td>' if b else '<td>無樣本</td>'
        bins += '</tr>'
    official = ''.join(f'<tr><td>{key.title()}</td><td>{v:.2%}</td><td>{r["wider_ap75"][key]:.2%}</td></tr>'
                       for key,v in r['wider_ap50'].items())
    html = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Project G｜CNN 跨域評估</title>
<style>body{{max-width:900px;margin:auto;padding:4%;font:16px/1.75 'Microsoft JhengHei',sans-serif;color:#143248;background:#f6f8fa}}
h2,b{{color:#006959}}table,svg{{background:white;width:100%;border-collapse:collapse}}td,th{{padding:10px;text-align:right;border-bottom:1px solid #dde5eb}}td:first-child,th:first-child{{text-align:left}}th{{background:#153449;color:white}}div{{overflow:auto}}</style>
<b>PROJECT G　 /　 CNN　 /　 RTX 4080</b><h1>從零訓練的人臉偵測器能否跨資料集使用？</h1>
<p>只使用 WIDER FACE 訓練標註，未載入預訓練權重。保留最後一輪的移動平均權重，在來源與外部資料使用相同設定。此實驗只測人臉框，不包含身分比對與估齡。</p>
<h2>01　跨資料集結果</h2><div><table><tr><th>資料</th><th>影像</th><th>人臉</th><th>AP50</th><th>AP75</th><th>精確率</th><th>召回率</th></tr>{rows}</table></div>
<p>使用連續座標及矩形框，按分數排序、每張圖的每個真值框只能命中一次。AP 採精確率包絡積分。保留分數 ≥ 0.05 的候選，NMS 0.4。精確率及召回率採分數 ≥ 0.5、IoU ≥ 0.5。FDDB 十折的橢圓轉成軸對齊外接框，與 WIDER 篩查重疊後共排除 {r["excluded_fddb"]} 張。非官方 FDDB 分數。</p>
<h2>02　依輸入影像中人臉框短邊分組</h2><div><table><tr><th>召回率</th><th>小於 10 px</th><th>10 至不足 32 px</th><th>至少 32 px</th></tr>{bins}</table></div>
<p>各組括號為命中數與標註數。兩套資料的人臉尺寸及標註規則不同，整體 AP 差距不能單獨解釋為模型的泛化增減。FDDB 曾用於其他研究，這是本模型的跨資料集評估。</p>
<h2>03　訓練紀錄</h2><p>12,362 張訓練影像，另留 192 張未用於更新。224 × 224 輸入，568,605 參數。批次 256，AdamW，OneCycle 峰值 0.003。共 112 輪，訓練步驟累計 {sum(a['seconds'] for a in history):.1f} 秒。損失由 {history[0]['loss']:.3f} 降至 {history[-1]['loss']:.3f}。</p>
<svg viewBox="0 0 740 220"><path stroke="#9bafbf" fill="none" d="M40 29V184H710"/><polyline stroke="#008370" stroke-width="3" fill="none" points="{pts}"/><g fill="#153449" font-size="14"><text x="12" y="34">5</text><text x="12" y="186">0</text><text x="40" y="208">第 1 輪</text><text x="632" y="208">第 112 輪</text><text x="270" y="36">訓練損失（分類與框迴歸）</text></g></svg>
<h2>04　WIDER 公開驗證分級</h2><table><tr><th>難度</th><th>AP50</th><th>AP75</th></tr>{official}</table>
<p>此表使用原專案的 WIDER 難度遮罩、含端點像素座標與 1,000 個門檻，與第一表的統一計分不同。</p></html>"""
    (out/'index.html').write_text(html,encoding='utf8')


if __name__=='__main__':
    render()
