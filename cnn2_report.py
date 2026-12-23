"""Generate an offline comparison from the completed checkpoints and their metrics."""
import hashlib
import json
from cnn2_data import OUT, REPORT, ROOT
from cnn2 import ARMS
from cnn2_train import PLAN

NAMES = dict(full='完整模型',no_fpn='移除 FPN 融合',no_ciou='CIoU 改為 Smooth L1',no_mosaic='移除 Mosaic')


def render():
    def read(path):
        return json.loads(path.read_text(encoding='utf8'))
    full = {}
    data = {}
    logs = {}
    for key in ARMS:
        scores = read(OUT/f'{key}_eval.json')
        assert scores['arm']==key
        assert scores['sha256']==hashlib.sha256((ROOT/f'{key}.pt').read_bytes()).hexdigest()
        data[key] = scores
        logs[key] = read(OUT/f'{key}.json')
        assert len(logs[key])==PLAN['epochs']
    full = data['full']
    old = read(REPORT/'eval.json')
    def ap(d):
        return [d['wider_ap50']['hard'],d['wider_ap75']['hard'],d['fddb_pooled']['ap50'],d['fddb_pooled']['ap75']]
    def row(name,values):
        return f'<tr><td>{name}</td>'+''.join(f'<td>{v:.2%}</td>' for v in values)+'</tr>'
    ablation = ''.join(row(NAMES[k],ap(data[k])) for k in ARMS)
    effects = ''
    for k,name in zip(ARMS[1:],('FPN','CIoU','Mosaic')):
        effects += '<tr><td>'+name+'</td>'+''.join(f'<td>{(v-w)*100:+.2f}</td>' for v,w in zip(ap(full),ap(data[k])))+'</tr>'
    fixed = ''
    for dataset,label in [('wider_hard_pooled','WIDER Hard'),('fddb_pooled','FDDB')]:
        for title,d in [('第一代',old),('第二代',full)]:
            a = d[dataset]
            fixed += row(label+' · '+title,[a[z] for z in ('ap50','ap75','precision','recall')])
    chart = ''
    legend = ''
    ceiling = max(max(v['loss'] for v in history) for history in logs.values())*1.06
    for k,color in zip(ARMS,('#00836c','#c55921','#7450ac','#2466b0')):
        pts = ' '.join(f"{48+45*i},{210-r['loss']*188/ceiling:.1f}" for i,r in enumerate(logs[k]))
        chart += f'<polyline points="{pts}" stroke="{color}" stroke-width="2.6" fill="none"/>'
        legend += f'<span style="color:{color}">● {NAMES[k]}</span> '
    headings = '<tr><th>訓練配置</th><th>Hard AP50</th><th>Hard AP75</th><th>FDDB AP50</th><th>FDDB AP75</th></tr>'
    page = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Project G • 第二代 CNN 消融實驗</title>
<style>
body{{max-width:970px;margin:auto;padding:4%;color:#183649;background:#f5f8fa;font:16px/1.7 'Microsoft JhengHei',sans-serif}}
header{{border-top:6px solid #007d6a;padding-top:18px}}h1,h2{{line-height:1.3}}h2{{margin-top:1.8em}}b,h2{{color:#006c59}}
table,svg{{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}}
th,td{{padding:.75em;text-align:right;white-space:nowrap;border-bottom:1px solid #d7e3e9}}td:first-child,th:first-child{{text-align:left}}th{{color:white;background:#16374c}}div{{overflow:auto}}span{{font-weight:bold;margin-right:12px}}section{{break-inside:avoid}}@media print{{body{{font-size:12px;padding:0}}}}
</style><header><b>PROJECT G　/　DEEP LEARNING　/　RTX 4080</b>
<h1>第二代人臉偵測器的消融實驗</h1>
<p>640 × 640 灰階輸入，499,615 個可訓練參數。四組採相同的 12,362 張 WIDER 訓練影像、種子、初始化、批次 96 和 16 輪預算，固定最後一輪 EMA。主指標為 WIDER Hard AP50。每組只跑一個種子，差距沒有經過顯著性檢定。</p></header>
<section><h2>01　分別移除一項設計</h2>
<div><table>{headings}{ablation}</table></div>
<p>Hard 採 WIDER 公開驗證分級計分。FDDB 使用 2,838 張影像、5,156 個橢圓外接矩形，沿用第一代的去重規則。這是已使用過的外部資料，並非官方 FDDB 評分或未開封盲測。</p>
<h2>02　加入各模組的差異（百分點）</h2>
<div><table>{headings.replace('訓練配置','加入模組')}{effects}</table></div>
<p>每格為完整模型減去對應消融組，正值表示加入該模組後指標提高。移除 FPN 時仍保留三個預測頭，只取消由深到淺的特徵相加。Mosaic 組前 13 輪將每批約四分之一的輸入拼成四格，因此接觸的照片次數較多。</p></section>
<section><h2>03　跨代比較</h2>
<div><table><tr><th>統一矩形框計分</th><th>AP50</th><th>AP75</th><th>精確率</th><th>召回率</th></tr>{fixed}</table></div>
<p>本表兩套資料都用連續座標的矩形框積分，與第一表的 WIDER 分級計分不同。候選分數至少 0.05，NMS 0.4。精確率與召回率採分數 0.5、IoU 0.5。第一代使用 224 彩色輸入、112 輪及不同的骨幹，跨代差異無法歸因於解析度本身。</p></section>
<section><h2>04　訓練損失</h2><p>{legend}</p>
<svg viewBox="0 0 765 246" role="img" aria-label="四個配置的逐輪訓練損失"><path d="M48 22V210H726" stroke="#91a8b4" fill="none"/>{chart}
<g fill="#153449" font-size="14"><text x="4" y="27">{ceiling:.2f}</text><text x="20" y="214">0</text><text x="48" y="235">第 1 輪</text><text x="659" y="235">第 16 輪</text></g></svg>
<p>使用 AdamW 和 OneCycle 排程，峰值學習率 0.003。CIoU 與 Smooth L1 損失的尺度不同，請依 AP 比較表現。四組訓練步驟累計 {sum(r['seconds'] for log in logs.values() for r in log)/60:.1f} 分鐘。</p></section>
<p>以上均為模型原圖模式。展示介面的近照留白、識別及估齡不列入本表。</p></html>"""
    (OUT/'index.html').write_text(page,encoding='utf8')


if __name__=='__main__':
    render()
