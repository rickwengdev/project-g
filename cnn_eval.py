"""Evaluate the fixed final epoch without fitting on either validation corpus."""
import json
import tarfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import cv2
from cnn_data import frame, ROOT, OUT, SIZE
from cnn_train import FaceCNN, PLAN, STEP
from experiments.frontier import wider_ap as wa
from experiments.l4 import novel


def external(preprocess=frame):
    gt = novel.ellipses()
    path = novel.ROOT/'originalPics.tar.gz'
    assert novel.sha(path)==novel.ASSETS[path.name]
    inventory = {}
    with tarfile.open(path,'r|gz') as archive:
        for item in archive:
            name = item.name.removeprefix('originalPics/').removesuffix('.jpg')
            if item.isfile() and name in gt:
                blob = archive.extractfile(item).read()
                if name in inventory and inventory[name]!=blob:
                    raise ValueError(name)
                inventory[name] = blob
    assert set(inventory)==set(gt)
    source = []
    for part in ('train','val'):
        source.extend(json.loads((ROOT/(part+'.json')).read_text()).values())
    known = {r[3] for r in source}
    ph,dh = np.array([r[4:] for r in source],dtype=np.uint64).T
    images,meta,labels = [],{},{}
    with ThreadPoolExecutor(6) as pool:
        keys = sorted(gt)
        for key,(im,t,(_,pix,p,d)) in zip(keys,pool.map(preprocess,map(inventory.get,keys))):
            if pix in known or np.any((np.bitwise_count(ph^p)<=10)&(np.bitwise_count(dh^d)<=12)):
                continue
            known.add(pix)
            meta[key] = len(images),t
            images.append(im)
            labels[key] = np.array([novel.rectangle(row) for row in gt[key]])
    print('FDDB eligible',len(meta))
    return np.stack(images),meta,labels


def decode(row,t):
    sx,sy,dx,dy = t
    i,j = np.where(row[...,0]>=PLAN['threshold'])
    if not len(i):
        return np.empty((0,5))
    score,ox,oy,lw,lh = row[i,j].T
    w,h = 24*np.exp(np.clip([lw,lh],-6,4))
    x,y = (j+.5+ox)*STEP-w/2,(i+.5+oy)*STEP-h/2
    boxes = np.stack(((x-dx)/sx,(y-dy)/sy,w/sx,h/sy),1)
    keep = np.asarray(cv2.dnn.NMSBoxes(boxes.tolist(),score.tolist(),0.,PLAN['nms'])).ravel()
    return np.column_stack((boxes,score))[keep]


@torch.inference_mode()
def detect(net,images,meta):
    out = {}
    keys = list(meta)
    for i in range(0,len(keys),128):
        batch = keys[i:i+128]
        a = torch.tensor(images[[meta[k][0] for k in batch]],device='cuda')
        r = net((a.float()/127.5-1).permute(0,3,1,2))
        r[...,0].sigmoid_()
        assert torch.isfinite(r).all()
        for k,v in zip(batch,r.cpu().numpy()):
            out[k] = decode(v,meta[k][1])
    return out


def metrics(pred,gt,meta,fixed_score=PLAN['fixed_score']):
    assert set(pred)==set(gt)
    total = sum(len(g) for g in gt.values())
    result = dict(images=len(gt),faces=total)
    for iou in PLAN['iou']:
        rows = []
        bins = np.zeros((3,2),dtype=int)
        for k,g in gt.items():
            sx,sy = meta[k][1][:2]
            size = np.minimum(g[:,2]*sx,g[:,3]*sy)
            bucket = np.digitize(size,[10,32])
            bins[:,1] += np.bincount(bucket,minlength=3)
            seen = np.zeros(len(g),bool)
            b = pred[k]
            if not len(b):
                continue
            lo = np.maximum(b[:,None,:2],g[:,:2])
            hi = np.minimum(b[:,None,:2]+b[:,None,2:4],g[:,:2]+g[:,2:4])
            inter = (hi-lo).clip(min=0).prod(2)
            union = b[:,2:4].prod(1)[:,None]+g[:,2:4].prod(1)-inter
            overlap = inter/np.maximum(union,1e-10)
            for score,ov in zip(b[:,4],overlap):
                j = int(ov.argmax()) if len(g) else -1
                hit = j>=0 and ov[j]>=iou and not seen[j]
                if hit:
                    seen[j]=True
                    if score>=fixed_score:
                        bins[bucket[j],0]+=1
                rows.append((score,int(hit)))
        rows.sort(key=lambda row:-row[0])
        scores,hits = np.array(rows or [(0,0)]).T
        tp = hits.cumsum()
        result[f'ap{round(iou*100)}'] = wa.precision_integral(tp/np.arange(1,len(tp)+1),tp/total)
        if iou==.5:
            n = int((scores>=fixed_score).sum())
            found = int(hits[:n].sum())
            result.update(precision=found/max(n,1),recall=found/total,tp=found,fp=n-found,
                          recall_counts_by_short_side_lt10_10to32_ge32=bins.tolist())
    return result


def run():
    ck = torch.load(ROOT/'face.pt',map_location='cpu',weights_only=True)
    assert ck['epoch']==PLAN['epochs'] and ck['plan']==PLAN
    net = FaceCNN()
    net.load_state_dict(ck['model'])
    net.cuda().eval()
    gt = wa.annotations()
    meta = json.loads((ROOT/'val.json').read_text())
    preds = detect(net,np.load(ROOT/'val.npy',mmap_mode='r'),meta)
    r = dict(weights_sha256=novel.sha(ROOT/'face.pt'))
    for iou in PLAN['iou']:
        r[f'wider_ap{round(iou*100)}'] = wa.evaluate(preds,min_iou=iou)
    hard = {k:g[m[:,2]] for k,(g,m) in gt.items()}
    r['wider_hard_pooled'] = metrics(preds,hard,meta)
    print(r)
    images,meta,labels = external()
    r['fddb_pooled'] = metrics(detect(net,images,meta),labels,meta)
    r['excluded_fddb'] = 2845-len(meta)
    print(r['fddb_pooled'])
    (OUT/'eval.json').write_text(json.dumps(r,indent=2,allow_nan=False))


if __name__=='__main__':
    run()
