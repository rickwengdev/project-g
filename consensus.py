"""Consensus of two checkpoints, mirrored views and a smaller field of content."""
import json
import hashlib
import numpy as np
import torch
import cv2
from cnn2_data import prepare_image, ROOT
from cnn2_infer import Predictor,decode
from cnn112_eval import LongModel,DEST,SAVE,monitor
from cnn2_train import model_path
from cnn2_eval import external_frame
from cnn_eval import external,metrics,novel

OUT=DEST.parent/'consensus'
WORK=ROOT/'consensus'
LIMIT=350
CONFIG=dict(views=['112','112 flipped','16','16 flipped','112 half','112 half flipped'],
            base_min=.10,limit=LIMIT,match=.35,nms=.4,seed_nms=.35,
            checkpoint112=novel.sha(SAVE),checkpoint16=novel.sha(model_path('full')))


def overlap(a,b):
    left=np.maximum(a[:,None,:2],b[:,:2])
    right=np.minimum(a[:,None,:2]+a[:,None,2:4],b[:,:2]+b[:,2:4])
    inter=(right-left).clip(min=0).prod(2)
    return inter/(a[:,2:4].prod(1)[:,None]+b[:,2:4].prod(1)-inter+1e-8)


def nms(a,thr):
    if not len(a):
        return a
    ix=cv2.dnn.NMSBoxes(a[:,:4].tolist(),a[:,4].tolist(),0.,thr)
    return a[np.asarray(ix,dtype=int).ravel()]


def fusion(views):
    allboxes=np.concatenate(views)
    if not len(allboxes):
        return allboxes
    seeds=nms(allboxes,.35)[:500]
    scores=np.zeros((len(seeds),6),np.float32)
    coords=np.zeros((len(seeds),6,4),np.float32)
    for j,view in enumerate(views):
        if not len(view):
            continue
        iou=overlap(seeds,view)
        idx=iou.argmax(1)
        valid=iou[np.arange(len(seeds)),idx]>=.35
        scores[:,j]=view[idx,4]*valid
        coords[:,j]=view[idx,:4]
    large=np.clip((seeds[:,2:4].max(1)-25)/40,0,1)
    w=np.ones_like(scores)
    w[:,2:4]=.5+.7*large[:,None]
    w[:,4:]=large[:,None]
    votes=w*scores
    mean=votes.sum(1)/w.sum(1)
    conf=.65*mean+.35*scores.max(1)
    weights=votes*scores
    boxes=(coords*weights[:,:,None]).sum(1)/np.maximum(weights.sum(1,keepdims=True),1e-8)
    out=np.column_stack((boxes,conf))
    return nms(out[conf>=.05],.4)


class Consensus:
    def __init__(self,model=None,early=None):
        self.model=model or LongModel()
        self.early=early or Predictor()

    def batch(self,images,transforms):
        half=np.full_like(images,114)
        for i,im in enumerate(images):
            half[i,160:480,160:480]=cv2.resize(im,(320,320),interpolation=cv2.INTER_AREA)
        return self.combine(self.forward_views(images,half),transforms)

    def forward_views(self,images,half):
        for model,frames in ((self.model,images),(self.early,images),(self.model,half)):
            yield model.batch(frames)
            yield model.batch(frames[:,:,::-1].copy())

    @staticmethod
    def combine(outputs,transforms):
        views=[[] for _ in transforms]
        for index,raw in enumerate(outputs):
            j,flip=divmod(index,2)
            for rows,t,target in zip(raw,transforms,views):
                boxes=decode(rows,(1,1,0,0),.10)[:LIMIT].copy()
                if flip:
                    boxes[:,0]=640-boxes[:,0]-boxes[:,2]
                if j==2:
                    boxes[:,:2]-=160
                    boxes[:,:4]*=2
                sx,sy,dx,dy=t
                boxes[:,:2]-=(dx,dy)
                boxes[:,:4]/=(sx,sy,sx,sy)
                x,y=(boxes[:,:2]+boxes[:,2:4]*.5).T
                target.append(boxes[(x>=0)&(y>=0)&(x*sx<640-2*dx+1)&(y*sy<640-2*dy+1)])
        return [fusion(v) for v in views]

    def detect(self,im,threshold):
        image,t=prepare_image(im)
        boxes=self.batch(image[None],[t])[0]
        return boxes[boxes[:,4]>=threshold]


def run(model,images,meta):
    keys=list(meta)
    result={}
    for i in range(0,len(keys),32):
        batch=keys[i:i+32]
        output=model.batch(images[[meta[k][0] for k in batch]],[meta[k][1] for k in batch])
        result.update(zip(batch,output))
        if i%512==0:print('processed',i,len(keys),flush=True)
    return result


def choose(pred,gt,meta,recall):
    # Maximize precision subject to the baseline recall in the development split.
    scores=np.concatenate([a[:,4] for a in pred.values()])
    lo,hi=0.,1.
    for _ in range(14):
        t=(lo+hi)/2
        r=metrics({k:a[a[:,4]>=t] for k,a in pred.items()},gt,meta,t)
        if r['recall']>=recall:lo=t
        else:hi=t
    return np.floor(lo*1000)/1000


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    model=Consensus()
    print(torch.cuda.get_device_name())
    images,meta,gt=monitor()
    p=run(model,images,meta)
    t=choose(p,gt,meta,.332)
    print('monitor',t,metrics(p,gt,meta,t),flush=True)
    images,meta,gt=external(external_frame)
    p=run(model,images,meta)
    np.savez(WORK/'fddb.npz',**p)
    keys=sorted(gt,key=lambda k:hashlib.sha256(k.encode()).hexdigest())[:852]
    subset=lambda d:{k:d[k] for k in keys}
    f=choose(subset(p),subset(gt),subset(meta),.722)
    score=float(min(t,f))
    plan=dict(config=CONFIG,threshold=score,monitor=t,fddb_dev=f,
              protocol='Min of largest thresholds achieving recall 33.2% on WIDER monitor and 72.2% on 852 hashed FDDB development images. Full FDDB is retrospective.')
    print(plan)
    (OUT/'policy.json').write_text(json.dumps(plan,indent=2))
    r=metrics(p,gt,meta,score)
    print('FDDB',r)
    (OUT/'fddb.json').write_text(json.dumps(r,indent=2))
