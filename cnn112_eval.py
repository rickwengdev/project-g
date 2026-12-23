"""Score calibration uses only the reserved WIDER train monitor partition."""
import hashlib
import json
from zipfile import ZipFile
import tarfile
import cv2
import torch
import numpy as np
from cnn2 import Detector
from cnn112_train import DEST,SAVE,RULE
from cnn2_eval import predict, external_frame
from cnn_eval import external,metrics,novel,wa
from cnn2_infer import Predictor,decode
from cnn2_data import ds,V1,prepare_image,labels


def portrait_input(im):
    h,w=im.shape[:2]
    scale=(640/3)/max(w,h)
    a,b=max(1,round(w*scale)),max(1,round(h*scale))
    x,y=(640-a)//2,(640-b)//2
    image=np.full((640,640),114,np.uint8)
    image[y:y+b,x:x+a]=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(a,b),interpolation=cv2.INTER_AREA)
    return image,(a/w,b/h,x,y)


class LongModel(Predictor):
    def __init__(self,device=None):
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        ck=torch.load(SAVE,map_location='cpu',weights_only=True)
        if ck['epoch']!=112 or not all(ck['rule'].get(k)==v for k,v in RULE.items()):
            raise ValueError('112-epoch checkpoint required')
        self.net=Detector()
        self.net.load_state_dict(ck['model'])
        self.net.to(self.device,memory_format=torch.channels_last).eval()

    def detect(self,im,score,portrait=False):
        image,t=(portrait_input if portrait else prepare_image)(im)
        return decode(self.batch(image[None])[0],t,score)


def monitor():
    gt=json.loads((V1/'labels.json').read_text())['monitor']
    assert len(gt)==192 and not set(gt).intersection(labels())
    images,meta=[],{}
    with ZipFile(ds.TRAIN) as z:
        for k in gt:
            raw=z.read('WIDER_train/images/'+k)
            frame=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            im,t=prepare_image(frame)
            meta[k]=(len(images),t)
            images.append(im)
    return np.stack(images),meta,{k:np.asarray(g,dtype=float).reshape(-1,4) for k,g in gt.items()}


def calibrate(model):
    images,meta,gt=monitor()
    preds=predict(model,images,meta)
    grid=[]
    for v in range(15,81):
        score=v/100
        r=metrics({k:a[a[:,4]>=score] for k,a in preds.items()},gt,meta,score)
        p,b=r['precision'],r['recall']
        grid.append(dict(score=score,precision=p,recall=b,f2=5*p*b/max(4*p+b,1e-12)))
    feasible=[r for r in grid if r['precision']>=.75]
    if not feasible:
        raise ValueError('precision constraint infeasible')
    selected=max(feasible,key=lambda r:(r['f2'],r['recall'],r['precision']))
    print('Selected',selected,flush=True)
    result=dict(sha256=novel.sha(SAVE),selected=selected,grid=grid,faces=sum(map(len,gt.values())))
    (DEST/'calibration.json').write_text(json.dumps(result,indent=2))
    return selected['score']


def crops(gt):
    """Largest fully contained face >=60px per image, square field 1.65 times long side."""
    seen=set()
    with tarfile.open(novel.ROOT/'originalPics.tar.gz','r|gz') as archive:
        for item in archive:
            key=item.name.removeprefix('originalPics/').removesuffix('.jpg')
            if not item.isfile() or key not in gt or key in seen:
                continue
            seen.add(key)
            x,y,w,h=max(gt[key],key=lambda a:a[2]*a[3])
            if min(w,h)<60:
                continue
            raw=archive.extractfile(item).read()
            im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            if x<0 or y<0 or x+w>im.shape[1] or y+h>im.shape[0]:
                continue
            side=round(max(w,h)*1.65)
            left,top=round(x+w/2-side/2),round(y+h/2-side/2)
            crop=np.full((side,side,3),114,np.uint8)
            a,b=max(left,0),max(top,0)
            roi=im[b:top+side,a:left+side]
            crop[b-top:b-top+len(roi),a-left:a-left+roi.shape[1]]=roi
            yield crop,np.array([x-left,y-top,w,h])
    assert seen==set(gt)


def hit(boxes,g):
    if not len(boxes):
        return False
    hi=np.minimum(boxes[:,:2]+boxes[:,2:4],g[:2]+g[2:])
    lo=np.maximum(boxes[:,:2],g[:2])
    inter=(hi-lo).clip(min=0).prod(1)
    iou=inter/(boxes[:,2:4].prod(1)+g[2:].prod()-inter)
    return bool(np.any(iou>=.5))


def close_test(models,score,gt):
    import itertools
    modes=[('old_standard',0,0,.5),('old_portrait',0,1,.4),('new_fixed',1,0,.5),
           ('new_standard',1,0,score),('new_portrait',1,1,score)]
    results={key:[] for key,*_ in modes}
    source=crops(gt)
    while batch:=list(itertools.islice(source,32)):
        for portrait,fn in enumerate([prepare_image,portrait_input]):
            ims,ts=zip(*(fn(f) for f,_ in batch))
            for m,model in enumerate(models):
                preds=model.batch(np.stack(ims))
                for key,idx,mode,th in modes:
                    if idx!=m or mode!=portrait:
                        continue
                    for row,t,(_,g) in zip(preds,ts,batch):
                        boxes=decode(row,t,th)
                        results[key].append((int(hit(boxes,g)),len(boxes)))
    paired={}
    for k,rows in results.items():
        n=len(rows)
        hits,num=np.sum(rows,axis=0).tolist()
        paired[k]=dict(n=n,hits=hits,misses=n-hits,recall=hits/n,other_boxes=num-hits)
    for a,b in [('new_standard','new_portrait'),('old_portrait','new_portrait')]:
        diff=np.array(results[b])[:,0]-np.array(results[a])[:,0]
        paired[a+'_vs_'+b]=dict(gained=int((diff>0).sum()),lost=int((diff<0).sum()))
    return paired


def evaluate():
    model=LongModel()
    score=calibrate(model)
    result=dict(sha256=novel.sha(SAVE),score=score)
    from cnn2_data import ROOT
    meta=json.loads((ROOT/'val.json').read_text())
    gt=wa.annotations()
    hard={k:g[mask[:,2]] for k,(g,mask) in gt.items()}
    pred=predict(model,np.load(ROOT/'val.npy',mmap_mode='r'),meta)
    for iou in (.5,.75):
        result[f'wider_ap{int(iou*100)}']=wa.evaluate(pred,min_iou=iou)
    for suffix,th in [('fixed',.5),('tuned',score)]:
        result['wider_'+suffix]=metrics(pred,hard,meta,th)
    print('WIDER',result,flush=True)
    del pred
    frames,meta,gt=external(external_frame)
    assert len(gt)==2838 and sum(map(len,gt.values()))==5156
    pred=predict(model,frames,meta)
    for suffix,th in [('fixed',.5),('tuned',score)]:
        result['fddb_'+suffix]=metrics(pred,gt,meta,th)
    del frames,pred
    print('FDDB',result['fddb_tuned'],flush=True)
    (DEST/'bench.json').write_text(json.dumps(result,indent=2))
    result['close']=close_test([Predictor(),model],score,gt)
    print('close',result['close'])
    (DEST/'eval.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    evaluate()
