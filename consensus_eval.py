"""One-shot external audit and paired comparison at a frozen operating point."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile
import tarfile
import json
import hashlib
import numpy as np
import cv2
import torch
from cnn112_eval import LongModel, hit
from cnn112_portrait import CloseUp
from cnn2_data import ROOT,V1,prepare_image
from cnn2_eval import predict,external_frame
from cnn_eval import novel,wa,metrics
from experiments.selective.cohorts.near import fingerprint,hashes
from consensus import CONFIG,Consensus,OUT,run

DATA=ROOT.parents[1]/'transfer'
SHA={'val.zip':'4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05',
     'whole.json':'f8272e9c12f3a42457033ebc75da1167546edf1be5e2ffaf586d6ee97541ff6e'}
POLICY=dict(config=CONFIG,threshold=.491,files=SHA,
    cohort='All COCO WholeBody val2017 images with face_valid; invalid faces not negatives',
    crops='Largest contained box, short side >=60 px, square crop side 1.65 times long side',
    native='Single valid face fully contained, short side >=25% of shorter image dimension and >=60 px',
    portrait='Frozen CloseUp(.40) vs 16-epoch portrait(.40) and 112-epoch standard(.50)',
    control='Single 112 epoch at .50 with original preprocessing and NMS',
    overlap='Exact decoded pixels or pHash<=10 AND dHash<=12 vs WIDER train+val, FDDB, AgeDB and accepted COCO images')


def fp(raw):
    pix,_,thumb=fingerprint(raw)
    return pix,*hashes(thumb)


def history():
    seen=set()
    sig=[]
    for part in ('train','val'):
        for row in json.loads((V1/(part+'.json')).read_text()).values():
            seen.add(row[3])
            sig.append(row[4:])
    valid=set(novel.ellipses())
    for path in [novel.ROOT/'originalPics.tar.gz',V1.parent/'agedb.tar.gz']:
        with tarfile.open(path,'r|gz') as z, ThreadPoolExecutor(6) as pool:
            queue=[]
            for item in z:
                if path.name=='originalPics.tar.gz' and item.name.removeprefix('originalPics/').removesuffix('.jpg') not in valid:
                    continue
                if item.name.split('/')[-1].startswith('._'):
                    continue
                if item.isfile() and item.name.lower().endswith(('.jpg','.jpeg')):
                    queue.append(pool.submit(fp,z.extractfile(item).read()))
                if len(queue)>=96:
                    for f in queue:
                        pix,p,d=f.result()
                        seen.add(pix)
                        sig.append((p,d))
                    queue=[]
            for f in queue:
                pix,p,d=f.result()
                seen.add(pix)
                sig.append((p,d))
    return seen,np.asarray(sig,dtype=np.uint64)


def cohort():
    for name,sha in SHA.items():
        if novel.sha(DATA/name)!=sha:
            raise ValueError(name)
    seen,sig=history()
    print('screening against',len(sig),flush=True)
    source=json.loads((DATA/'whole.json').read_text())
    boxes=defaultdict(list)
    for a in source['annotations']:
        if a['face_valid']:
            boxes[a['image_id']].append(a['face_box'])
    byid={r['id']:r['file_name'] for r in source['images']}
    assert len(boxes)==1169 and sum(map(len,boxes.values()))==2013
    extra=np.zeros((len(boxes),2),dtype=np.uint64)
    count=dict(candidates=len(boxes),exact=0,near=0)
    ims,meta,gt=[],{},{}
    close,native=[],[]
    with ZipFile(DATA/'val.zip') as archive:
        for key in sorted(boxes):
            raw=archive.read('val2017/'+byid[key])
            im,t,(sha,pix,p,d)=external_frame(raw)
            if pix in seen:
                count['exact']+=1
                continue
            if any(np.any((np.bitwise_count(arr[:,0]^p)<=10)&(np.bitwise_count(arr[:,1]^d)<=12))
                   for arr in [sig,extra[:len(ims)]]):
                count['near']+=1
                continue
            extra[len(ims)]=(p,d)
            seen.add(pix)
            meta[key]=(len(ims),t)
            ims.append(im)
            gt[key]=np.array(boxes[key],float)
            x,y,w,h=max(gt[key],key=lambda a:a[2]*a[3])
            if min(w,h)<60 or min(x,y)<0:
                continue
            frame=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            H,W=frame.shape[:2]
            if x+w>W or y+h>H:
                continue
            if len(gt[key])==1 and min(w,h)>=.25*min(W,H):
                native.append((frame,gt[key][0]))
            side=round(max(w,h)*1.65)
            l,u=round(x+w/2-side/2),round(y+h/2-side/2)
            a,b=max(0,l),max(0,u)
            patch=frame[b:u+side,a:l+side]
            crop=np.full((side,side,3),114,np.uint8)
            crop[b-u:b-u+len(patch),a-l:a-l+patch.shape[1]]=patch
            close.append((crop,np.asarray([x-l,y-u,w,h])))
    count['manifest']=hashlib.sha256(json.dumps(sorted(meta)).encode()).hexdigest()
    print('retained',len(gt),'crop',len(close),'native',len(native),count,flush=True)
    return np.stack(ims),meta,gt,close,native,count


def portrait(model,samples):
    out=[]
    close=CloseUp(model.model,model.early)
    for i in range(0,len(samples),24):
        items=samples[i:i+24]
        ims=[im for im,g in items]
        res=close.batch(ims)
        standard=[prepare_image(im) for im in ims]
        raw=model.model.batch(np.stack([v[0] for v in standard]))
        from cnn2_infer import decode
        for (chosen,old,used),(im,g),v,(_,t) in zip(res,items,raw,standard):
            simple=decode(v,t,.5)
            out.append([hit(simple,g),hit(old,g),hit(chosen,g),len(chosen),used])
    if not out:return {'n':0}
    ref,old,new,emitted,fallback=np.asarray(out,int).T
    return dict(n=len(out),standard=int(ref.sum()),old=int(old.sum()),new=int(new.sum()),
                misses=int(len(new)-new.sum()),wrong=int(emitted.sum()-new.sum()),
                gained=int((new>old).sum()),lost=int((old>new).sum()),fallback=int(fallback.sum()))


def validate():
    policy=json.loads((OUT/'policy.json').read_text())
    assert policy['config']==CONFIG and policy['threshold']==POLICY['threshold']
    path=OUT/'frozen.json'
    if path.exists() and json.loads(path.read_text())!=POLICY:
        raise RuntimeError('Policy mismatch')
    path.write_text(json.dumps(POLICY,indent=2))
    print(torch.cuda.get_device_name(),flush=True)
    model=Consensus()
    images,meta,gt,crops,natural,count=cohort()
    result={'screen':count}
    for name,boxes,th in [('baseline',predict(model.model,images,meta),.5),
                          ('consensus',run(model,images,meta),policy['threshold'])]:
        result[name]=metrics(boxes,gt,meta,th)
        print(name,result[name],flush=True)
    result['cropped']=portrait(model,crops)
    result['native']=portrait(model,natural)
    print(result['cropped'],result['native'],flush=True)
    (OUT/'independent.json').write_text(json.dumps(result,indent=2))
    del images
    val=np.load(ROOT/'val.npy',mmap_mode='r')
    meta=json.loads((ROOT/'val.json').read_text())
    hard={k:g[m[:,2]] for k,(g,m) in wa.annotations().items()}
    pred=run(model,val,meta)
    r=metrics(pred,hard,meta,policy['threshold'])
    r['graded50']=wa.evaluate(pred,min_iou=.5)
    r['graded75']=wa.evaluate(pred,min_iou=.75)
    print(r)
    (OUT/'wider.json').write_text(json.dumps(r,indent=2))


if __name__=='__main__':
    validate()
