"""Held-out 300-W HELEN/LFPW. One annotated target per record, not exhaustive faces."""
import hashlib
import json
from zipfile import ZipFile
from pathlib import Path
import numpy as np
import cv2
import torch
from scipy.io import loadmat
from consensus_eval import DATA,fp,novel
from validate_300w import SOURCES,references
from consensus import CONFIG,OUT,overlap
from fast_consensus import FastConsensus
from verified_controls import compare,stats
from stable_portrait import StablePortrait

def freeze():
    plan=dict(weights=CONFIG,urls=SOURCES,sha={k:novel.sha(DATA/k) for k in SOURCES},
              scripts={k:novel.sha(Path(k)) for k in ('stable_portrait.py','verified_portrait.py','adaptive_portrait.py','fast_consensus.py','consensus.py')},
              threshold=.491,portrait=.4,splits=['testset retrospective','ranks 201-500 per trainset by SHA256 of filename; previous 200 and official test excluded'],
              natural='single annotated target fully contained with short side >=60px and >=25% of shorter edge',
              general='best IoU with designated target at fixed threshold, all images; no penalty for other detections',
              dedup='WIDER train+val, AgeDB, FDDB, COCO val2017 and accepted images, identical pixels or phash<=10 and dhash<=12')
    path=OUT/'stable_policy.json'
    if path.exists() and json.loads(path.read_text())!=plan:
        raise ValueError('Changed protocol')
    path.write_text(json.dumps(plan,indent=2))



def evaluate():
    freeze()
    seen,sig=references()
    print('reference images',len(sig),flush=True)
    accepted=[]
    records={}
    model=FastConsensus()
    candidate=StablePortrait(model.model,model.early)
    with ZipFile(DATA/'300w.zip') as z,ZipFile(DATA/'300boxes.zip') as b:
        # Screen both domains against earlier LFPW controls before processing HELEN.
        with b.open('Bounding Boxes/bounding_boxes_lfpw_trainset.mat') as mat:
            prior=loadmat(mat,simplify_cells=True)['bounding_boxes']
        for r in sorted(prior,key=lambda r:hashlib.sha256(r['imgName'].encode()).digest())[:200]:
            pix,p,d=fp(z.read('ibug_300W_large_face_landmark_dataset/lfpw/trainset/'+r['imgName']))
            seen.add(pix)
            sig=np.vstack((sig,np.array([p,d],dtype=np.uint64)))
        for part,split,n in [('helen','testset',330),('lfpw','testset',224),('helen','trainset',2000),('lfpw','trainset',811)]:
            with b.open('Bounding Boxes/bounding_boxes_'+part+'_'+split+'.mat') as mat:
                rows=loadmat(mat,simplify_cells=True)['bounding_boxes']
            assert len(rows)==n
            if split=="trainset":
                rows=sorted(rows,key=lambda r:hashlib.sha256(r["imgName"].encode()).digest())[:500]
            count=dict(total=300,exact=0,near=0)
            general=[]
            close=[]
            subset=[]
            for idx,row in enumerate(rows):
                path='ibug_300W_large_face_landmark_dataset/'+part+'/'+split+'/'+row['imgName']
                raw=z.read(path)
                pix,p,d=fp(raw)
                if split=='testset' or idx<200:
                    seen.add(pix)
                    sig=np.vstack((sig,np.array([p,d],dtype=np.uint64)))
                    continue
                if pix in seen:
                    count['exact']+=1
                    continue
                if np.any((np.bitwise_count(sig[:,0]^p)<=10)&(np.bitwise_count(sig[:,1]^d)<=12)):
                    count['near']+=1
                    continue
                sig=np.vstack((sig,np.array([p,d],dtype=np.uint64)))
                seen.add(pix)
                accepted.append(path)
                im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
                h,w=im.shape[:2]
                x,y,r,t=row['bb_ground_truth']
                # MATLAB landmarks are one-based. Check the archive matches the official coordinates.
                pts=np.loadtxt(z.read(path[:-3]+'pts').splitlines()[3:71])
                np.testing.assert_allclose(np.r_[pts.min(0),pts.max(0)],[x,y,r,t],atol=.05)
                g=np.array([x-1,y-1,r-x+1,t-y+1])
                pred=model.detect(im,.491)
                general.append(float(overlap(pred,g[None]).max()) if len(pred) else -1)
                if min(g[2:])>=max(60,.25*min(w,h)) and min(x,y)>=1 and r<=w and t<=h:
                    subset.append(general[-1])
                    close.append((raw,g))
            if split=='testset':
                continue
            def stream():
                for raw,g in close:
                    yield cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION),g
            key=part+"_"+split
            records[key]=dict(screen=count,general=stats(general),general_on_close=stats(subset),natural=compare(model,stream(),candidate))
            print(key,records[key],flush=True)
    out=dict(device=torch.cuda.get_device_name(),manifest=hashlib.sha256(json.dumps(accepted).encode()).hexdigest(),results=records)
    (OUT/'stable_results.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    evaluate()
