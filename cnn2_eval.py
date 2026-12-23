"""Matched WIDER + FDDB evaluation; no labels used in the CNN or its decoder."""
import json
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from cnn2 import ARMS
from cnn2_data import ROOT, OUT, REPORT, prepare_image
from cnn2_train import PLAN, model_path
from cnn2_infer import Predictor, decode
from cnn_eval import external, metrics, novel, wa
from experiments.selective.cohorts.near import fingerprint, hashes


def external_frame(raw):
    pix,_,thumb = fingerprint(raw)
    ph,dh = hashes(thumb)
    im,transform = prepare_image(cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR))
    return im,transform,(None,pix,int(ph),int(dh))


def predict(model,images,meta):
    out = {}
    names = list(meta)
    with ThreadPoolExecutor(4) as pool:
        for i in range(0,len(names),32):
            keys = names[i:i+32]
            raw = model.batch(images[[meta[k][0] for k in keys]])
            results = pool.map(decode,raw,[meta[k][1] for k in keys])
            out.update(zip(keys,results))
            if i%1024==0:
                print(i,'of',len(names),'mean candidates',round((raw[...,0]>=PLAN['min_score']).sum()/len(keys)),flush=True)
    return out


def evaluate(arms,wait=False):
    if json.loads((OUT/'protocol.json').read_text())!=PLAN:
        raise ValueError('Protocol differs')
    val = np.load(ROOT/'val.npy',mmap_mode='r')
    meta = json.loads((ROOT/'val.json').read_text())
    gt = wa.annotations()
    hard = {k:g[mask[:,2]] for k,(g,mask) in gt.items()}
    assert len(meta)==3226 and set(meta)==set(gt)
    fddb,other,labels = external(external_frame)
    ref = json.loads((REPORT/'eval.json').read_text())['fddb_pooled']
    if len(other)!=ref['images'] or sum(map(len,labels.values()))!=ref['faces']:
        raise ValueError('External split mismatch')
    for arm in arms:
        if wait:
            deadline = time.monotonic()+1200
            while time.monotonic()<deadline:
                try:
                    model = Predictor(arm)
                    break
                except (FileNotFoundError,ValueError):
                    time.sleep(5)
            else:
                raise TimeoutError(arm)
        else:
            model = Predictor(arm)
        result = dict(arm=arm,sha256=novel.sha(model_path(arm)))
        print(arm,'WIDER',flush=True)
        pred = predict(model,val,meta)
        for iou in (.5,.75):
            result[f'wider_ap{int(iou*100)}'] = wa.evaluate(pred,min_iou=iou)
        result['wider_hard_pooled'] = metrics(pred,hard,meta)
        print(arm,result['wider_ap50'],'FDDB',flush=True)
        del pred
        result['fddb_pooled'] = metrics(predict(model,fddb,other),labels,other)
        print(arm,result['fddb_pooled'],flush=True)
        (OUT/(arm+'_eval.json')).write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    import sys
    if sys.argv[1:]==["--watch"]:
        evaluate(ARMS,wait=True)
    else:
        evaluate(sys.argv[1:] or ARMS)
