"""Pinned WIDER training set and an untouched-by-fitting validation split."""
import hashlib
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

import numpy as np

from engine import DATA
from experiments.frontier.wider_ap import annotations

HERE=Path(__file__).resolve().parent
LOCAL=DATA/'single'
OUT=HERE.parents[1]/'reports/single'
PLAN=json.loads((HERE/'protocol.json').read_text())
TRAIN=LOCAL/'train.zip'
VAL=DATA/'val.zip'
NAME={'fit':'WIDER_train','dev':'WIDER_train','val':'WIDER_val'}


def labels():
    with ZipFile(DATA/'split.zip') as f:
        lines=iter(f.read('wider_face_split/wider_face_train_bbx_gt.txt').decode().splitlines())
    gt={}
    for name in lines:
        if not name.endswith('.jpg'):raise ValueError('bad annotations')
        n=int(next(lines))
        items=[list(map(int,next(lines).split())) for _ in range(max(1,n))]
        gt[name]=np.asarray(items[:n],np.float32).reshape(-1,10)[:,[0,1,2,3,7]]
    if len(gt)!=12880:raise ValueError('missing train images')
    return gt


def names(part):
    return json.loads((LOCAL/'splits.json').read_text())[part]


def prepare():
    LOCAL.mkdir(exist_ok=True,parents=True,mode=0o700)
    OUT.mkdir(exist_ok=True,parents=True)
    if not TRAIN.exists():
        tmp=TRAIN.with_suffix('.partial')
        subprocess.run(['curl','--retry','2','--max-time','420','-fsSL',PLAN['train_url'],'-o',str(tmp)],check=True)
        tmp.replace(TRAIN)
    with TRAIN.open('rb') as src:
        if hashlib.file_digest(src,'sha256').hexdigest()!=PLAN['train_sha256']:
            raise ValueError('WIDER train download mismatch')
    val=list(annotations())
    gt=labels()
    with ZipFile(VAL) as z:
        vhash={hashlib.sha256(z.read('WIDER_val/images/'+n)).digest() for n in val}
    seen=set()
    candidates=[]
    dups=0
    with ZipFile(TRAIN) as z:
        for n in sorted(gt):
            key=hashlib.sha256(z.read('WIDER_train/images/'+n)).digest()
            if key in vhash:dups+=1
            elif key not in seen:
                candidates.append(n)
                seen.add(key)
    perm=np.random.default_rng(PLAN['seed']).permutation(candidates).tolist()
    a,b=PLAN['fit_images'],PLAN['dev_images']
    splits={'fit':perm[:a],'dev':perm[a:a+b],'val':val}
    if len(set(sum(splits.values(),[])))!=a+b+len(val):raise ValueError('split leakage')
    report={'train_count':len(gt),'duplicates_vs_validation':dups,'eligible_train':len(perm)}
    for part,items in splits.items():
        report[part]={'count':len(items),'sha256':hashlib.sha256('\n'.join(items).encode()).hexdigest()}
    (LOCAL/'splits.json').write_text(json.dumps(splits))
    (OUT/'splits.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':prepare()
