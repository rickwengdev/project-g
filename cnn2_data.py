"""Cache original WIDER images at 640 for the independent v2 experiments."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from zipfile import ZipFile

import cv2
import numpy as np

from cnn_data import ROOT as V1, OUT as REPORT, ds, ds_source
from fetch import checked, FILES

ROOT = V1 / 'v2'
OUT = REPORT.parent / 'cnn_v2'
SIZE = 640


def prepare_image(im):
    h,w = im.shape[:2]
    scale = SIZE/max(h,w)
    a,b = max(1,round(w*scale)),max(1,round(h*scale))
    x,y = (SIZE-a)//2,(SIZE-b)//2
    image = np.full((SIZE,SIZE),114,np.uint8)
    gray = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    image[y:y+b,x:x+a] = cv2.resize(gray,(a,b),interpolation=cv2.INTER_AREA)
    return image,(a/w,b/h,x,y)


def decode(raw):
    return prepare_image(cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR))


def labels():
    raw = (V1/'labels.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=ds_source()['label_payload_sha256']:
        raise ValueError('Wrong WIDER split')
    return json.loads(raw)['fit']


def cache(part, archive, keys):
    with ZipFile(archive) as z, ThreadPoolExecutor(8) as pool:
        keys = list(keys)
        tmp = ROOT/(part+'.tmp.npy')
        dest = np.lib.format.open_memmap(tmp,mode='w+',dtype='uint8',shape=(len(keys),SIZE,SIZE))
        meta = {}
        for i in range(0,len(keys),128):
            batch = keys[i:i+128]
            for j,(im,t) in enumerate(pool.map(decode,(z.read(f'WIDER_{part}/images/{k}') for k in batch))):
                dest[i+j] = im
                meta[batch[j]] = [i+j,t]
            if i%2048==0:
                print(part,i,flush=True)
        dest.flush()
        del dest
        tmp.replace(ROOT/(part+'.npy'))
        (ROOT/(part+'.json')).write_text(json.dumps(meta))


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    if not checked(ds.TRAIN,ds.PLAN['train_sha256']) or not checked(ds.VAL,FILES['data/val.zip'][1]):
        raise ValueError('Archive mismatch')
    cache('train',ds.TRAIN,labels())
    cache('val',ds.VAL,json.loads((V1/'val.json').read_text()))
    print('Completed')
