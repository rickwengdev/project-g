"""Rebuild the original scratch fit split from public WIDER files alone."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile
import cv2
import numpy as np
from experiments.single import dataset as ds
from experiments.selective.cohorts.near import hashes
from fetch import FILES, checked
from engine import DATA, REPORTS

ROOT = DATA / "course_cnn"
OUT = REPORTS / "course" / "cnn"
SIZE = 224


def frame(raw):
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    h, w = im.shape[:2]
    thumb = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (32,32), interpolation=cv2.INTER_AREA)
    ph, dh = hashes(thumb)
    scale = SIZE / max(h,w)
    a, b = max(1,round(w*scale)), max(1,round(h*scale))
    x, y = (SIZE-a)//2, (SIZE-b)//2
    small = np.full((SIZE,SIZE,3),114,np.uint8)
    small[y:y+b,x:x+a] = cv2.resize(im,(a,b),interpolation=cv2.INTER_AREA)
    return small, (a/w,b/h,x,y), (hashlib.sha256(raw).hexdigest(),hashlib.sha256(im).hexdigest(),int(ph),int(dh))


def cache(part, archive):
    with ZipFile(archive) as z, ThreadPoolExecutor(8) as pool:
        prefix = 'WIDER_'+part+'/images/'
        keys = sorted(k[len(prefix):] for k in z.namelist() if k.startswith(prefix) and k.endswith('.jpg'))
        dest = np.lib.format.open_memmap(ROOT/(part+'.npy'),mode='w+',dtype='uint8',shape=(len(keys),SIZE,SIZE,3))
        meta = {}
        for i in range(0,len(keys),128):
            batch = keys[i:i+128]
            for j,(im,t,f) in enumerate(pool.map(frame,(z.read(prefix+k) for k in batch))):
                dest[i+j] = im
                meta[batch[j]] = [i+j,t,*f]
            if i%2048==0: print(part,i,flush=True)
        dest.flush()
        (ROOT/(part+'.json')).write_text(json.dumps(meta))
        return meta


def prepare():
    ROOT.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    for path,sha in [(ds.TRAIN,ds.PLAN['train_sha256']),(ds.VAL,FILES['data/val.zip'][1]),(DATA/'split.zip',FILES['data/split.zip'][1])]:
        if not checked(path,sha):
            raise ValueError(path)
    val = cache('val',ds.VAL)
    train = cache('train',ds.TRAIN)
    seen = {r[2] for r in val.values()}
    candidates = []
    for k,r in train.items():
        if r[2] not in seen:
            seen.add(r[2])
            candidates.append(k)
    perm = np.random.default_rng(ds.PLAN['seed']).permutation(candidates).tolist()
    calib = set(perm[:320])
    dev = set(perm[4096:4096+192])
    seen = {r[3] for r in val.values()}
    ph,dh = np.asarray([r[4:] for r in val.values()],dtype=np.uint64).T
    groups = dict(fit={}, monitor={})
    gt = ds.labels()
    for k,(_,_,_,pix,p,d) in train.items():
        if pix in seen or np.any((np.bitwise_count(ph^p)<=10)&(np.bitwise_count(dh^d)<=12)):
            continue
        seen.add(pix)
        if k in calib:
            continue
        a = gt[k]
        groups['monitor' if k in dev else 'fit'][k] = a[(a[:,4]==0)&(a[:,2]>0)&(a[:,3]>0),:4].astype(int).tolist()
    payload = json.dumps(groups,separators=(',',':')).encode()
    sha = hashlib.sha256(payload).hexdigest()
    print(sha, len(groups['fit']),len(groups['monitor']))
    if sha != ds_source()['label_payload_sha256']:
        raise ValueError('split mismatch')
    (ROOT/'labels.json').write_bytes(payload)


def ds_source():
    return json.loads((REPORTS/'selective/scratch/source.json').read_text())


if __name__ == '__main__':
    prepare()
