"""Repeatable RTX regression checks. Writes raw metrics only, no document output."""
import json
import time
import numpy as np
import torch
from consensus import Consensus,external,external_frame,metrics,ROOT,OUT
from fast_consensus import FastConsensus
from adaptive_portrait import AdaptivePortrait
from cnn112_portrait import CloseUp,hit
from consensus_eval import cohort,portrait


def speed(model):
    baseline=Consensus(model.model,model.early)
    x=np.load(ROOT/'val.npy',mmap_mode='r')
    trans=[v[1] for v in json.loads((ROOT/'val.json').read_text()).values()]
    sample=np.random.default_rng(721006).choice(len(x),105,replace=False)
    frames=x[sample]
    times={'original':[],'fast':[]}
    for i,k in enumerate(sample):
        frame=frames[i:i+1]
        pair=[('original',baseline),('fast',model)]
        for name,net in pair[::1 if i%2 else -1]:
            torch.cuda.synchronize()
            start=time.perf_counter()
            a=net.batch(frame,[trans[k]])[0]
            a=a[a[:,4]>=.491]
            torch.cuda.synchronize()
            times[name].append((time.perf_counter()-start)*1000)
    return {k:dict(zip(('p50_ms','p95_ms'),np.percentile(v[5:],[50,95]).tolist())) for k,v in times.items()}


def fddb(model):
    x,meta,gt=external(external_frame)
    pred={k:model.batch(x[i:i+1],[t])[0] for k,(i,t,*_) in meta.items()}
    return metrics(pred,gt,meta,.491)


def portraits(model,items):
    prev=CloseUp(model.model,model.early)
    new=AdaptivePortrait(model.model,model.early)
    rows=[]
    for im,g in items:
        a,b=prev(im),new(im)
        rows.append([hit(a,g),hit(b,g),len(a),len(b)])
    a,b,na,nb=np.array(rows,int).T
    return dict(n=len(a),before=int(a.sum()),after=int(b.sum()),gained=int((b>a).sum()),
                lost=int((a>b).sum()),wrong_before=int((na-a).sum()),wrong_after=int((nb-b).sum()))


if __name__=='__main__':
    model=FastConsensus()
    result=dict(device=torch.cuda.get_device_name(),threshold=.491,speed=speed(model))
    print(result,flush=True)
    result['fddb']=fddb(model)
    print(result['fddb'],flush=True)
    _,_,_,c,n,screen=cohort()
    assert screen['manifest']==json.loads((OUT/'independent.json').read_text())['screen']['manifest']
    for k,items in [('native',n),('cropped',c)]:
        result[k]=portraits(model,items)
        print(k,result[k],flush=True)
    (OUT/'runtime.json').write_text(json.dumps(result,indent=2))

    # Reproduce the previous portrait batch size and match the GUI FDDB path.
    baseline=Consensus(model.model,model.early)
    controls={}
    new=AdaptivePortrait(model.model,model.early)
    for name,items in [('native',n),('cropped',c)]:
        before=portrait(baseline,items)['new']
        after=0
        for i in range(0,len(items),24):
            part=items[i:i+24]
            selected=new.batch([im for im,_ in part])
            after+=sum(hit(v,g) for v,(_,g) in zip(selected,part))
        controls[name]=[before,after]
    controls['original_single']=fddb(baseline)
    (OUT/'runtime_control.json').write_text(json.dumps(controls,indent=2))
