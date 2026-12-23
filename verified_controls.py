"""Matched single-frame controls for the GUI. No document generation."""
from time import perf_counter
import numpy as np
import torch
import json
from consensus import OUT,overlap
from consensus_eval import cohort
from runtime_check import speed,fddb,FastConsensus
from adaptive_portrait import AdaptivePortrait
from verified_portrait import VerifiedPortrait


def stats(values):
    a=np.asarray(values)
    return dict(n=len(a),hits=int((a>=.5).sum()),wrong=int(((a>=0)&(a<.5)).sum()),
                empty=int((a<0).sum()),mean_iou=float(a.clip(min=0).mean()),
                hits75=int((a>=.75).sum()))


def compare(model,items,candidate=None):
    det=[cls(model.model,model.early) for cls in (AdaptivePortrait,VerifiedPortrait)]
    if candidate is not None:
        det[1]=candidate
    scores=[[],[]]
    times=[[],[]]
    for j,(im,g) in enumerate(items):
        for i in ([0,1] if j%2 else [1,0]):
            torch.cuda.synchronize()
            start=perf_counter()
            b=det[i](im)
            torch.cuda.synchronize()
            times[i].append((perf_counter()-start)*1000)
            scores[i].append(float(overlap(b,g[None]).max()) if len(b) else -1)
    return {k:dict(**stats(a),median_ms=float(np.median(t))) for k,a,t in zip(('before','after'),scores,times)}


if __name__=='__main__':
    m=FastConsensus()
    result=dict(device=torch.cuda.get_device_name(),speed=speed(m),fddb=fddb(m))
    print(result,flush=True)
    _,_,_,c,n,screen=cohort()
    assert screen['manifest']==json.loads((OUT/'independent.json').read_text())['screen']['manifest']
    for key,items in [('natural',n),('crop',c)]:
        result[key]=compare(m,items)
        print(key,result[key],flush=True)
    (OUT/'verified_controls.json').write_text(json.dumps(result,indent=2))
