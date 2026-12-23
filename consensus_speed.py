import time
from consensus import *
m=Consensus()
x=np.load(ROOT/'val.npy',mmap_mode='r')
meta=json.loads((ROOT/'val.json').read_text())
sample=np.random.default_rng(721006).choice(len(x),105,replace=False)
trans=[v[1] for v in meta.values()]
frames=x[sample]
from cnn2_infer import decode
out={}
for tag in ['single','combined']:
    lat=[]
    for i,k in enumerate(sample):
        frame=frames[i:i+1]
        torch.cuda.synchronize()
        start=time.perf_counter()
        if tag=='single':
            boxes=decode(m.model.batch(frame)[0],trans[k],.5)
        else:
            a=m.batch(frame,[trans[k]])[0]
            boxes=a[a[:,4]>=.491]
        torch.cuda.synchronize()
        lat.append((time.perf_counter()-start)*1000)
    out[tag]=dict(zip(['p50_ms','p95_ms'],np.percentile(lat[5:],[50,95]).tolist()))
print(out)
(OUT/'latency.json').write_text(json.dumps(dict(device=torch.cuda.get_device_name(),n=100,seed=721006,**out),indent=2))
