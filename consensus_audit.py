"""Post-hoc FDDB diagnostic on the subset not used for threshold selection."""
import json
import hashlib
import numpy as np
from consensus import OUT,WORK
from cnn_eval import metrics,external
from cnn2_eval import external_frame,predict
from cnn112_eval import LongModel


if __name__=='__main__':
    images,meta,gt=external(external_frame)
    keys=sorted(gt,key=lambda k:hashlib.sha256(k.encode()).hexdigest())[852:]
    gt={k:gt[k] for k in keys}
    meta={k:meta[k] for k in keys}
    with np.load(WORK/'fddb.npz') as cache:
        fused={k:cache[k] for k in keys}
    old=predict(LongModel(),images,meta)
    score=json.loads((OUT/'policy.json').read_text())['threshold']
    results={'single':metrics(old,gt,meta,.5),'fused':metrics(fused,gt,meta,score)}
    (OUT/'fddb_remaining.json').write_text(json.dumps(results,indent=2))
    print(results)
