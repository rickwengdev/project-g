"""Single-subject portrait inference; independent of the general detector."""
import numpy as np
from cnn112_portrait import padded
from cnn2_infer import decode
from consensus import overlap


class AdaptivePortrait:
    def __init__(self,model,early):
        self.model,self.early=model,early

    @staticmethod
    def select(rows,shape):
        h,w=shape[:2]
        boxes=np.concatenate(rows)
        x,y,a,b,s=boxes.T
        # Allow off-centre heads. Scale against the short edge for wide photos.
        cx,cy=(x+a/2)/w,(y+b/2)/h
        keep=((cx>=0)&(cx<=1)&(cy>=0)&(cy<=1)&
              (np.maximum(a,b)>=.20*min(w,h))&(np.maximum(a,b)<=1.35*max(w,h)))
        boxes=boxes[keep]
        if not len(boxes):
            return boxes
        agreement=overlap(boxes,boxes)
        support=(agreement>=.4)*boxes[:,4]
        rank=support.sum(1)*np.sqrt(boxes[:,2]*boxes[:,3])
        best=rank.argmax()
        weights=support[best]**2
        box=np.average(boxes,axis=0,weights=weights)
        box[4]=boxes[weights>0,4].max()
        lo=np.maximum(box[:2],0)
        box[2:4]=np.minimum(box[:2]+box[2:4],(w,h))-lo
        box[:2]=lo
        return box[None]

    def batch(self,ims):
        rows=[[] for _ in ims]
        for net,sizes in ((self.model,(160,256,384,512)),(self.early,(640/3,320))):
            inputs,trans=zip(*(padded(im,size) for size in sizes for im in ims))
            preds=net.batch(np.stack(inputs))
            for i,(raw,t) in enumerate(zip(preds,trans)):
                rows[i%len(ims)].append(decode(raw,t,.40))
        return [self.select(r,im.shape) for r,im in zip(rows,ims)]

    def __call__(self,im):
        return self.batch([im])[0]
