"""Single-target portrait mode with independent scale confirmation."""
import numpy as np
from adaptive_portrait import AdaptivePortrait
from cnn112_portrait import padded
from cnn2_infer import decode
from consensus import overlap


def confirmed(rows,shape):
    h,w=shape[:2]
    groups=[]
    for r in rows:
        x,y,a,b,_=r.T
        keep=((x+a/2>=0)&(x+a/2<w)&(y+b/2>=0)&(y+b/2<h)&
              (np.maximum(a,b)>=.20*min(w,h))&(np.maximum(a,b)<=1.35*max(w,h)))
        groups.append(r[keep])
    boxes=np.concatenate(groups)
    if not len(boxes):
        return boxes
    # Allow at most one vote from each view, even if two boxes overlap a seed.
    votes=np.zeros((len(boxes),len(boxes)),dtype=np.float32)
    offset=0
    for group in groups:
        if len(group):
            iou=overlap(boxes,group)
            idx=iou.argmax(1)
            ok=np.flatnonzero(iou.max(1)>=.4)
            votes[ok,offset+idx[ok]]=group[idx[ok],4]
            offset+=len(group)
    counts=(votes>0).sum(1)
    rank=np.sum(votes**2,axis=1)
    rank[counts<2]=0
    if not rank.any():
        return boxes[:0]
    support=votes[rank.argmax()]
    box=np.average(boxes,axis=0,weights=support**2)
    box[4]=support.max()
    lo=np.maximum(box[:2],0)
    box[2:4]=np.minimum(box[:2]+box[2:4],(w,h))-lo
    box[:2]=lo
    return box[None]


class VerifiedPortrait(AdaptivePortrait):
    def batch(self,ims):
        return [self.one(im) for im in ims]

    def one(self,im):
        rows=[]
        for net,sizes in ((self.model,(160,256,384,512)),(self.early,(640/3,320))):
            frames,ts=zip(*(padded(im,size) for size in sizes))
            rows.extend(decode(r,t,.40) for r,t in zip(net.batch(np.stack(frames)),ts))
        result=confirmed(rows,im.shape)
        if len(result):
            return result
        # Recheck uncertain portraits at complementary scales and mirrored pose.
        frames,ts=zip(*(padded(im,size) for size in (112,192,288,448)))
        for raw,t in zip(self.model.batch(np.stack(frames)[:,:,::-1].copy()),ts):
            boxes=decode(raw,(1,1,0,0),.4)
            sx,sy,dx,dy=t
            boxes[:,0]=640-boxes[:,0]-boxes[:,2]
            boxes[:,:2]-=(dx,dy)
            boxes[:,:4]/=(sx,sy,sx,sy)
            rows.append(boxes)
        return confirmed(rows,im.shape)
