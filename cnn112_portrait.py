"""Follow-up portrait experiment after the fixed 112-epoch evaluation."""
import json
import itertools
import numpy as np
import cv2
from cnn112_eval import crops, hit, LongModel, Predictor, DEST, novel, decode, external, external_frame, SAVE
from cnn2_train import model_path


def padded(im,size):
    h,w=im.shape[:2]
    s=size/max(h,w)
    a,b=max(1,round(w*s)),max(1,round(h*s))
    x,y=(640-a)//2,(640-b)//2
    image=np.full((640,640),114,np.uint8)
    image[y:y+b,x:x+a]=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(a,b),interpolation=cv2.INTER_AREA)
    return image,(a/w,b/h,x,y)


class CloseUp:
    """Single foreground face; use the 16-epoch prediction only as fallback."""
    def __init__(self,model,old):
        self.model,self.old=model,old

    def batch(self,ims):
        candidates=[[] for _ in ims]
        backup=[]
        for size in (160,256,384,640/3):
            images,ts=zip(*(padded(im,size) for im in ims))
            old=size==640/3
            predictions=(self.old if old else self.model).batch(np.stack(images))
            for n,(raw,t) in enumerate(zip(predictions,ts)):
                boxes=decode(raw,t,.40)
                if old:
                    backup.append(boxes)
                else:
                    candidates[n].extend(boxes)
        out=[]
        for im,boxes,base in zip(ims,candidates,backup):
            h,w=im.shape[:2]
            def plausible(v):
                x,y,a,b,_=v
                return .18*w<=x+a/2<=.82*w and .18*h<=y+b/2<=.82*h and .25<=max(a,b)/max(w,h)<=1.30
            new=[row for row in boxes if plausible(row)]
            prev=[row for row in base if plausible(row)]
            choices=new or prev
            best=sorted(choices,key=lambda row:-row[4])[:1]
            out.append((np.asarray(best,dtype='f').reshape(-1,5),base,bool(prev and not new)))
        return out

    def __call__(self,im):
        return self.batch([im])[0][0]


if __name__=='__main__':
    model=CloseUp(LongModel(),Predictor())
    frames,meta,gt=external(external_frame)
    del frames
    src=crops(gt)
    rows=[]
    while items:=list(itertools.islice(src,32)):
        predictions=model.batch([im for im,_ in items])
        for (_,g),(selected,base,fallback) in zip(items,predictions):
            rows.append((hit(selected,g),hit(base,g),len(selected),fallback,hit(base[:1],g)))
    a,b,n,f,t=np.asarray(rows,dtype=int).T
    result=dict(n=len(a),hits=int(a.sum()),misses=int(len(a)-a.sum()),other_boxes=int(n.sum()-a.sum()),
                recall=float(a.mean()),fallback=int(f.sum()),gained=int((a>b).sum()),lost=int((a<b).sum()),
                old_top1=int(t.sum()),old_any=int(b.sum()),sha256=novel.sha(SAVE),old_sha256=novel.sha(model_path('full')))
    print(result)
    (DEST/'portrait.json').write_text(json.dumps(result,indent=2))
