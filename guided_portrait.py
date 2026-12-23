from verified_portrait import VerifiedPortrait
import numpy as np


class GuidedPortrait:
    """Choose a prominent large face, falling back to padded views on tight crops."""
    def __init__(self,detector):
        self.detector=detector
        self.fallback=VerifiedPortrait(detector.model,detector.early)

    def __call__(self,im):
        h,w=im.shape[:2]
        boxes=self.detector.detect(im,.491)
        size=np.minimum(boxes[:,2],boxes[:,3])
        likely=boxes[size>=.20*min(h,w)]
        if len(likely):
            x,y,a,b,s=likely.T
            rank=s*np.sqrt(a*b)
            # Nearly tied candidates require a second opinion across scales.
            if (rank>=.80*rank.max()).sum()>1:
                checked=self.fallback(im)
                if len(checked):
                    return checked
            best=likely[rank.argmax()].copy()
            lo=np.maximum(best[:2],0)
            best[2:4]=np.minimum(best[:2]+best[2:4],(w,h))-lo
            best[:2]=lo
            return best[None]
        return self.fallback(im)
