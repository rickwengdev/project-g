from adaptive_portrait import AdaptivePortrait
from verified_portrait import VerifiedPortrait
from consensus import overlap
import numpy as np


class StablePortrait(AdaptivePortrait):
    """Keep corroborated foreground votes and recheck isolated predictions."""
    @staticmethod
    def select(rows,shape):
        box=AdaptivePortrait.select(rows,shape)
        if not len(box):
            return box
        support=sum(bool(len(r) and overlap(box,r).max()>=.4) for r in rows)
        return box if support>=2 else box[:0]

    def batch(self,ims):
        out=super().batch(ims)
        backup=VerifiedPortrait(self.model,self.early)
        for i,box in enumerate(out):
            if not len(box):
                box=out[i]=backup(ims[i])
            # Tighten excess forehead margin in elongated WIDER-style boxes.
            trim=.20*np.maximum(0,box[:,3]-box[:,2])
            box[:,1]+=trim
            box[:,3]-=trim
        return out
