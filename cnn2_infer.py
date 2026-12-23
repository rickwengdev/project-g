"""The GUI and both validation data sets share one v2 box decoder."""
import cv2
import numpy as np
import torch

from cnn2 import Detector, STRIDES, LEVELS
from cnn2_data import prepare_image
from cnn2_train import PLAN, model_path


def grid():
    rows = []
    for n,s in zip(LEVELS,STRIDES):
        i,j = np.indices((n,n))
        rows.append(np.stack([j+.5,i+.5,np.full_like(j,s)],axis=-1).reshape(-1,3))
    return np.concatenate(rows).astype('f')


GRID = grid()


def decode(row,t,minimum=PLAN['min_score']):
    sx,sy,dx,dy = t
    ix = np.flatnonzero(row[:,0]>=minimum)
    if not len(ix):
        return np.empty((0,5),np.float32)
    score,ox,oy,lw,lh = row[ix].T
    j,i,s = GRID[ix].T
    w,h = 3*s*np.exp(np.clip([lw,lh],-5,5))
    x,y = (j+ox)*s-w/2,(i+oy)*s-h/2
    boxes = np.stack(((x-dx)/sx,(y-dy)/sy,w/sx,h/sy),1)
    keep = np.asarray(cv2.dnn.NMSBoxes(boxes.tolist(),score.tolist(),0.,PLAN['nms']),dtype=int).ravel()
    return np.column_stack((boxes,score))[keep]


class Predictor:
    def __init__(self,arm='full',device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        ck = torch.load(model_path(arm),map_location='cpu',weights_only=True)
        if ck['epoch']!=PLAN['epochs'] or ck['plan']!=PLAN or ck['arm']!=arm:
            raise ValueError('Expected a completed matching v2 run')
        self.net = Detector(arm!='no_fpn')
        self.net.load_state_dict(ck['model'])
        self.net.to(self.device,memory_format=torch.channels_last).eval()

    @torch.inference_mode()
    def batch(self,images):
        x = torch.as_tensor(images,device=self.device).float()/127.5-1
        pred = self.net(x[:,None])
        pred[...,0].sigmoid_()
        result = pred.cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError('Non-finite output')
        return result

    def __call__(self,frame):
        image,t = prepare_image(frame)
        return decode(self.batch(image[None])[0],t,PLAN['score'])


def attach_points(boxes,points):
    """One-to-one IoU matching. Never add or remove a CNN detection."""
    rows = np.zeros((len(boxes),15),np.float32)
    rows[:,:4] = boxes[:,:4]
    rows[:,14] = boxes[:,4]
    if not len(boxes) or not len(points):
        return rows
    low = np.maximum(boxes[:,None,:2],points[:,:2])
    high = np.minimum(boxes[:,None,:2]+boxes[:,None,2:4],points[:,:2]+points[:,2:4])
    inter = np.maximum(high-low,0).prod(2)
    union = boxes[:,2:4].prod(1)[:,None]+points[:,2:4].prod(1)-inter
    overlaps = inter/np.maximum(union,1e-8)
    while overlaps.max()>=.35:
        i,j = np.unravel_index(overlaps.argmax(),overlaps.shape)
        rows[i,4:14] = points[j,4:14]
        overlaps[i,:] = 0
        overlaps[:,j] = 0
    return rows


class Hybrid:
    def __init__(self,cnn,landmarks):
        self.cnn,self.landmarks = cnn,landmarks

    def __call__(self,frame):
        boxes = self.cnn(frame)
        return attach_points(boxes,self.landmarks(frame) if len(boxes) else [])


class Portrait:
    """Presentation-only context padding for tightly cropped face photos."""
    def __init__(self,cnn):
        self.cnn = cnn

    def __call__(self,frame):
        h,w = frame.shape[:2]
        scale = (640/3)/max(w,h)
        a,b = max(1,round(w*scale)),max(1,round(h*scale))
        dx,dy = (640-a)//2,(640-b)//2
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        image = np.full((640,640),114,np.uint8)
        image[dy:dy+b,dx:dx+a] = cv2.resize(gray,(a,b),interpolation=cv2.INTER_AREA)
        return decode(self.cnn.batch(image[None])[0],(a/w,b/h,dx,dy),.4)
