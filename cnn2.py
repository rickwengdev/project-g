"""640px, grayscale, randomly initialized three-level face detector."""
import json
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from cnn_train import conv, Block
from cnn2_data import ROOT, SIZE, labels

STRIDES = (8,16,32)
LEVELS = (80,40,20)
OFFSETS = (0,6400,8000)
ARMS = ('full','no_fpn','no_ciou','no_mosaic')


class Detector(nn.Module):
    def __init__(self, fpn=True):
        super().__init__()
        self.fpn = fpn
        self.c3 = nn.Sequential(nn.Conv2d(1,32,4,4,bias=False),nn.BatchNorm2d(32),
                                nn.SiLU(),conv(32,48,2),Block(48))
        self.c4 = nn.Sequential(conv(48,80,2),Block(80),Block(80))
        self.c5 = nn.Sequential(conv(80,128,2),Block(128),Block(128))
        self.lateral = nn.ModuleList(conv(c,48,k=1) for c in (48,80,128))
        self.heads = nn.ModuleList(nn.Sequential(conv(48,48),conv(48,32),nn.Conv2d(32,5,1))
                                   for _ in STRIDES)
        for head in self.heads:
            nn.init.constant_(head[-1].bias[0],-4.)

    def forward(self,x):
        a = self.c3(x)
        b = self.c4(a)
        c = self.c5(b)
        p = [layer(v) for layer,v in zip(self.lateral,(a,b,c))]
        if self.fpn:
            for i in (1,0):
                p[i] = p[i]+F.interpolate(p[i+1],scale_factor=2,mode='nearest')
        return torch.cat([h(v).flatten(2).transpose(1,2) for h,v in zip(self.heads,p)],1).float()


def encode(boxes,transform,div=1):
    sx,sy,dx,dy = transform
    cells = {}
    for x,y,w,h in sorted(boxes,key=lambda b:b[2]*b[3]):
        cx,cy = ((x+w/2)*sx+dx)/div,((y+h/2)*sy+dy)/div
        w,h = w*sx/div,h*sy/div
        if min(w,h)<5 or not (0<=cx<SIZE/div and 0<=cy<SIZE/div):
            continue
        level = 0 if max(w,h)<40 else 1 if max(w,h)<96 else 2
        s,n = STRIDES[level],LEVELS[level]
        i,j = int(cy/s),int(cx/s)
        idx = OFFSETS[level]+i*n+j
        # Store the grid side to relocate each quarter and mirror the x index.
        cells[idx] = (idx,n,j,cx/s-j-.5,cy/s-i-.5,math.log(w/(3*s)),math.log(h/(3*s)))
    return list(cells.values())


def pack(rows):
    a = np.zeros((len(rows),max(map(len,rows)),7),np.float32)
    for i,row in enumerate(rows):
        if row:
            a[i,:len(row)] = row
    return torch.tensor(a,device='cuda')


def inputs():
    meta = json.loads((ROOT/'train.json').read_text())
    fit = labels()
    assert list(meta)==list(fit) and len(fit)==12362
    targets = []
    for div in (1,2):
        rows = [encode(v,meta[k][1],div) for k,v in fit.items()]
        print('divisor, positives, max',div,sum(map(len,rows)),max(map(len,rows)),flush=True)
        targets.append(pack(rows))
    cache = np.load(ROOT/'train.npy',mmap_mode='c')
    x = torch.from_numpy(cache).cuda()
    small = torch.empty((len(x),320,320),device='cuda',dtype=torch.uint8)
    for j in range(0,len(x),128):
        small[j:j+128] = F.avg_pool2d(x[j:j+128,None].float(),2)[:,0].round().byte()
    return x,small,*targets


def tiles(images):
    # Four 320px letterboxes in row-major order.
    b,_,h,w = images.shape
    return images.reshape(b,2,2,h,w).transpose(2,3).reshape(b,2*h,2*w)


def relocate(q):
    idx,n,j = q[...,:3].unbind(-1)
    for k in (1,2,3):
        shift = (k%2)*n[:,k]/2
        idx[:,k] += (k//2)*n[:,k].square()/2 + shift
        j[:,k] += shift
    return q.flatten(1,2)


def augment(data,ix,mosaic,gen):
    x,small,large,quarter = data
    count = len(ix)//4 if mosaic else 0
    im = x[ix]
    t = large[ix]
    if count:
        partners = torch.randint(len(x),(count,3),device=x.device,generator=gen)
        groups = torch.cat([ix[:count,None],partners],1)
        im[:count] = tiles(small[groups])
        q = relocate(quarter[groups])
        if q.size(1)>t.size(1):
            t = F.pad(t,(0,0,0,q.size(1)-t.size(1)))
        t[:count] = 0
        t[:count,:q.size(1)] = q
    flip = torch.rand(len(ix),1,1,device=x.device)<.5
    im = torch.where(flip,im.flip(2),im).float()/127.5-1
    im = im*(.75+.5*torch.rand_like(im[:,:1,:1]))+.3*torch.rand_like(im[:,:1,:1])-.15
    idx,n,j = t[...,:3].unbind(-1)
    t[...,0] = torch.where(flip[...,0] & (n>0),idx+n-1-2*j,idx)
    t[...,3] *= 1-2*flip[...,0].float()
    return im[:,None],t


def ciou(pred,target):
    # Both centers relative to the same grid cell, lengths in stride units.
    px,py,pw,ph = pred.unbind(-1)
    tx,ty,tw,th = target.unbind(-1)
    pw,ph = 3*pw.clamp(-5,5).exp(),3*ph.clamp(-5,5).exp()
    tw,th = 3*tw.exp(),3*th.exp()
    dx,dy = (px-tx).abs(),(py-ty).abs()
    def span(a,b,d):
        half = (a+b)*.5
        return torch.minimum(torch.minimum(a,b),half-d).relu(),torch.maximum(torch.maximum(a,b),half+d)
    iw,cw = span(pw,tw,dx)
    ih,ch = span(ph,th,dy)
    inter = iw*ih
    iou = inter/(pw*ph+tw*th-inter+1e-7)
    v = (4/math.pi**2)*((tw/th).atan()-(pw/ph).atan()).square()
    alpha = (v/(1-iou+v+1e-7)).detach()
    return 1-iou+(dx.square()+dy.square())/(cw.square()+ch.square()+1e-7)+alpha*v


def objective(out,t,use_ciou):
    idx = t[...,0].long()
    valid = (t[...,1]>0).float()
    scores = out[...,0]
    target = torch.zeros_like(scores).scatter_add_(1,idx,valid)
    focal = F.binary_cross_entropy_with_logits(scores,target,reduction='none')*(scores.sigmoid()-target).square()
    pred = out[...,1:].gather(1,idx[...,None].expand(-1,-1,4))
    gt = t[...,3:]
    reg = ciou(pred,gt) if use_ciou else F.smooth_l1_loss(pred,gt,beta=.2,reduction='none').sum(-1)
    return (focal.sum()+1.5*(reg*valid).sum())/valid.sum().clamp(min=1)
