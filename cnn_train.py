"""Fully supervised random-init face detector. No imported model parameters."""
import copy
import hashlib
import json
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from cnn_data import ROOT, OUT, SIZE, ds_source

SEED, EPOCHS, BATCH = 721006, 112, 256
STEP = 8
PLAN = dict(seed=SEED, epochs=EPOCHS, batch=BATCH, input=SIZE, stride=STEP,
            initialization="random", selection="final EMA", source="WIDER fit",
            external="FDDB all 10 folds excluding WIDER exact and near duplicates",
            threshold=.05, nms=.4, iou=[.5,.75], fixed_score=.5,
            primary="pooled AP50 on axis-aligned boxes; WIDER Hard and FDDB",
            labels=ds_source()["label_payload_sha256"])


def conv(i,o,s=1,k=3):
    return nn.Sequential(nn.Conv2d(i,o,k,s,k//2,bias=False),nn.BatchNorm2d(o),nn.SiLU())


class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.path = nn.Sequential(conv(c,c//2,k=1),conv(c//2,c))

    def forward(self,x):
        return x+self.path(x)


class FaceCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv(3,24,2,5),conv(24,32,2),conv(32,48,2),Block(48))
        self.middle = nn.Sequential(conv(48,80,2),Block(80),Block(80))
        self.deep = nn.Sequential(conv(80,128,2),Block(128),Block(128),conv(128,64,k=1))
        self.fuse = nn.Sequential(conv(144,64),conv(64,48,k=1))
        self.head = nn.Sequential(conv(96,64),conv(64,48),nn.Conv2d(48,5,1))
        nn.init.constant_(self.head[-1].bias[0],-4.)

    def forward(self,x):
        a = self.stem(x)
        b = self.middle(a)
        c = self.deep(b)
        d = self.fuse(torch.cat((b,F.interpolate(c,scale_factor=2)),1))
        return self.head(torch.cat((a,F.interpolate(d,scale_factor=2)),1)).permute(0,2,3,1).float()


def inputs():
    raw = (ROOT/'labels.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==PLAN['labels']
    labels = json.loads(raw)['fit']
    meta = json.loads((ROOT/'train.json').read_text())
    grid = SIZE//STEP
    target = np.zeros((len(labels),grid,grid,5),np.float32)
    for n,(k,boxes) in enumerate(labels.items()):
        sx,sy,dx,dy = meta[k][1]
        for x,y,w,h in sorted(boxes,key=lambda b:b[2]*b[3]):
            cx,cy = ((x+w/2)*sx+dx)/STEP,((y+h/2)*sy+dy)/STEP
            w,h = w*sx,h*sy
            if not (0<=cx<grid and 0<=cy<grid and min(w,h)>=5):
                continue
            i,j = int(cy),int(cx)
            target[n,i,j] = 1,cx-j-.5,cy-i-.5,np.log(w/24),np.log(h/24)
    print("positive cells",int(target[...,0].sum()),flush=True)
    ims = np.load(ROOT/'train.npy',mmap_mode='r')
    return torch.tensor(ims[[meta[k][0] for k in labels]],device="cuda"), torch.tensor(target,device="cuda")


def loss_fn(p,t):
    y = t[...,0]
    s = p[...,0]
    focal = F.binary_cross_entropy_with_logits(s,y,reduction='none')*(s.sigmoid()-y).square()
    reg = F.smooth_l1_loss(p[...,1:],t[...,1:],beta=.2,reduction='none').sum(-1)
    return (focal+1.5*reg*y).sum()/y.sum().clamp(min=1)


def run():
    torch.manual_seed(SEED)
    torch.backends.cudnn.allow_tf32 = True
    net = FaceCNN().to(device='cuda',memory_format=torch.channels_last)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    print(torch.cuda.get_device_name(),sum(p.numel() for p in net.parameters()))
    (OUT/'protocol.json').write_text(json.dumps(PLAN,indent=2))
    x,y = inputs()
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01,fused=True)
    steps = (len(x)+BATCH-1)//BATCH
    sched = torch.optim.lr_scheduler.OneCycleLR(opt,.003,epochs=EPOCHS,steps_per_epoch=steps,pct_start=.08)
    tracking = [(a,b) for a,b in zip(ema.state_dict().values(),net.state_dict().values()) if a.is_floating_point()]
    avg,params = map(list,zip(*tracking))
    history = []
    for epoch in range(1,EPOCHS+1):
        start = time.monotonic()
        total = torch.zeros((),device='cuda')
        for ix in torch.randperm(len(x),device='cuda').split(BATCH):
            im = x[ix].float()/127.5-1
            t = y[ix]
            flip = torch.rand(len(ix),1,1,1,device='cuda')<.5
            im = torch.where(flip,im.flip(2),im)
            t = torch.where(flip,t.flip(2),t)
            t[...,1] *= 1-2*flip[...,0].float()
            im = im*(.75+.5*torch.rand(len(ix),1,1,1,device='cuda')) + .3*torch.rand(len(ix),1,1,3,device='cuda')-.15
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                p = net(im.permute(0,3,1,2))
            loss = loss_fn(p,t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            opt.step()
            sched.step()
            torch._foreach_lerp_(avg,params,max(.02,1/sched.last_epoch))
            total += loss.detach()
        value = total.item()/steps
        if not np.isfinite(value):
            raise ValueError('nonfinite loss')
        history.append(dict(epoch=epoch,loss=value,seconds=round(time.monotonic()-start,2)))
        print(history[-1],flush=True)
        (OUT/'training.json').write_text(json.dumps(history,indent=2))
        if epoch%4==0 or epoch==1:
            torch.save(dict(epoch=epoch,model=ema.state_dict(),plan=PLAN),ROOT/'temp.pt')
            (ROOT/'temp.pt').replace(ROOT/'face.pt')


if __name__=='__main__':
    run()
