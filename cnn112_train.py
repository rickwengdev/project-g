"""Continue the existing full EMA for epochs 17..112 with a fresh optimizer."""
import json
import copy
import time
import hashlib
import torch
from cnn2_train import PLAN, BATCH, SEED, model_path
from cnn2 import Detector, inputs, augment, objective
from cnn2_data import OUT, ROOT

DEST = OUT/'long'
SAVE = ROOT/'long.pt'
LAST = ROOT/'resume112.pt'
RULE = dict(start=16,end=112,peak=.0015,batch=BATCH,seed=SEED+16,mosaic_last=96,
            source='full.pt',init='epoch 16 EMA; fresh AdamW and OneCycle',
            evaluate='final EMA, select score by WIDER monitor F2 subject to precision >= 0.75',
            close='3x padded field of view; contrast with standard at same threshold')


def atomic(obj,path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)


def main():
    DEST.mkdir(exist_ok=True)
    source = model_path('full')
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if sha!=json.loads((OUT/'full_eval.json').read_text())['sha256']:
        raise ValueError('Source weight mismatch')
    rule = dict(RULE,sha256=sha)
    (DEST/'protocol.json').write_text(json.dumps(rule,indent=2))
    torch.manual_seed(rule['seed'])
    gen = torch.Generator(device='cuda').manual_seed(rule['seed']+1)
    print(torch.cuda.get_device_name(),flush=True)
    data = inputs()
    ck = torch.load(source,map_location='cpu',weights_only=True)
    assert ck['epoch']==16 and ck['plan']==PLAN and ck['arm']=='full'
    net = Detector().to(device='cuda',memory_format=torch.channels_last)
    net.load_state_dict(ck['model'])
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(),lr=rule['peak'],weight_decay=.01,fused=True)
    n = len(data[0])
    steps = (n+BATCH-1)//BATCH
    sched = torch.optim.lr_scheduler.OneCycleLR(opt,rule['peak'],epochs=96,steps_per_epoch=steps,pct_start=.06)
    history = json.loads((OUT/'full.json').read_text())
    if LAST.exists():
        last = torch.load(LAST,map_location='cpu',weights_only=True)
        if last['rule']!=rule:
            raise ValueError('Incompatible resume state')
        net.load_state_dict(last['net'])
        ema.load_state_dict(last['ema'])
        opt.load_state_dict(last['opt'])
        sched.load_state_dict(last['scheduler'])
        gen.set_state(last['partners'])
        torch.cuda.set_rng_state(last['cuda'])
        history=last['history']
    avg,params = map(list,zip(*[(a,b) for a,b in zip(ema.state_dict().values(),net.state_dict().values()) if a.is_floating_point()]))
    for epoch in range(history[-1]['epoch']+1,113):
        start = time.monotonic()
        total = torch.zeros((),device='cuda')
        for ix in torch.randperm(n,device='cuda').split(BATCH):
            im,t = augment(data,ix,epoch<=rule['mosaic_last'],gen)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred = net(im)
            loss = objective(pred,t,True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            opt.step()
            sched.step()
            torch._foreach_lerp_(avg,params,.02)
            total += loss.detach()
        if not torch.isfinite(total):
            raise RuntimeError('Nonfinite loss')
        history.append(dict(epoch=epoch,loss=total.item()/steps,seconds=round(time.monotonic()-start,2),lr=sched.get_last_lr()[0]))
        print(history[-1],flush=True)
        (DEST/'training.json').write_text(json.dumps(history,indent=2))
        atomic(dict(epoch=epoch,model=ema.state_dict(),rule=rule),SAVE)
        atomic(dict(history=history,net=net.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),
                    scheduler=sched.state_dict(),cuda=torch.cuda.get_rng_state(),partners=gen.get_state(),rule=rule),LAST)


if __name__=='__main__':
    main()
