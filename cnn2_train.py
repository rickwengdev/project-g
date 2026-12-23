"""Matched leave-one-out training, no evaluation during model selection."""
import copy
import json
import time
import torch
from cnn2 import ARMS, Detector, inputs, augment, objective
from cnn2_data import ROOT, OUT, ds_source
from cnn_train import SEED

EPOCHS = 16
BATCH = 96
PLAN = dict(seed=SEED,epochs=EPOCHS,batch=BATCH,resolution=640,channels=1,
            variants=list(ARMS),labels=ds_source()['label_payload_sha256'],
            mosaic='25% of batch uses 4 images, disabled last 3 epochs',
            optimizer='AdamW OneCycle peak .003',selection='final EMA, deploy full',
            primary='WIDER Hard AP50',external='FDDB box AP50, same filtered data as v1',
            min_score=.05,score=.5,nms=.4)


def model_path(arm):
    return ROOT/(arm+'.pt')


def train(arm,data):
    torch.manual_seed(SEED)
    partner_rng = torch.Generator(device='cuda').manual_seed(SEED+1)
    net = Detector(arm!='no_fpn').to(device='cuda',memory_format=torch.channels_last)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01,fused=True)
    n = len(data[0])
    steps = (n+BATCH-1)//BATCH
    sched = torch.optim.lr_scheduler.OneCycleLR(opt,.003,epochs=EPOCHS,steps_per_epoch=steps,pct_start=.1)
    state = [(a,b) for a,b in zip(ema.state_dict().values(),net.state_dict().values()) if a.is_floating_point()]
    avg,params = map(list,zip(*state))
    history = []
    print(arm,sum(p.numel() for p in net.parameters()),flush=True)
    for epoch in range(1,EPOCHS+1):
        start = time.monotonic()
        total = torch.zeros((),device='cuda')
        mosaic = arm!='no_mosaic' and epoch<=EPOCHS-3
        for ix in torch.randperm(n,device='cuda').split(BATCH):
            im,t = augment(data,ix,mosaic,partner_rng)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred = net(im)
            loss = objective(pred,t,arm!='no_ciou')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            opt.step()
            sched.step()
            torch._foreach_lerp_(avg,params,max(.02,1/sched.last_epoch))
            total += loss.detach()
        if not torch.isfinite(total):
            raise RuntimeError('Nonfinite loss')
        history.append(dict(epoch=epoch,loss=total.item()/steps,seconds=round(time.monotonic()-start,2)))
        print(arm,history[-1],flush=True)
        (OUT/(arm+'.json')).write_text(json.dumps(history,indent=2))
        temp = ROOT/(arm+'.tmp')
        torch.save(dict(epoch=epoch,arm=arm,plan=PLAN,model=ema.state_dict()),temp)
        temp.replace(model_path(arm))


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-complete',action='store_true')
    args = parser.parse_args()
    print(torch.cuda.get_device_name(),flush=True)
    (OUT/'protocol.json').write_text(json.dumps(PLAN,indent=2))
    data = inputs()
    for arm in ARMS:
        if args.skip_complete and model_path(arm).exists():
            ck = torch.load(model_path(arm),weights_only=True,map_location='cpu')
            if ck['plan']==PLAN and ck['epoch']==EPOCHS and ck['arm']==arm:
                continue
        train(arm,data)
