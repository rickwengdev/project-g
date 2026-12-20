"""Two-domain, downstream-aware reconstruction of SCRFD residual bottlenecks."""
import json
import time
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper as nh
from torch.nn import functional as F

if __package__:
    from experiments.colab import train
else:
    import train

# Original 160, 80, 40, 20 grids, respectively. Both internal ReLU widths change.
WIDTH = {**dict.fromkeys([9, *range(18, 124, 7)], 24),
         **dict.fromkeys([130, *range(139, 238, 7)], 24),
         **dict.fromkeys([244, 253], 112),
         **dict.fromkeys([260, *range(269, 312, 7)], 144)}
TAPS = (43, 85, 127, 171, 241, 257, 315, 323, 330, 331)


def choose(gram, kernel, width):
    """Greedy decrease of downstream linear response energy, followed by ridge."""
    cov = gram.astype('d')
    w = kernel.swapaxes(0, 1).reshape(len(cov), -1).astype('d')
    c = w @ w.T
    ridge = max(1.e-9, 0.0001 * cov.trace() / len(cov))
    rem = cov + np.eye(len(cov)) * ridge
    selected = []
    for _ in range(width):
        benefit = ((rem @ c) * rem).sum(1) / rem.diagonal().clip(ridge)
        benefit[selected] = -np.inf
        k = int(benefit.argmax())
        selected.append(k)
        rem -= np.outer(rem[:, k], rem[k]) / max(rem[k, k], ridge)
    idx = np.sort(selected)
    basis = np.linalg.solve(cov[idx][:, idx] + ridge*np.eye(width), cov[idx])
    basis[:, idx] = np.eye(width)
    return idx, np.einsum("ji,oihw->ojhw", basis, kernel, optimize=True).astype("f")


def reduce_model(source, dest, gram):
    model = onnx.load(source)
    nodes = model.graph.node
    init = {v.name: v for v in model.graph.initializer}
    def put(k, v):
        init[k].CopyFrom(nh.from_array(np.ascontiguousarray(v), k))
    for i, width in WIDTH.items():
        for j in (i-2, i):
            a, b = nodes[j], nodes[j+2]
            assert a.op_type == b.op_type == "Conv" and nodes[j+1].op_type == "Relu"
            idx, downstream = choose(gram[j+1], nh.to_array(init[b.input[1]]), width)
            for key in a.input[1:]:
                put(key, nh.to_array(init[key])[idx])
            put(b.input[1], downstream)
    del model.graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, dest)


def observe(net, ids):
    net.watch = {net.steps[i][2]:i for i in ids}
    net.maps = {}


@torch.no_grad()
def calibration(net, get):
    observe(net, [j for i in WIDTH for j in (i-1, i+1)])
    stats = {}
    for n in range(8):
        net(get(n))
        for j, val in net.maps.items():
            a = val.permute(0,2,3,1).reshape(-1, val.size(1))[::9].float()
            stats[j] = stats.get(j, 0) + a.T @ a
        net.maps.clear()
    return {k: v.cpu().numpy().astype('d') for k,v in stats.items()}


def loss_fn(a, b, teacher, student):
    z, box, _ = b
    logits, dist, _ = a
    prob = logits.float().sigmoid()
    # Teacher confidence reweights the sparse face locations on all three strides.
    wt = prob.pow(1.5) + 0.0003
    wt = wt / wt.sum(1, keepdim=True)
    cls = ((logits.float()-z.float()).square() * wt).sum(1).mean()
    loc = (((box.float()-dist.float()) / dist.float().mean(-1, keepdim=True).clamp_min(.5)).square().mean(-1) * wt).sum(1).mean()
    features = []
    for key in TAPS:
        x = teacher.maps[key][:,:,::2,::2].float()
        y = student.maps[key][:,:,::2,::2].float()
        features.append((x-y).square().mean() / x.square().mean().clamp_min(1.e-5))
    return torch.stack(features).mean(), cls, loc


def run(steps=512):
    start = time.monotonic()
    torch.manual_seed(train.SEED)
    rng = np.random.default_rng(train.SEED)
    source, records, archives = train.prepare(Path.cwd(), False)
    device = 'cuda'
    teacher = train.DetectorGraph(source).to(device, memory_format=torch.channels_last).eval().requires_grad_(False)
    def make(part):
        ids = {d:rng.permutation(len(records[d+'_'+part])) for d in train.DOMAINS}
        def get(n):
            return torch.cat([train.batch(archives[d], [records[d+'_'+part][int(ids[d][(2*n+j)%len(ids[d])])] for j in range(2)], device)[0] for d in train.DOMAINS])
        return get
    get, dev = make('fit'), make('dev')
    train.log('calibration', blocks=len(WIDTH))
    stats = calibration(teacher, get)
    dest = Path("reduced.onnx")
    reduce_model(source, dest, stats)
    net = train.DetectorGraph(dest).to(device, memory_format=torch.channels_last)
    for model in (teacher,net):
        observe(model, TAPS)
    def forward(x):
        with torch.autocast(device, dtype=torch.float16):
            with torch.no_grad():
                ref = teacher(x, taps=True)
            pred = net(x, taps=True)
        result = loss_fn(ref, pred, teacher, net)
        teacher.maps.clear()
        net.maps.clear()
        return result
    @torch.no_grad()
    def check():
        return torch.stack([torch.stack(forward(dev(n))) for n in range(8)]).mean(0).cpu().tolist()
    logs = {'seed':train.SEED, 'steps':steps, 'examples':steps*4, 'batch':4,
            'source':train.sha(source), 'gpu':torch.cuda.get_device_name(), 'torch':torch.__version__,
            'before': check(), 'widths': list(WIDTH.values()), 'dev_n':32, 'trace':[]}
    train.log("initial", **logs)
    # Lower learning rate for the pretrained neck and the two heads.
    body = {v for op, inputs, _, _ in net.steps[7:316] if op=='Conv' for v in inputs[1:]}
    params = [[net.weight(k) for k in net.alias if net.weight(k).requires_grad and (k in body)==b] for b in [True,False]]
    opt = torch.optim.AdamW([{'params':p} for p in params], weight_decay=0.0001, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=256.)
    for t in range(steps):
        scale = min(1., (t+1)/20) * (.07+.93*np.cos(np.pi*t/(2*steps))**2)
        for group, lr in zip(opt.param_groups, (0.00045, 0.000055)):
            group["lr"] = scale*lr
        opt.zero_grad(set_to_none=True)
        f,c,r = forward(get(t))
        ratio = min(1., (t+1)/120)
        loss = 2*f + ratio*(.08*c+1.6*r)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.)
        scaler.step(opt)
        scaler.update()
        if t%32==0 or t==steps-1:
            row = dict(step=t+1, elapsed=round(time.monotonic()-start,2), metrics=torch.stack((f,c,r)).detach().cpu().tolist(), amp_scale=scaler.get_scale())
            logs['trace'].append(row)
            train.log('step', **row)
    logs['after'] = check()
    out = Path('student.onnx')
    net.export(out)
    logs.update(onnx_sha256=train.sha(out), elapsed=time.monotonic()-start)
    Path('result.json').write_text(json.dumps(logs, allow_nan=False, indent=2)+'\n')
    train.log('done', dev=logs['after'])


if __name__ == '__main__':
    run()
