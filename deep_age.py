"""Fit a residual age MLP on frozen embeddings and export NumPy inference weights."""
import copy
import json
import torch
from torch import nn
from dataset import SEED, partitions
from engine import DATA, MODELS, REPORTS, np
from evaluate import age_quality
from model import Heads, age_features, DeepAge


def train():
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hardware = torch.cuda.get_device_name() if device == "cuda" else "CPU"
    print(hardware)
    with np.load(DATA / "features_int8.npz") as f:
        ids, ages, v, z, base = (f[k] for k in ("ids", "ages", "v", "z", "base"))
    tr, val, cal, test = [s[np.isfinite(base[s])] for s in partitions(ids)]
    x = age_features(v, z, base).astype("f")
    mu, std = x[tr].mean(0), x[tr].std(0).clip(1e-4)
    features, target, original = [
        torch.as_tensor(a, dtype=torch.float32, device=device)
        for a in ((x - mu) / std, ages, base)
    ]
    net = nn.Sequential(nn.Linear(769, 128), nn.ReLU(), nn.Dropout(.35),
                        nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 1)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    loss_fn = nn.SmoothL1Loss(beta=3.)
    history, best = [], float("inf")

    def predict(ix):
        return original[ix] + net(features[ix]).flatten()

    for epoch in range(1, 61):
        net.train()
        total = 0.
        for ix in torch.as_tensor(tr, device=device)[torch.randperm(len(tr), device=device)].split(128):
            loss = loss_fn(predict(ix), target[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.detach() * len(ix)
        net.eval()
        with torch.no_grad():
            mae = (predict(val).clamp(0, 110) - target[val]).abs().mean().item()
        history.append(dict(epoch=epoch, train_loss=float(total)/len(tr), tune_mae=mae))
        print(epoch, mae, flush=True)
        if mae < best:
            best, chosen, weights = mae, epoch, copy.deepcopy(net.state_dict())
        elif epoch - chosen >= 8:
            break
    net.load_state_dict(weights)
    with torch.no_grad():
        pred = predict(slice(None)).clamp(0, 110).cpu().numpy()
    errors = np.abs(pred[cal] - ages[cal])
    radius = np.sort(errors)[int(np.ceil((len(cal)+1)*.9))-1]
    params = {k: w.cpu().numpy() for k, w in weights.items()}
    np.savez(MODELS / "deep_age.npz", **params, mu=mu, std=std, radius=radius)
    head = DeepAge()
    inputs = v[test], z[test], base[test]
    result = head.estimate(*inputs)
    np.testing.assert_allclose(result, pred[test], atol=.001)
    summary = dict(seed=SEED, hardware=hardware, best_epoch=chosen, history=history,
                   deep=age_quality(ages[test], result, head.radius),
                   ridge=age_quality(ages[test], Heads().estimate(*inputs)),
                   original=age_quality(ages[test], base[test]))
    (REPORTS / "course" / "deep_age.json").write_text(json.dumps(summary, indent=2))
    print(summary["deep"])


if __name__ == "__main__":
    train()
