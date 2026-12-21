"""Exact evaluation tails and actual structural changes of four image encoders.

The ViT suffix needs only the final class-token output of the last MHSA.
Physical verification still executes the complete model and all its tokens.
"""

from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

NETS = ("resnet50", "mobilenet_v3_large", "convnext_tiny", "vit_b_16")


def attention(qkv, heads):
    n, t, width = qkv.shape
    c = width // 3
    q, k, v = qkv.reshape(n, t, 3, heads, c // heads).permute(2, 0, 3, 1, 4)
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, t, c)


class ThinAttention(nn.Module):
    def __init__(self, base, keep, w):
        super().__init__()
        width = base.head_dim
        self.heads = len(keep) // width
        self.size = base.embed_dim
        groups = keep.reshape(-1, width)
        if bool((groups[:, 0] % width != 0).any()) or bool(
            (groups[:, 1:] != groups[:, :-1] + 1).any()
        ):
            raise ValueError("Remove entire attention heads")
        rows = torch.cat((keep, keep + self.size, keep + 2 * self.size))
        self.input_weight = nn.Parameter(
            base.in_proj_weight.detach()[rows].clone(), requires_grad=False
        )
        self.input_bias = nn.Parameter(
            base.in_proj_bias.detach()[rows].clone(), requires_grad=False
        )
        self.weight = nn.Parameter(w.T.contiguous(), requires_grad=False)
        self.bias = nn.Parameter(
            base.out_proj.bias.detach().clone(), requires_grad=False
        )

    def forward(self, query, key, value, need_weights=False):
        if need_weights or query is not key or key is not value:
            raise ValueError("Encoder self-attention in evaluation mode only")
        a = attention(F.linear(query, self.input_weight, self.input_bias), self.heads)
        return F.linear(a, self.weight, self.bias), None


def weight(m, k):
    if k == "resnet50":
        p = m.layer4[-1].conv3
    elif k == "mobilenet_v3_large":
        p = m.classifier[0]
    elif k == "convnext_tiny":
        p = m.features[-1][-1].block[5]
    elif k == "vit_b_16":
        p = m.encoder.layers[-1].self_attention.out_proj
    else:
        raise KeyError(k)
    return p.weight.detach().flatten(1).T.contiguous()


@torch.no_grad()
def prefix(m, k, x):
    """Return N x positions x hidden and the fixed skip values."""
    if k == "resnet50":
        v = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        v = m.layer3(m.layer2(m.layer1(v)))
        for b in list(m.layer4)[:-1]:
            v = b(v)
        last = m.layer4[-1]
        h = last.relu(last.bn1(last.conv1(v)))
        h = last.relu(last.bn2(last.conv2(h)))
        return h.flatten(2).transpose(1, 2), v.flatten(2).transpose(1, 2)
    if k == "mobilenet_v3_large":
        h = m.avgpool(m.features(x)).flatten(1)
        return h[:, None], h.new_empty((len(h), 0))
    if k == "convnext_tiny":
        v = x
        for b in list(m.features)[:-1]:
            v = b(v)
        for b in list(m.features[-1])[:-1]:
            v = b(v)
        h = v
        for b in list(m.features[-1][-1].block)[:5]:
            h = b(h)
        return h.flatten(1, 2), v.flatten(2).transpose(1, 2)
    if k != "vit_b_16":
        raise KeyError(k)
    h = m._process_input(x)
    h = torch.cat((m.class_token.expand(len(x), -1, -1), h), dim=1)
    h = m.encoder.dropout(h + m.encoder.pos_embedding)
    for b in list(m.encoder.layers)[:-1]:
        h = b(h)
    block = m.encoder.layers[-1]
    z = block.self_attention
    qkv = F.linear(block.ln_1(h), z.in_proj_weight, z.in_proj_bias)
    a = attention(qkv, z.num_heads)
    return a[:, :1], h[:, 0]


class Tail(nn.Module):
    """The actual nonlinear suffix. No new parameters are used for deployment."""

    def __init__(self, m, k):
        super().__init__()
        self.name = k
        if k == "resnet50":
            self.norm = m.layer4[-1].bn3
            self.classifier = m.fc
        elif k == "mobilenet_v3_large":
            self.register_buffer("bias", m.classifier[0].bias.detach())
            self.classifier = deepcopy(m.classifier[1:]).eval()
            self.classifier[0].inplace = False
        elif k == "convnext_tiny":
            b = m.features[-1][-1]
            self.register_buffer("bias", b.block[5].bias.detach())
            self.register_buffer("gain", b.layer_scale.flatten().detach())
            self.classifier = m.classifier
        elif k == "vit_b_16":
            b = m.encoder.layers[-1]
            self.register_buffer("bias", b.self_attention.out_proj.bias.detach())
            self.norm = b.ln_2
            self.ff = b.mlp
            self.final = m.encoder.ln
            self.classifier = m.heads
        else:
            raise KeyError(k)

    def forward(self, projection, residual):
        if self.name == "resnet50":
            a = (
                self.norm(projection.transpose(1, 2).unsqueeze(-1))
                .squeeze(-1)
                .transpose(1, 2)
            )
            features = F.relu(a + residual).mean(1)
            return self.classifier(features)
        if self.name == "mobilenet_v3_large":
            return self.classifier(projection[:, 0] + self.bias)
        if self.name == "convnext_tiny":
            x = residual + (projection + self.bias) * self.gain
            return self.classifier(x.mean(1)[:, :, None, None])
        x = residual + (projection[:, 0] + self.bias)
        return self.classifier(self.final(x + self.ff(self.norm(x))))


def _take(m, keep):
    m.weight = nn.Parameter(m.weight.detach()[keep].clone(), requires_grad=False)
    if m.bias is not None:
        m.bias = nn.Parameter(m.bias.detach()[keep].clone(), requires_grad=False)
    if isinstance(m, nn.BatchNorm2d):
        m.num_features = len(keep)
        m.running_mean = m.running_mean[keep].clone()
        m.running_var = m.running_var[keep].clone()
    elif isinstance(m, nn.Conv2d) and m.groups == 1:
        m.out_channels = len(keep)
    elif isinstance(m, nn.Linear):
        m.out_features = len(keep)
    else:
        raise TypeError(type(m))


@torch.no_grad()
def narrow(m, k, keep, w):
    a = deepcopy(m).eval().requires_grad_(False)
    if k == "resnet50":
        b = a.layer4[-1]
        _take(b.conv2, keep)
        _take(b.bn2, keep)
        b.conv3.in_channels = len(keep)
        b.conv3.weight = nn.Parameter(
            w.T.contiguous()[:, :, None, None], requires_grad=False
        )
    elif k in ("mobilenet_v3_large", "convnext_tiny"):
        if k == "mobilenet_v3_large":
            _take(a.features[-1][0], keep)
            _take(a.features[-1][1], keep)
            proj = a.classifier[0]
        else:
            block = a.features[-1][-1].block
            _take(block[3], keep)
            proj = block[5]
        proj.in_features = len(keep)
        proj.weight = nn.Parameter(w.T.contiguous(), requires_grad=False)
    elif k == "vit_b_16":
        block = a.encoder.layers[-1]
        block.self_attention = ThinAttention(block.self_attention, keep, w)
    else:
        raise KeyError(k)
    return a.eval()


@torch.no_grad()
def profile(model, x):
    """Count affine MACs and both attention interactions, per image."""
    counts = []

    def meter(layer, args, out):
        if isinstance(layer, (nn.MultiheadAttention, ThinAttention)):
            tokens = args[0].shape[1]
            if isinstance(layer, nn.MultiheadAttention):
                left = projected = layer.embed_dim
            else:
                left, projected = layer.size, layer.weight.shape[1]
            counts.append(
                4 * left * projected * tokens + 2 * projected * tokens * tokens
            )
        else:
            counts.append(layer.weight[0].numel() * out.numel() // len(x))

    hooks = []
    for v in model.modules():
        if isinstance(v, (nn.Conv2d, nn.Linear, nn.MultiheadAttention, ThinAttention)):
            hooks.append(v.register_forward_hook(meter))
    try:
        out = model(x)
    finally:
        for h in hooks:
            h.remove()
    return out, {
        "mac": sum(counts),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
