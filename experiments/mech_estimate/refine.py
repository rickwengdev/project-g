"""Gate B: closed-form refinements of the forecast that use unsteered statistics only.

R1  first-order change of the attention patterns. A push moves every query and key; to first order the
    pattern of query i changes by A_ij (ds_ij - sum_m A_im ds_im). Averaged over queries this needs, per head,
    two 64 x 64 matrices and one vector for the pattern term and the same for the head gain.
R2  empirical marginals: 33 quantiles of every unit's unsteered preactivation instead of a Gaussian.
R4  second moment: the spread of every unit after the push, from the variation of the LayerNorm scale
    across tokens and its covariance with the unit.
"""

import numpy as np
import torch

from experiments.operator_routes.steering_forecast import forecast as fc

from .ledger import heads

QUANTILES = (torch.arange(33, dtype=torch.double) + 0.5) / 33
SCORE = 8.0  # square root of the head width


def covariance(pattern, weight, left, right):
    """sum over queries i >= 1 of weight_i * Cov_{A_i}(left_j, right_j), per head. left, right: b h n d."""
    a = pattern[:, :, 1:]
    w = weight[:, :, 1:]
    joint = torch.einsum("bhj,bhjk,bhjl->hkl", (a * w[..., None]).sum(2), left, right)
    return joint - torch.einsum("bhi,bhik,bhil->hkl", w, a @ left, a @ right)


@torch.inference_mode()
def attention_statistics(net, ids, batch=32):
    """Per block and head: M1, M2 (64 x 64), G (64) for the pattern term and m1, m2 (64), g for the gain."""
    total, count = None, 0
    for part in ids.split(batch):
        x, rows = fc.embed(net, part), []
        for block in net.h:
            pattern, value = heads(block, x)
            b, n, _ = x.shape
            normed = block.ln_1(x)
            q, k, _ = (normed @ block.attn_c_attn_w + block.attn_c_attn_b).split(fc.WIDTH, 2)
            fixed = block.ln_1.bias @ block.attn_c_attn_w + block.attn_c_attn_b
            q0, k0 = fixed[: fc.WIDTH], fixed[fc.WIDTH : 2 * fc.WIDTH]
            shape = lambda t: t.view(b, n, fc.HEADS, -1).transpose(1, 2).double()
            qh, kh, qt, kt = shape(q), shape(k), shape(q - q0), shape(k - k0)
            p, v = pattern.double(), value.double()
            inverse = (1 / fc.rms(x)).double()
            a = inverse[:, None, :, None].expand(b, fc.HEADS, n, 1)
            ones = torch.ones(b, fc.HEADS, n, dtype=torch.double)
            scaled = inverse[:, None].expand(b, fc.HEADS, n)
            m1 = covariance(p, scaled, kh, v)
            # sum_i q_i (x) Cov_{A_i}(a_j, v_j)
            av = p[:, :, 1:] @ (a * v) - (p[:, :, 1:] @ a) * (p[:, :, 1:] @ v)
            m2 = torch.einsum("bhik,bhil->hkl", qh[:, :, 1:], av)
            # scale term: Cov_{A_i}(q~_i.k_j + q_i.k~_j, v_j)
            s = (qt @ kh.transpose(-1, -2) + qh @ kt.transpose(-1, -2))[:, :, 1:]
            pa = p[:, :, 1:]
            g = ((pa * s) @ v - (pa * s).sum(-1, keepdim=True) * (pa @ v)).sum((0, 2))
            n1 = covariance(p, scaled, kh, a)[..., 0]
            aa = pa @ (a * a) - (pa @ a) ** 2
            n2 = torch.einsum("bhik,bhi->hk", qh[:, :, 1:], aa[..., 0])
            n3 = ((pa * s) @ a - (pa * s).sum(-1, keepdim=True) * (pa @ a)).sum((0, 2))[..., 0]
            rows.append(dict(M1=m1, M2=m2, G=g, m1=n1, m2=n2, g=n3))
            mixed = (pattern @ value).transpose(1, 2).flatten(2) @ block.attn_c_proj_w + block.attn_c_proj_b
            mid = x + mixed
            x = mid + fc.gelu(block.ln_2(mid) @ block.mlp_c_fc_w + block.mlp_c_fc_b) @ block.mlp_c_proj_w + block.mlp_c_proj_b
        stacked = {k: torch.stack([r[k] for r in rows]) for k in rows[0]}
        total = stacked if total is None else {k: total[k] + v for k, v in stacked.items()}
        count += len(part) * fc.QUERIES
    return {k: v / count for k, v in total.items()}


@torch.inference_mode()
def unit_statistics(net, ids, batch=32):
    """Per block and MLP unit: quantiles of the preactivation, its covariance with the inverse LayerNorm scale, and that scale's variance."""
    pre, inv = [[] for _ in net.h], [[] for _ in net.h]
    for part in ids.split(batch):
        x = fc.embed(net, part)
        for i, block in enumerate(net.h):
            pattern, value = heads(block, x)
            mid = x + (pattern @ value).transpose(1, 2).flatten(2) @ block.attn_c_proj_w + block.attn_c_proj_b
            p = block.ln_2(mid) @ block.mlp_c_fc_w + block.mlp_c_fc_b
            pre[i].append(p[:, 1:].flatten(0, 1))
            inv[i].append((1 / fc.rms(mid))[:, 1:].flatten())
            x = mid + fc.gelu(p) @ block.mlp_c_proj_w + block.mlp_c_proj_b
    out = dict(quantile=[], cov=[], var=[])
    for p, a in zip(pre, inv):
        p, a = torch.cat(p).double(), torch.cat(a).double()
        out["quantile"].append(torch.quantile(p, QUANTILES, dim=0).T)
        out["cov"].append(((p - p.mean(0)) * (a - a.mean())[:, None]).mean(0))
        out["var"].append(a.var())
    return {k: torch.stack(v) for k, v in out.items()}


class Refined:
    """The forecast with any subset of R1, R2, R4 switched on; statistics as in fc.pool plus the two above."""

    def __init__(self, net):
        self.blocks = fc.Forecast(net).blocks

    def __call__(self, s, extra, push, start, on=""):
        d = push.double().clone()
        for i in range(start, fc.BLOCKS):
            w = self.blocks[i]
            value, out = w["attn_c_attn_w"][:, 2 * fc.WIDTH :], w["attn_c_proj_w"]
            c = fc.center(d)
            r = fc.Forecast.ratio(s["scale_1"][i], s["entry"][i], c)
            e = c * w["ln_1.weight"]
            kappa = s["kappa"][i]
            z = torch.zeros(fc.HEADS, fc.WIDTH // fc.HEADS, dtype=torch.double)
            if "1" in on:
                qe = (e @ w["attn_c_attn_w"][:, : fc.WIDTH]).view(fc.HEADS, -1)
                ke = (e @ w["attn_c_attn_w"][:, fc.WIDTH : 2 * fc.WIDTH]).view(fc.HEADS, -1)
                gamma = 1 / r - 1
                z = (torch.einsum("hk,hkl->hl", qe, extra["M1"][i]) + torch.einsum("hk,hkl->hl", ke, extra["M2"][i])) / r / SCORE + gamma * extra["G"][i] / SCORE
                kappa = kappa + ((qe * extra["m1"][i]).sum(1) + (ke * extra["m2"][i]).sum(1)) / r / SCORE + gamma * extra["g"][i] / SCORE
            z = z + (e @ value).view(fc.HEADS, -1) * kappa[:, None]
            fixed = (w["attn_c_attn_b"][2 * fc.WIDTH :] + w["ln_1.bias"] @ value) @ out + w["attn_c_proj_b"]
            d = d + z.flatten() @ out / r + (1 / r - 1) * (s["attention"][i] - fixed)
            c = fc.center(d)
            r = fc.Forecast.ratio(s["scale_2"][i], s["middle"][i], c)
            bias = w["mlp_c_fc_b"] + w["ln_2.bias"] @ w["mlp_c_fc_w"]
            lift = (c * w["ln_2.weight"]) @ w["mlp_c_fc_w"]
            shift = lift / s["scale_2"][i] / r
            if "2" in on:
                table = extra["quantile"][i]
                new = fc.gelu(bias[:, None] + (table - bias[:, None]) / r + shift[:, None]).mean(1)
                old = fc.gelu(table).mean(1)
            else:
                spread = s["sd"][i]
                if "4" in on:
                    spread = (spread**2 + lift**2 * extra["var"][i] + 2 * lift * extra["cov"][i]).clamp_min(0).sqrt()
                new = fc.Forecast.expected(bias + (s["pre"][i] - bias) / r + shift, spread / r)
                old = fc.Forecast.expected(s["pre"][i], s["sd"][i])
            d = d + (new - old) @ w["mlp_c_proj_w"]
        return d
