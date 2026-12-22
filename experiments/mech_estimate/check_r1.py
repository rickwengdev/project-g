"""Development check: does the first-order pattern formula match the pattern change measured in steered runs?"""

import sys

import torch

from experiments.operator_routes.common import gpt2
from experiments.operator_routes.steering_forecast import forecast as fc

from . import data, refine
from .ledger import Ledger, step

torch.set_num_threads(4)


@torch.inference_mode()
def main(layer):
    net = gpt2.load()
    ids = data.tokens("dev_test")
    directions, unit = data.pushes(net, "dev", layer)
    book = Ledger(net, ids, layer)
    extra = refine.attention_statistics(net, ids)
    block, plain, s, w = net.h[layer], book.plain[0], book.stats, book.weights[layer]
    for dose in (0.05, 0.3, 0.6):
        rows = []
        for j in data.subset(2):
            push = directions[j] * unit * dose
            hot = step(block, book.entry + push)
            moved = ((hot["pattern"] - plain["pattern"]) @ plain["value"])[:, :, 1:].mean((0, 2)).double()
            gain = (hot["pattern"][:, :, 1:] * plain["inverse"][:, None, None]).sum(-1).mean((0, 2)).double() - s["kappa"][layer]
            c = fc.center(push.double())
            r = fc.Forecast.ratio(s["scale_1"][layer], s["entry"][layer], c)
            e = c * w["ln_1.weight"]
            qe = (e @ w["attn_c_attn_w"][:, : fc.WIDTH]).view(fc.HEADS, -1)
            ke = (e @ w["attn_c_attn_w"][:, fc.WIDTH : 2 * fc.WIDTH]).view(fc.HEADS, -1)
            gamma = 1 / r - 1
            z = (torch.einsum("hk,hkl->hl", qe, extra["M1"][layer]) + torch.einsum("hk,hkl->hl", ke, extra["M2"][layer])) / r / 8 + gamma * extra["G"][layer] / 8
            k = ((qe * extra["m1"][layer]).sum(1) + (ke * extra["m2"][layer]).sum(1)) / r / 8 + gamma * extra["g"][layer] / 8
            rows.append((float((z - moved).norm() / moved.norm()), float((k - gain).norm() / gain.norm()),
                         float(torch.nn.functional.cosine_similarity(z.flatten(), moved.flatten(), 0))))
        t = torch.tensor(rows)
        print("layer", layer, "dose", dose, "| pattern term: relative error", [round(v, 3) for v in t[:, 0].tolist()],
              "cosine", [round(v, 3) for v in t[:, 2].tolist()], "| gain change: relative error", [round(v, 3) for v in t[:, 1].tolist()], flush=True)


if __name__ == "__main__":
    for number in sys.argv[1:]:
        main(int(number))
