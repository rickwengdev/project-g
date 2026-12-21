"""Small numerical and physical checks, using synthetic inputs only."""

import gc
import sys

import numpy as np
import torch
from torchvision import models

from . import evaluation, repair, surgery


def main(keys):
    torch.set_num_threads(2)
    torch.manual_seed(82401)
    inputs = torch.randint(0, 256, (22, 224, 224, 3), dtype=torch.uint8)
    for k in keys:
        print("starting", k, flush=True)
        m = models.get_model(k, weights=None).eval().requires_grad_(False)
        if k == "mobilenet_v3_large":
            m.features[-1][1].bias.normal_(0, 0.1)
        if k == "vit_b_16":
            m.heads.head.weight.normal_(0, 0.03)
        if k == "convnext_tiny":
            m.features[-1][-1].layer_scale.fill_(0.04)
        ids, candidates, record = repair.recover(
            m, k, inputs, fit=16, n=5, rank=5, steps=2
        )
        assert set(candidates) == set(repair.ARMS[1:])
        for name, v in record["fits"].items():
            assert np.isfinite(v["cost"]).all()
            if name.endswith(("bound", "radial", "bound_mean")):
                assert max(v["cost"]) <= 0.0500001
        x = repair.normalize(inputs[:2])
        probes = evaluation.verify(m, k, ids, candidates, x)
        assert set(probes) == set(repair.ARMS)
        outcomes = evaluation.score(
            m, k, ids, candidates, inputs[:3], torch.arange(3), batch=2
        )
        assert outcomes.shape == (3, 14, 6)
        z, skip = surgery.prefix(m, k, x)
        tail = surgery.Tail(m, k).eval()
        w = candidates["white_bound"]
        thin = surgery.narrow(m, k, ids, w)
        torch.testing.assert_close(
            tail(z[:, :, ids] @ w, skip), thin(x), rtol=0.0002, atol=0.0002
        )
        print(
            "verified",
            k,
            record["white"]["rank"],
            record["white"]["bound"]["status"],
            flush=True,
        )
        del m, thin, candidates
        gc.collect()


if __name__ == "__main__":
    main(sys.argv[1:] or surgery.NETS)
