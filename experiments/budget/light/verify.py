"""Full 16,800-anchor deployed-graph recheck on the same old development data."""

import json
from hashlib import sha256
from zipfile import ZipFile

import numpy as np
from scipy.special import expit

from dataset import decode
from experiments.direction.metrics import PROXIES, external_sample
from experiments.frontier.collect import Detector
from experiments.robust.data import sources

from .cache import DATA, KEY, OUT
from .eval import DOMAINS, dev, mapped, score
from .export import chosen
from .select import offsets


def infer(domain, detector):
    source, images = sources(domain, "dev")
    gt, *_ = dev(domain)
    results = {}
    with ZipFile(source) as z:
        for i, (name, path) in enumerate(images.items()):
            if i % 256 == 0:
                print(domain, i, flush=True)
            results[name] = detector(decode(z.read(path)))[:, [0, 1, 2, 3, 14]]
    return external_sample(results, gt, dict.fromkeys(gt, 0), np.ones((40, 1)))[0] * 100


def run():
    lock = json.loads((OUT / "lock.json").read_text())
    path = DATA / "candidate.onnx"
    if sha256(path.read_bytes()).hexdigest() != lock["sha256"]:
        raise ValueError("Changed model")
    detector = Detector(KEY, 640, True, file=path)
    geo, rank = chosen(lock["winner"])
    report = {"sha256": lock["sha256"], "order": list(PROXIES)}
    for d in DOMAINS:
        gt, raw, _, levels, _ = dev(d)
        active = levels == 0
        stock = score(d, raw)
        geom = score(d, mapped(d, geo))
        sorted_only = raw.copy()
        z, delta = offsets(d, rank[None])
        sorted_only[active, 0] = expit(z + delta[:, 0])
        ranked = score(d, sorted_only)
        full = infer(d, detector)
        sparse = np.asarray(lock["dev_sparse"]["ap_percent"][DOMAINS.index(d)])
        report[d] = {
            "dev_images": len(gt),
            "stock_percent": stock.tolist(),
            "geometry_sparse_pp": (geom - stock).tolist(),
            "ranking_sparse_pp": (ranked - stock).tolist(),
            "joint_sparse_pp": (sparse - stock).tolist(),
            "joint_deployed_percent": full.tolist(),
            "joint_deployed_pp": (full - stock).tolist(),
            "deployed_minus_sparse_pp": (full - sparse).tolist(),
        }
        print(d, report[d], flush=True)
    (OUT / "deployed.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
