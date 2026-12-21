"""Recreate the metadata for public benchmarks, without reading images locally."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

from ...common import read, save

HERE = Path(__file__).parent
W = {
    "mobilenet_v3_large": "mobilenet_v3_large-5c1a4163.pth",
    "mobilenet_v3_small": "mobilenet_v3_small-047dcff4.pth",
    "efficientnet_b0": "efficientnet_b0_rwightman-7f5810bc.pth",
    "efficientnet_b1": "efficientnet_b1-c27df63c.pth",
    "resnet50": "resnet50-11ad3fa6.pth",
    "resnet101": "resnet101-cd907fc2.pth",
    "convnext_tiny": "convnext_tiny-983f1562.pth",
    "convnext_small": "convnext_small-0c510722.pth",
}
SETS = {
    "r": ("axiong/imagenet-r", "762a23f169e080bef0be7c9d96bf73a126cbb660"),
    "sketch": ("songweig/imagenet_sketch", "0d8b8b5380efe50baae075842505918ad43c88fe"),
    "v2": ("vaishaal/ImageNetV2", "d626240be2538720e83103a0e1178d24aca8b12c"),
}


def model(k):
    file = W[k]
    url = "https://download.pytorch.org/models/" + file
    known = read(HERE.parent / "internal/sources.json")["pins"]
    if k in known:
        return [url, 0, known[k]]
    with urlopen(url, timeout=90) as f:
        h = hashlib.sha256()
        size = 0
        while data := f.read(1024 * 1024):
            h.update(data)
            size += len(data)
            if size > 250000000:
                raise ValueError("Unexpected weight length")
    if not h.hexdigest().startswith(file.split("-")[-1][:8]):
        raise ValueError("Unexpected official model hash")
    print(k, h.hexdigest(), size, flush=True)
    return [url, size, h.hexdigest()]


def assets(repo, pin):
    with urlopen(
        f"https://huggingface.co/api/datasets/{repo}/revision/{pin}?blobs=true",
        timeout=30,
    ) as f:
        meta = json.load(f)
    assert meta["sha"].startswith(pin) and not meta["gated"]
    return [
        [
            f"https://huggingface.co/datasets/{repo}/resolve/{meta['sha']}/"
            + r["rfilename"],
            r["size"],
            r["lfs"]["sha256"],
        ]
        for r in meta["siblings"]
        if "lfs" in r and r["size"] > 1000000
    ]


def main():
    with ThreadPoolExecutor(3) as ex:
        models = dict(zip(W, ex.map(model, W), strict=True))
    with urlopen(
        "https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json",
        timeout=18,
    ) as f:
        data = f.read()
        assert (
            hashlib.sha256(data).hexdigest()
            == "a1e7a966a1f601d39e4b43e119b3e7dd4a2ad3ea08cf69847cbaf021013767bc"
        )
    q = json.loads(data)
    names = [q[str(i)][0] for i in range(1000)]
    assert (
        hashlib.sha256(("\n".join(names) + "\n").encode()).hexdigest()
        == "70002b0ff5de60a3a17a82dbfcff291931f96225ddf941ad2e182fc39e183d15"
    )
    sets = {k: assets(*s) for k, s in SETS.items()}
    save(
        HERE / "sources.json",
        {
            "weights": models,
            "wnids": names,
            "sets": sets,
            "calibration": read(HERE.parent / "internal/sources.json")["stl"],
        },
        once=True,
    )


if __name__ == "__main__":
    main()
