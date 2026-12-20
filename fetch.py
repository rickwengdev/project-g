"""Download pinned research resources and verify every file before use."""

import hashlib
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HF = "https://huggingface.co/"
WIDER = HF + "datasets/CUHK-CSE/wider_face/resolve/db171f1b7fedf4d3453e81297ff02f9915356d19/data/"
ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
CAFFE = (
    "https://raw.githubusercontent.com/shsarv/Machine-Learning-Projects/main/"
    "Gender%20and%20age%20detection%20using%20deep%20learning/"
)
FILES = {
    "data/buffalo_sc.zip": (
        "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip",
        "57d31b56b6ffa911c8a73cfc1707c73cab76efe7f13b675a05223bf42de47c72",
    ),
    "models/genderage.onnx": (
        HF + "maze/faceX/resolve/69669587993663e466575b897aa26a267a79bc94/genderage.onnx",
        "4fde69b1c810857b88c64a335084f1c3fe8f01246c9a191b48c7bb756d6652fb",
    ),
    "models/yunet.onnx": (
        ZOO + "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "models/sface.onnx": (
        ZOO + "face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
    "models/yoloface_8n.onnx": (
        HF + "facefusion/models-3.0.0/resolve/728b9659bd9691bf32cbf7f61af478d94b7ba81e/yoloface_8n.onnx",
        "821cdbb1e65fbbabdde7dd0933f754797a343e56fd962729c61ffcefcd135929",
    ),
    "models/age_deploy.prototxt": (
        CAFFE + "age_deploy.prototxt",
        "af2a268d12bda7821140461319828a8560ce7739db9568d6b3827a60487a6333",
    ),
    "models/age_net.caffemodel": (
        CAFFE + "age_net.caffemodel",
        "6dde5d07df5ca1d66ff39e525693f05ccfb9d2c437e188fdd1a10d42e57fabd6",
    ),
    "data/agedb.tar.gz": (
        HF
        + "datasets/lhx05/agedb-224-by-identity/resolve/7f3978aa85944586844ca750d8847fc4b2b31326/agedb_harmonliu05_224_by_identity.tar.gz",
        "530d7ffb7c555dae50fd68fbc884866a9ac13375d49e03204be424cd9b7f7de2",
    ),
    "data/val.zip": (
        WIDER + "WIDER_val.zip",
        "f9efbd09f28c5d2d884be8c0eaef3967158c866a593fc36ab0413e4b2a58a17a",
    ),
    "data/split.zip": (
        WIDER + "wider_face_split.zip",
        "c7561e4f5e7a118c249e0a5c5c902b0de90bbf120d7da9fa28d99041f68a8a5c",
    ),
}


def checked(path, digest):
    if path.is_file():
        with path.open("rb") as data:
            return hashlib.file_digest(data, "sha256").hexdigest() == digest
    return False


def fetch(portrait_only=False):
    (ROOT / "models").mkdir(exist_ok=True)
    for filename, (url, sha) in FILES.items():
        if portrait_only and not filename.startswith("data/"):
            continue
        path = ROOT / filename
        path.parent.mkdir(exist_ok=True, mode=0o700)
        if not checked(path, sha):
            temp = path.with_suffix(path.suffix + ".part")
            subprocess.run(
                ["curl", "-fsSL", "--retry", "3", "--max-time", "600", "-o", str(temp), url], check=True
            )
            if not checked(temp, sha):
                raise ValueError(f"checksum mismatch on {filename}")
            temp.replace(path)
        print("verified", filename)
    with zipfile.ZipFile(ROOT / "data/buffalo_sc.zip") as f:
        for name in ["w600k_mbf.onnx", "det_500m.onnx"]:
            target = ROOT / "models" / name
            data = f.read(name)
            if not checked(target, hashlib.sha256(data).hexdigest()):
                target.write_bytes(data)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--portrait-only", action="store_true")
    fetch(parser.parse_args().portrait_only)
