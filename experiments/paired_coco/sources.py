"""Only metadata and model graphs before locking. Never download executable model code."""

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data/paired_coco"
REPORT = ROOT / "reports/paired_coco"
PINS = HERE / "sources.json"
NAMES = {
    **{
        "x" + k: ("Heliosoph/yolox-onnx", f"yolox_{k}.onnx")
        for k in ("nano", "tiny", "s", "m")
    },
    **{
        "v10" + k: ("onnx-community/yolov10" + k, "onnx/model.onnx")
        for k in ("n", "s", "m")
    },
    **{
        "rt" + k: ("onnx-community/rtdetr_r" + k + "vd", "onnx/model.onnx")
        for k in ("18", "34")
    },
    "ytiny": ("Xenova/yolos-tiny", "onnx/model.onnx"),
}


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(Path(p).read_bytes())


def seal(p, obj):
    p = Path(p)
    data = (
        json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
        + "\n"
    ).encode()
    if p.is_file():
        if p.read_bytes() != data:
            raise ValueError(f"Refusing to change {p}")
        return
    p.parent.mkdir(exist_ok=True, parents=True)
    with p.open("xb") as f:
        f.write(data)


def https(url):
    return [
        "curl",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "-fsSL",
        "--retry",
        "3",
        "--connect-timeout",
        "20",
        url,
    ]


def meta(repo, kind):
    return json.loads(
        subprocess.check_output(
            [
                *https(
                    "https://huggingface.co/api/" + kind + "/" + repo + "?blobs=true"
                ),
                "--max-time",
                "40",
            ]
        )
    )


def artifact(info, filename):
    assert not info.get("gated")
    (file,) = [f for f in info["siblings"] if f["rfilename"] == filename]
    tag = "datasets/" if info["id"] == "kdexd/coco-rem" else ""
    url = (
        "https://huggingface.co/"
        + tag
        + info["id"]
        + "/resolve/"
        + info["sha"]
        + "/"
        + filename
    )
    return {
        "url": url,
        "size": file["size"],
        "sha256": file["lfs"]["sha256"],
        "listed_license": info.get("cardData", {}).get("license"),
    }


def sources():
    if PINS.exists():
        return read(PINS)
    repos = sorted({m for m, _ in NAMES.values()})
    with ThreadPoolExecutor(4) as ex:
        infos = dict(
            zip(repos, ex.map(lambda i: meta(i, "models"), repos), strict=True)
        )
    models = {n: artifact(infos[k], name) for n, (k, name) in NAMES.items()}
    base = "https://s3.amazonaws.com/images.cocodataset.org/"
    data = {
        "images": {
            "url": base + "zips/val2017.zip",
            "size": 815585330,
            "md5": "442b8da7639aecaf257c1dceb8ba8c80",
        },
        "coco": {
            "url": base + "annotations/annotations_trainval2017.zip",
            "size": 252907541,
            "md5": "f4bbac642086de4f52a3fdda2de5fa2c",
        },
        "sama": {
            "url": "https://sama-documentation-assets.s3.amazonaws.com/sama-coco/sama-coco-val.zip"
        },
        "rem": artifact(
            meta("kdexd/coco-rem", "datasets"), "instances_valrem.json.zip"
        ),
    }
    seal(PINS, {"models": models, "data": data})
    return read(PINS)


def download(key, entry, ext):
    file = DATA / (key + "." + ext)
    file.parent.mkdir(exist_ok=True, parents=True)
    fresh = not file.exists()
    target = file.with_suffix(".partial") if fresh else file
    if fresh:
        subprocess.run(
            [
                *https(entry["url"]),
                "--max-time",
                "1800",
                "--max-filesize",
                str(entry.get("size", 25000000)),
                "-o",
                target,
            ],
            check=True,
        )
    if "size" in entry and target.stat().st_size != entry["size"]:
        raise ValueError((key, "size"))
    if "sha256" in entry and digest(target) != entry["sha256"]:
        raise ValueError((key, "sha256"))
    if "md5" in entry:
        with target.open("rb") as f:
            if hashlib.file_digest(f, "md5").hexdigest() != entry["md5"]:
                raise ValueError((key, "md5"))
    if fresh:
        target.replace(file)
    print(key, file.stat().st_size, digest(file)[:12], flush=True)
    return file


def fetch(k):
    return download(k, sources()["models"][k], "onnx")


if __name__ == "__main__":
    if sys.argv[1] == "models":
        records = sources()
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(fetch, sys.argv[2:] or NAMES))
