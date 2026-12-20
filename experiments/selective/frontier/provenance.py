"""Verify provenance using hashes and direct ZIP buffers only. Never unpickle or execute upstream code."""

import json
import pickletools
import subprocess
from zipfile import ZipFile

import numpy as np
from onnx import numpy_helper as nh

from .audit import BASE, DATA, OUT, digest, graph
from .yv2 import ANCHORS, SHA, source

V1 = "29bab8b31507c39ac61665a77334103215604d99"
MIRROR = "0fdd6605f2c880e262d1c1be8403380a22e526e4"
ARTIFACT_SHA = "f424fd437b22711207c48aac4c205d844eaea2f3c12e2f3f7ecd7f9650634e44"
URLS = {
    "author": "https://github.com/Krasjet-Yu/YOLO-FaceV2/releases/download/v1.0/best.pt",
    "mirror": "https://github.com/clibdev/YOLO-FaceV2/releases/download/1.0.0/yolo-facev2.pt",
}
AUTHOR = "https://raw.githubusercontent.com/Krasjet-Yu/YOLO-FaceV2/" + V1 + "/"
SCRIPTS = [
    "README.md",
    "data/WIDER_FACE.yaml",
    "data/FACEV2.yaml",
    "data/convert.py",
    "data/voc_label.py",
    "train.py",
    "widerface_pred.py",
    "widerface_evaluate/evaluation.py",
]


def get(url, p, limit):
    if not p.is_file():
        tmp = p.with_suffix(".tmp")
        subprocess.run(
            [
                "curl",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "-fsSL",
                "--max-filesize",
                str(limit),
                "--max-time",
                "200",
                "--retry",
                "2",
                url,
                "-o",
                tmp,
            ],
            check=True,
        )
        tmp.replace(p)
    if p.stat().st_size > limit:
        raise ValueError("Size mismatch")
    return p


def manifest():
    releases = {}
    for key, url in URLS.items():
        p = get(url, DATA / ("yv2_" + key + ".archive"), 37911727)
        if digest(p) != ARTIFACT_SHA or p.stat().st_size != 37911727:
            raise ValueError("Unknown release")
        releases[key] = {"url": url, "sha256": digest(p), "bytes": p.stat().st_size}
    scripts = {}
    for name in SCRIPTS:
        path = get(
            AUTHOR + name, DATA / ("v1_" + name.replace("/", "-") + ".txt"), 500000
        )
        scripts[name] = {"url": AUTHOR + name, "sha256": digest(path)}
    return releases, scripts


def readout():
    model = graph(source("yv2"))
    weights = {x.name: nh.to_array(x) for x in model.graph.initializer}
    checks = {}
    with ZipFile(DATA / "yv2_author.archive") as z:
        # Disassemble as literal data only. Do not resolve any GLOBAL or REDUCE.
        raw = z.read("archive/data.pkl")
        ops = [(o.name, v) for o, v, _ in pickletools.genops(raw)]
        metadata = {}
        for name in ("epoch", "training_results", "yaml_file", "no", "nl", "na"):
            pos = next(
                i for i, (n, v) in enumerate(ops) if n == "BINUNICODE" and name == v
            )
            literal = ops[pos + 2]
            if literal[0] not in ("BININT", "BININT1", "BININT2", "BINUNICODE", "NONE"):
                raise ValueError(name)
            metadata[name] = literal[1]
        if (
            metadata["training_results"] is not None
            or metadata["yaml_file"] != "yolov5s_v2_RFEM_MultiSEAM.yaml"
        ):
            raise ValueError("Unexpected release")
        tokens = [v for op, v in ops if op == "BINUNICODE"]
        metadata["train_manifest_literals"] = [
            s
            for s in (
                "WIDER_FACE.yaml",
                "FACEV2.yaml",
                "train_v2.txt",
                "train.txt",
                "val_v2.txt",
            )
            if any(s in tok for tok in tokens)
        ]
        for i in range(3):
            for j, suffix in enumerate(("weight", "bias")):
                name = f"model.34.m.{i}.{suffix}"
                key = f"archive/data/{605 + 2 * i + j}"
                mat = weights[name]
                alt = np.frombuffer(z.read(key), "<f2").astype("<f4").reshape(mat.shape)
                np.testing.assert_array_equal(alt, mat)
                checks[name] = {"buffer": key, "shape": list(mat.shape), "exact": True}
        anchor = (
            np.frombuffer(z.read("archive/data/604"), "<f2")
            .astype("<f4")
            .reshape(3, 3, 2)
        )
        runtime = np.stack(
            [weights[f"onnx::Mul_{i}"].reshape(3, 2) for i in (1589, 1620, 1651)]
        )
        np.testing.assert_array_equal(anchor, runtime)
        np.testing.assert_array_equal(ANCHORS, anchor)
        checks["anchors"] = {
            "buffer": "archive/data/604",
            "shape": [3, 3, 2],
            "exact": True,
        }
    return checks, metadata


def official_ids():
    path = BASE / "data/split.zip"
    rows = {}
    labels = {}
    with ZipFile(path) as z:
        for part in ("train", "val"):
            filename = f"wider_face_split/wider_face_{part}_bbx_gt.txt"
            lines = z.read(filename).decode().splitlines()
            ids = [
                (name, int(lines[i + 1]))
                for i, name in enumerate(lines)
                if name.endswith(".jpg")
            ]
            labels[part] = {name for name, n in ids if n}
            rows[part] = {
                "file": filename,
                "listed": len(ids),
                "zero_faces": sum(n == 0 for _, n in ids),
                "survive_convert": len(labels[part]),
            }
    combined = len(labels["train"] | labels["val"])
    if combined != 16102 or len(labels["train"] & labels["val"]):
        raise ValueError("WIDER split mismatch")
    yaml = (DATA / "v1_data-FACEV2.yaml.txt").read_text()
    if "train_v2.txt" not in yaml or "16102" not in yaml or "FDDB" not in yaml:
        raise ValueError("Alternate recipe changed")
    return {
        "sha256": digest(path),
        "parts": rows,
        "union": combined,
        "note": "COUNT MATCH ONLY. No evidence of which actual manifest was supplied for best.pt.",
    }


def run():
    releases, scripts = manifest()
    checks, metadata = readout()
    obj = {
        "releases": releases,
        "source_tag": "v1.0",
        "source_commit": V1,
        "mirror_readme_commit": MIRROR,
        "onnx_sha256": SHA["yv2"],
        "direct_checks": checks,
        "static_metadata": metadata,
        "recipes": scripts,
        "wider": official_ids(),
        "code_license_comment": "https://github.com/Krasjet-Yu/YOLO-FaceV2/issues/13#issuecomment-1225927484",
        "scope": "Author statement answers a code-license question. It does not separately license the weights or data.",
    }
    (OUT / "provenance.json").write_text(
        json.dumps(obj, indent=2, allow_nan=False) + "\n"
    )
    print(metadata, obj["wider"])


if __name__ == "__main__":
    run()
