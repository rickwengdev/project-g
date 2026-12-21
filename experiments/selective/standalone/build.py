"""Bundle only the frozen numerical kernels and the ONNX structure contracts."""

import ast
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .schema import parse, signature

HERE = Path(__file__).resolve().parent
SELECTIVE = HERE.parent
ROOT = HERE.parents[2]
L4 = SELECTIVE.parent / "l4"
ADAPT = SELECTIVE.parent / "adapt"
FRONTIER = SELECTIVE / "frontier"
OUT = ROOT / "reports/selective/standalone"
WORK = ROOT / "data/selective/standalone"
TOOL = OUT / "face-cert.pyz"


def select(path, names):
    text = path.read_text()
    lines = text.splitlines()
    nodes = {}
    for v in ast.parse(text).body:
        if isinstance(v, ast.FunctionDef):
            nodes[v.name] = v
        elif (
            isinstance(v, ast.Assign)
            and len(v.targets) == 1
            and isinstance(v.targets[0], ast.Name)
        ):
            nodes[v.targets[0].id] = v
        elif (
            isinstance(v, ast.Assign)
            and len(v.targets) == 1
            and isinstance(v.targets[0], ast.Tuple)
        ):
            nodes[v.targets[0].elts[0].id] = v
    out = ""
    for name in names.split():
        node = nodes[name]
        i = min([node.lineno] + [v.lineno for v in getattr(node, "decorator_list", [])])
        out += "\n" + "\n".join(lines[i - 1 : node.end_lineno]) + "\n"
    return out


def extract_fold(path, fn, start, name):
    """Copy just the in-memory middle of a frozen on-disk compiler."""
    block = select(path, fn)
    begin = block.index(start)
    end = block.index("    onnx.checker.check_model(", begin)
    return f"\ndef {name}(m, t):\n    model = m\n    theta = t\n" + block[begin:end]


def weights(student=False):
    from ..frontier import yv2
    from ..models import FILES

    root = ROOT / "data/selective/compact"
    paths = {
        **FILES,
        **yv2.models(),
        "check": root / "check.onnx",
        "full": root / "full.onnx",
    }
    if student:
        paths["slim1"] = root / "slim1.onnx"
    return paths


def catalog(student=False):
    from experiments.adapt.core import layout

    from ..models import family

    idx = {}
    for source, path in weights(student).items():
        k = "slim1" if source in ("check", "full") else source
        f = k if k in ("yv2", "slim1") else family(k).lower()
        sig = signature(parse(path.read_bytes()))
        entry = (k, f, layout(k))
        if idx.setdefault(sig, entry) != entry:
            raise ValueError("Incompatible models share a signature")
    return idx


def _module(path, original, replacement):
    s = path.read_text()
    if s.count(original) != 1:
        raise ValueError(f"Unexpected imports in {path.name}")
    return s.replace(original, replacement)


def modules(index):
    from experiments.l4 import anchors, distance, distribution
    from experiments.l4.registry import ADAPTERS

    aliases = {k: m.__name__.rsplit(".", 1)[-1] for k, m in ADAPTERS.items()}
    dfl = {k: (None, None, v[2]) for k, v in distribution.ASSETS.items()}
    np = "import numpy as np\n"
    nh = "from onnx import numpy_helper as nh\n"
    sc = "from scipy.special import expit, logit, softmax\n"
    lru = "from functools import lru_cache\n"
    modules = {
        "__init__": "",
        "schema": (HERE / "schema.py").read_text(),
        "runtime": (HERE / "runtime.py").read_text(),
        "cert": _module(
            SELECTIVE / "cert.py",
            "from experiments.adapt import prior, project",
            "from . import prior, project",
        ),
        "cert_compact": (SELECTIVE / "cert_compact.py").read_text(),
        "cert_yv2": _module(
            SELECTIVE / "cert_yv2.py", "from .frontier import yv2", "from . import yv2"
        ),
        "prior": np
        + nh
        + sc
        + select(ADAPT / "prior.py", "_Y5 _Y7 _edges _product _linear _distances _yu"),
        "anchors": np
        + "from onnx import numpy_helper\nfrom .prior import _Y5,_Y7\n"
        + f'HEAD={anchors.HEAD!r}\nFILES=HEAD\nANCHORS=_Y5.astype("f")\nY7=_Y7.astype("f")\nSCALE=np.array([8,16,32],"f")\nPOINT={float(anchors.POINT)!r}\n'
        + select(L4 / "anchors.py", "anchors_for tangent _branches"),
        "distance": np
        + nh
        + f"PIVOT={float(distance.PIVOT)!r}\nKEYS={distance.KEYS!r}\nSHARED={distance.SHARED!r}\n"
        + select(L4 / "distance.py", "_rule _transforms _heads"),
        "distribution": np
        + f'ASSETS={dfl!r}\nBINS=np.arange(16,dtype="d")\n'
        + select(L4 / "distribution.py", "_bias"),
        "exponential": "",
        "project": np
        + sc
        + lru
        + "from . import anchors, distance, distribution, exponential\n"
        + "ADAPTERS={"
        + ",".join(f"{k!r}:{v}" for k, v in aliases.items())
        + "}\n"
        + select(L4 / "recipes.py", "recipe")
        + select(
            ADAPT / "project.py",
            "K NODES _rule _solve _anchor_projection _anchor_map _dfl_prior _basis _dfl_transform _dfl_map _exp_projection make_ops",
        ),
        "yv2": np
        + sc
        + nh
        + lru
        + "from .project import _anchor_projection\nfrom .six import PIVOT\n"
        + select(FRONTIER / "yv2.py", "STRIDES ANCHORS KEYS check_layout _affine")
        + extract_fold(
            FRONTIER / "yv2.py", "compile_model", "    check_layout(m)", "rewrite"
        ),
        "six": np
        + sc
        + nh
        + select(FRONTIER / "six.py", "LOW PIVOT mix fold")
        + extract_fold(FRONTIER / "six.py", "compile_model", "    params =", "rewrite")
        + extract_fold(
            FRONTIER / "yakhyo.py", "compile_model", "    params =", "scrfd"
        ),
        "readout": np
        + nh
        + "from . import project\n"
        + select(L4 / "convert.py", "transform")
        + extract_fold(
            SELECTIVE / "target.py", "compile_graph", "    params =", "slim"
        ),
        "catalog": "LAYOUTS=" + repr(dict(sorted(index.items()))) + "\n",
    }
    return modules


def build(student=False):
    # The graph index contains no source paths, coefficient bank or learned values.
    idx = catalog(student)
    modules_ = modules(idx)
    files = {
        "__main__.py": "from facecert.runtime import main\nraise SystemExit(main())\n"
    }
    files.update({"facecert/" + k + ".py": s for k, s in modules_.items()})
    # Identify the exact source bundle, excluding the self-referential stamp.
    stamp = hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    files["facecert/stamp.py"] = f"CODE_SHA256 = {stamp!r}\n"
    for name, s in files.items():
        compile(s, name, "exec")
        if any(
            q in s
            for q in [
                "from experiments.",
                "import experiments.",
                "onnxruntime",
                "http://",
                "https://",
                "bank.json",
            ]
        ):
            raise ValueError(f"External dependency in {name}")
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    with ZipFile(TOOL, "w", ZIP_DEFLATED) as archive:
        for name, s in sorted(files.items()):
            info = ZipInfo(name, (2026, 12, 20, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            archive.writestr(info, s.encode(), compress_type=ZIP_DEFLATED)
    summary = {
        "sha256": hashlib.sha256(TOOL.read_bytes()).hexdigest(),
        "code_sha256": stamp,
        "bytes": TOOL.stat().st_size,
        "layouts": len(idx),
        "keys": sorted({row[0] for row in idx.values()}),
        "modules": {
            k: hashlib.sha256(s.encode()).hexdigest() for k, s in sorted(files.items())
        },
    }
    (OUT / "bundle.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        "Portable package",
        summary["sha256"],
        summary["bytes"],
        "bytes",
        len(idx),
        "layouts",
    )
    return summary


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--student", action="store_true")
    build(p.parse_args().student)
