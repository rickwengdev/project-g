"""Vendor only the pure numerical parts of the frozen adapters into a portable zip."""

import ast
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from experiments.l4 import anchors, distance, distribution
from experiments.l4.common import save
from experiments.l4.convert import load, signature
from experiments.l4.registry import ADAPTERS, family

from .build import verify
from .core import BASE, DIRECT, FILES, HERE, ORIGINAL, OUT, layout

PREV = HERE.parent / "l4"


def select(path, functions):
    text = path.read_text()
    lines = text.splitlines()
    defs = {f.name: f for f in ast.parse(text).body if isinstance(f, ast.FunctionDef)}
    out = ""
    for key in functions:
        node = defs[key]
        i = min([node.lineno] + [d.lineno for d in node.decorator_list])
        out += "\n" + "\n".join(lines[i - 1 : node.end_lineno]) + "\n"
    return out


def contents(index):
    aliases = {k: v.__name__.split(".")[-1] for k, v in ADAPTERS.items()}
    dfl = {k: (None, None, v[2]) for k, v in distribution.ASSETS.items()}
    z = {
        "convert.py": (HERE / "standalone.py").read_text(),
        "layouts.json": json.dumps(index, separators=(",", ":")),
        "README.md": (HERE / "PORTABLE.md").read_text(),
        "bank.json": (OUT / "bank.json").read_text(),
        "requirements.txt": "numpy==2.2.6\nscipy==1.18.1\nonnx==1.24.0\n",
    }
    modules = {
        "__init__": "",
        "prior": (HERE / "prior.py").read_text(),
        "rules": (HERE / "rules.py").read_text(),
        "readout": "import numpy as np\nimport onnx,hashlib,json\nfrom onnx import numpy_helper as nh\n"
        + select(PREV / "convert.py", ["load", "signature", "transform"]),
        "anchors": "import numpy as np\nfrom onnx import numpy_helper\nfrom scipy.special import logit\nfrom .prior import _Y5,_Y7\n"
        + f'HEAD={anchors.HEAD!r}\nFILES=HEAD\nANCHORS=_Y5.astype("f")\nY7=_Y7.astype("f")\nSCALE=np.array([8,16,32],"f")\nPOINT={float(anchors.POINT)!r}\n'
        + select(PREV / "anchors.py", ["anchors_for", "tangent", "_branches"]),
        "distance": "import numpy as np\nfrom onnx import numpy_helper as nh\n"
        + f"PIVOT={float(distance.PIVOT)!r}\nKEYS={distance.KEYS!r}\nSHARED={distance.SHARED!r}\n"
        + select(PREV / "distance.py", ["_rule", "_transforms", "_heads"]),
        "distribution": "import numpy as np\n"
        + f'ASSETS={dfl!r}\nBINS=np.arange(16,dtype="d")\n'
        + select(PREV / "distribution.py", ["_bias"]),
        "exponential": "",
        "registry": "from . import anchors, distance, distribution, exponential\n"
        + "ADAPTERS={"
        + ",".join(f"{k!r}:{v}" for k, v in aliases.items())
        + "}\n",
        "project": "import numpy as np\nfrom scipy.special import expit,logit,softmax\nfrom functools import lru_cache\nfrom . import anchors,distance,distribution,exponential\nfrom .registry import ADAPTERS\n"
        + 'K=np.arange(16,dtype="d")\nNODES,WEIGHTS=np.polynomial.legendre.leggauss(12)\n'
        + select(PREV / "recipes.py", ["recipe"])
        + select(
            HERE / "project.py",
            [
                "_rule",
                "_solve",
                "_anchor_projection",
                "_anchor_map",
                "_dfl_prior",
                "_basis",
                "_dfl_transform",
                "_dfl_map",
                "_exp_projection",
                "make_ops",
            ],
        ),
    }
    z.update({"converter_support/" + k + ".py": v for k, v in modules.items()})
    return z


def catalog(state):
    graphs = {}
    avoid = []
    for k, file in FILES.items():
        entry = state["models"][k]
        sig = signature(load(file))
        if sig in graphs:
            raise ValueError("Duplicate graph")
        graphs[sig] = {
            "key": k,
            "layout": layout(k),
            "family": family(k),
            "base": entry["before"]["sha256"],
            **{a: entry[a]["cost"]["sha256"] for a in DIRECT},
        }
        avoid.extend(graphs[sig][a] for a in DIRECT)
    for g in json.loads((OUT.parent / "l4/layouts.json").read_text())[
        "graphs"
    ].values():
        avoid.extend(g[a] for a in ("zero", "shift", "few16") if a in g)
    return {
        "graphs": graphs,
        "already_transformed": avoid,
        "family": {k: family(k) for k in ORIGINAL},
    }


def run():
    state = verify()
    idx = catalog(state)
    save(OUT / "layouts.json", idx)
    kit = BASE / "output/adapt/weight-transfer.zip"
    kit.parent.mkdir(exist_ok=True, parents=True)
    files = contents(idx)
    with ZipFile(kit, "w", ZIP_DEFLATED) as z:
        for name, s in sorted(files.items()):
            info = ZipInfo(name, (2026, 12, 21, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            z.writestr(info, s.encode(), compress_type=ZIP_DEFLATED)
    tests = {}
    with tempfile.TemporaryDirectory() as d, ZipFile(kit) as z:
        for name in files:
            file = Path(d) / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(z.read(name))
        for mode in ("adapt", "pure"):
            if mode == "pure":
                (Path(d) / "bank.json").rename(Path(d) / "unused.json")
            code = """from convert import compile_bytes
import json,sys,hashlib
x=json.loads(sys.stdin.read())
for k,p in x.items():
    blob,r=compile_bytes(p,sys.argv[1])
    assert r['measured'] and r['output_sha256']==hashlib.sha256(blob).hexdigest()
    print(k,r['output_sha256'],flush=True)
"""
            results = subprocess.check_output(
                [sys.executable, "-E", "-s", "-c", code, mode],
                input=json.dumps({k: str(p) for k, p in FILES.items()}),
                text=True,
                cwd=d,
            )
            tests[mode] = dict(row.split() for row in results.splitlines())
            if tests[mode] != {
                k: e[mode]["cost"]["sha256"] for k, e in state["models"].items()
            }:
                raise ValueError(mode)
    save(
        OUT / "portable.json",
        {
            "sha256": hashlib.sha256(kit.read_bytes()).hexdigest(),
            "bytes": kit.stat().st_size,
            "verified": tests,
            "pure_without_bank": True,
        },
    )
    print("Verified", len(tests) * len(FILES), kit)


if __name__ == "__main__":
    run()
