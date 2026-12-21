"""Companion control trials in the same Colab runtime as the parent computation."""

from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from ... import cloud
from ...common import HERE, digest, read, save
from . import launch, report

LOCK = launch.REPORT / "controls_lock.json"
PLAN = launch.PATH / "control_plan.json"
PRIMARY = (("analytic", "udfc", 6), ("analytic", "udfc_ridge", 6), ("joint", "mean", 8))


def extra_files():
    assets = {
        k: (launch.PATH / k).read_bytes()
        for k in ("sidecar.py", "both.py", "controls.py")
    }
    assets["ambiguity.py"] = (HERE / "ambiguity.py").read_bytes()
    if set(assets) & set(launch.files()):
        raise ValueError("Input modification")
    for name, raw in assets.items():
        compile(raw, name, "exec")
    return assets


def definition():
    return {
        "plan": read(PLAN),
        "parent": digest(launch.LOCK),
        "primary": [list(p) for p in PRIMARY],
        "files": {k: hashlib.sha256(a).hexdigest() for k, a in extra_files().items()},
        "host": digest(__file__),
        "decoder": digest(launch.__file__),
    }


def check():
    launch.check()
    if read(LOCK) != definition():
        raise ValueError("Different follow-up")


def collect(folder):
    check()
    folder = Path(folder).resolve()
    if not folder.is_relative_to(cloud.DATA.resolve()):
        raise ValueError("Bad study path")
    launch.extract(folder, companion=extra_files())
    with ZipFile(folder / "extra.zip") as z:
        if "extra.json" not in z.namelist():
            raise ValueError("Incomplete control study")
        info = json.loads(z.read("extra.json"))
        if (
            info["primary"] != digest(folder / "trial.zip")
            or info["worker"] != read(LOCK)["files"]["sidecar.py"]
            or info["engine"] != read(LOCK)["files"]["controls.py"]
        ):
            raise ValueError("Changed estimator")
        old = read(launch.REPORT / (folder.name + ".json"))["info"]
        for domain, record in old["data"].items():
            if not all(domain + "/" + k in info["scores"] for k in launch.NETS):
                continue
            files = {}
            for k in launch.NETS:
                name = info["scores"][domain + "/" + k]
                if name != f"extra_{domain}_{k}.npz":
                    raise ValueError("Bad output")
                b = z.read(name)
                if hashlib.sha256(b).hexdigest() != info["files"][name]:
                    raise ValueError("Changed output")
                files[name] = info["files"][name]
                with (
                    np.load(io.BytesIO(b)) as arr,
                    np.load(launch.ROOT / (domain + "_" + k + ".npz")) as pm,
                ):
                    f = arr["top1"]
                    if (
                        not np.isin(f, [0, 1]).all()
                        or f.shape != (record["retained"], 10)
                        or not np.isfinite(arr["mse"]).all()
                    ):
                        raise ValueError("Unexpected prediction set")
                    flags = pm["flags"]
                    for a in ("original", "linear", "analytic"):
                        np.testing.assert_array_equal(
                            f[:, info["arms"].index(a)],
                            flags[:, old["arms"].index(a), 0],
                        )
                    for a in ("linear", "analytic"):
                        if (
                            old["models"][k]["pure"][a]
                            != info["models"][k]["weights"][a]
                        ):
                            raise ValueError("Model mismatch")
                out = launch.ROOT / name
                if not out.exists():
                    out.write_bytes(b)
                if digest(out) != files[name]:
                    raise ValueError("Refusing to overwrite")
            save(
                launch.ROOT / ("extra_" + domain + ".json"),
                {"job": folder.name, "lock": digest(LOCK), "files": files},
                once=True,
            )
            print("verified", domain, "additional equations", flush=True)
        save(
            launch.REPORT / ("controls_" + folder.name + ".json"),
            {
                "lock": digest(LOCK),
                "record": info,
                "archive": digest(folder / "extra.zip"),
            },
            once=True,
        )


def analyze():
    check()
    w = np.random.default_rng(read(PLAN)["seed"]).multinomial(
        1000, np.full(1000, 0.001), 10000
    )
    w = np.vstack([np.ones(1000), w])
    samples = {6: [], 8: []}
    models = {}
    scores = {}
    for domain in launch.PANELS:
        meta = read(launch.ROOT / ("extra_" + domain + ".json"))
        new = read(launch.REPORT / ("controls_" + meta["job"] + ".json"))["record"]
        if meta["lock"] != digest(LOCK) or any(
            digest(launch.ROOT / k) != h for k, h in meta["files"].items()
        ):
            raise ValueError("Unverified inputs")
        arms = new["arms"]
        with np.load(launch.ROOT / (domain + "_metadata.npz")) as z:
            y = z["labels"]
        models[domain] = {}
        denom = w @ np.bincount(y, minlength=1000)
        hits = np.zeros((len(y), len(arms)))
        scores[domain] = {}
        for j, k in enumerate(launch.NETS, 1):
            with np.load(launch.ROOT / ("extra_" + domain + "_" + k + ".npz")) as p:
                u = p["top1"]
                hits += u
            models[domain][k] = dict(zip(arms, (100 * u.mean(0)).tolist(), strict=True))
            if j in samples:
                if j == 6 and not all(
                    new["models"][m]["control"]["input_type"] == "batchnorm"
                    for m in launch.NETS[:6]
                ):
                    raise ValueError("Wrong reference group")
                raw = (
                    (100 / j) * (w @ report.sample_numerator(y, hits)) / denom[:, None]
                )
                samples[j].append(raw)
                scores[domain][str(j)] = dict(zip(arms, raw[0].tolist(), strict=True))
    out = {}
    for n, t in samples.items():
        x = np.mean(t, axis=0)
        row = {}
        for a, b in [
            *[(a, b) for a, b, m in PRIMARY if n == m],
            ("analytic", "original"),
            ("analytic", "linear"),
            ("analytic", "quadratic"),
            ("mean", "analytic"),
            ("uncertain", "joint"),
            ("analytic", "neighbor"),
        ]:
            delta = x[:, arms.index(a)] - x[:, arms.index(b)]
            q = np.quantile(delta[1:], [0.025, 0.975, 0.05 / 3])
            row[a + "-" + b] = {
                "pp": float(delta[0]),
                "ci95": q[:2].tolist(),
                "lower3": float(q[2]),
                "pass": bool(q[2] > 0) if (a, b, n) in PRIMARY else None,
            }
        out[str(n)] = {
            "mean": dict(zip(arms, x[0].tolist(), strict=True)),
            "comparisons": row,
        }
    save(
        launch.REPORT / "controls_result.json",
        {
            "study": digest(LOCK),
            "scores": scores,
            "models": models,
            "groups": out,
            "scope": "The UDFC comparison uses six BN models and the original structured masks, not their model selection or full pipeline. Same three data panels and frozen main study outputs.",
        },
        once=True,
    )
    print(
        "control conclusions",
        [(a, b, out[str(n)]["comparisons"][a + "-" + b]) for a, b, n in PRIMARY],
        flush=True,
    )


def run(requested):
    check()
    keys = [
        k for k in requested if not (launch.ROOT / ("extra_" + k + ".json")).exists()
    ]
    if not keys:
        return
    if len(set(keys)) != len(keys) or not set(keys) <= set(launch.PANELS):
        raise ValueError(keys)
    packet = {**launch.files(), **extra_files()}
    job = cloud.launch(
        "formula",
        packet,
        ["both.py", *keys],
        ["trial.zip", "extra.zip"],
        11000,
        packages=("scipy>=1.13",),
    )
    collect(job)


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        launch.check()
        if LOCK.exists() or launch.ROOT.exists():
            raise ValueError("Prior result")
        save(LOCK, definition(), once=True)
    elif sys.argv[1] == "run":
        run(sys.argv[2:] or launch.PANELS)
    elif sys.argv[1] == "summary":
        report.main()
        analyze()
    elif sys.argv[1] == "ingest":
        collect(sys.argv[2])
    else:
        raise ValueError("Command expected")
