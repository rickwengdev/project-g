"""Run previously committed programs and a separately auditable continuation."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from experiments.selective import runtime

from ... import cloud
from ...common import HERE, digest, read, save
from . import extended, launch, report

PLAN = launch.PATH / "directed_plan.json"
LOCK = launch.REPORT / "directed_lock.json"
COMPARISONS = ("udfc", "naive_half", "quadratic_half")
PRIMARY_OUTPUTS = ("trial.zip", "extra.zip")
SUPPORT_OUTPUTS = ("direction.zip",)


def support():
    files = {
        "semantic.py": (HERE / "semantic.py").read_bytes(),
        "directed_remote.py": (launch.PATH / "directed_remote.py").read_bytes(),
    }
    for k, s in files.items():
        compile(s, k, "exec")
    return files


def design():
    extended.check()
    return {
        "plan": read(PLAN),
        "prior": digest(extended.LOCK),
        "main": digest(launch.LOCK),
        "inputs": {k: hashlib.sha256(t).hexdigest() for k, t in support().items()},
        "host": digest(__file__),
        "control": list(COMPARISONS),
    }


def packages(folder, datasets):
    first = {**launch.files(), **extended.extra_files()}
    second = support()
    if set(first) & set(second):
        raise ValueError("Companion would overwrite the primary files")
    runtime.pack(folder, first, ["both.py", *datasets], 11000, ("scipy>=1.13",))
    add = folder / "substudy"
    add.mkdir(mode=0o700)
    runtime.pack(add, second, ["directed_remote.py"], 5500, ("scipy>=1.13",))


def collect(folder):
    if design() != read(LOCK):
        raise ValueError("Trace mismatch")
    folder = Path(folder).resolve()
    if not folder.is_relative_to(cloud.DATA.resolve()):
        raise ValueError("Unknown job")
    extended.collect(folder)
    with ZipFile(folder / "substudy/job.zip") as z:
        if set(z.namelist()) != set(support()) or not all(
            z.read(k) == v for k, v in support().items()
        ):
            raise ValueError("Wrong continuation")
    path = folder / "substudy/direction.zip"
    with ZipFile(path) as z:
        q = json.loads(z.read("record.json"))
        prior = read(launch.REPORT / ("controls_" + folder.name + ".json"))["record"]
        if (
            q["prior"] != digest(folder / "extra.zip")
            or q["solver"] != digest(HERE / "semantic.py")
            or q["worker"] != digest(launch.PATH / "directed_remote.py")
        ):
            raise ValueError("Input study changed")
        for domain in launch.PANELS:
            names = {}
            for k in launch.NETS:
                filename = "direction_" + domain + "_" + k + ".npz"
                if filename not in q["files"]:
                    continue
                for arm in ("analytic", "udfc"):
                    if q["models"][k][arm] != prior["models"][k]["weights"][arm]:
                        raise ValueError("Projection mismatch")
                blob = z.read(filename)
                if hashlib.sha256(blob).hexdigest() != q["files"][filename]:
                    raise ValueError("Wrong archive hash")
                with (
                    np.load(io.BytesIO(blob)) as payload,
                    np.load(launch.ROOT / prior["scores"][domain + "/" + k]) as before,
                ):
                    a, b = payload["top1"], before["top1"]
                    if (
                        a.shape != (len(b), 7)
                        or not np.isin(a, [0, 1]).all()
                        or not np.isfinite(payload["mse"]).all()
                    ):
                        raise ValueError("Invalid comparison outputs")
                    for arm in ("original", "analytic", "udfc"):
                        np.testing.assert_array_equal(
                            a[:, q["arms"].index(arm)], b[:, prior["arms"].index(arm)]
                        )
                local = launch.ROOT / filename
                if not local.exists():
                    local.write_bytes(blob)
                names[filename] = q["files"][filename]
                if digest(local) != names[filename]:
                    raise ValueError("Conflicting continuation evidence")
            if len(names) == len(launch.NETS):
                save(
                    launch.ROOT / ("direction_" + domain + ".json"),
                    {"job": folder.name, "files": names, "lock": digest(LOCK)},
                    once=True,
                )
                print("verified", domain, "classifier directions", flush=True)
        save(
            launch.REPORT / ("direction_" + folder.name + ".json"),
            {
                "record": q,
                "archive": digest(path),
                "lock": digest(LOCK),
                "packet": digest(folder / "substudy/job.zip"),
            },
            once=True,
        )


def summary():
    if design() != read(LOCK):
        raise ValueError("Protocol drift")
    draws = np.random.default_rng(read(PLAN)["seed"]).multinomial(
        1000, np.full(1000, 0.001), 10000
    )
    w = np.vstack([np.ones(1000), draws])
    samples = {6: [], 8: []}
    observations = {}
    for domain in launch.PANELS:
        meta = read(launch.ROOT / ("direction_" + domain + ".json"))
        config = read(launch.REPORT / ("direction_" + meta["job"] + ".json"))
        if config["lock"] != digest(LOCK) or any(
            digest(launch.ROOT / f) != h for f, h in meta["files"].items()
        ):
            raise ValueError("Stale observations")
        arms = config["record"]["arms"]
        with np.load(launch.ROOT / (domain + "_metadata.npz")) as z:
            labels = z["labels"]
        denominator = w @ np.bincount(labels, minlength=1000)
        total = np.zeros((len(labels), len(arms)))
        observations[domain] = {}
        for j, k in enumerate(launch.NETS, 1):
            with np.load(launch.ROOT / ("direction_" + domain + "_" + k + ".npz")) as z:
                hits = z["top1"]
                total += hits
            observations[domain][k] = dict(
                zip(arms, (100 * hits.mean(0)).tolist(), strict=True)
            )
            if j in samples:
                samples[j].append(
                    (100 / j)
                    * (w @ report.sample_numerator(labels, total))
                    / denominator[:, None]
                )
    result = {}
    for n, banks in samples.items():
        z = np.mean(banks, axis=0)
        row = {}
        for a in arms:
            if a == "half":
                continue
            gap = z[:, arms.index("half")] - z[:, arms.index(a)]
            q = np.quantile(gap[1:], [0.025, 0.975, 0.05 / 3])
            row[a] = {
                "difference": float(gap[0]),
                "ci95": q[:2].tolist(),
                "lower3": float(q[2]),
                "pass": bool(q[2] > 0) if n == 6 and a in COMPARISONS else None,
            }
        result[str(n)] = {
            "mean": dict(zip(arms, z[0].tolist(), strict=True)),
            "contrasts": row,
        }
    save(
        launch.REPORT / "directed_result.json",
        {
            "groups": result,
            "scores": observations,
            "lock": digest(LOCK),
            "scope": "Supplementary classifier-aware projection selected in earlier MatchedFrequency diagnostics. Each panel is evaluated on exactly the same samples and checkpoint masks as the original analytic tests. No independence across these replays.",
        },
        once=True,
    )
    print("additional", result["6"], flush=True)


def run(datasets):
    if design() != read(LOCK):
        raise ValueError("Protocol drift")
    selected = [
        d for d in datasets if not (launch.ROOT / ("direction_" + d + ".json")).exists()
    ]
    if not selected:
        return
    if not set(selected) <= set(launch.PANELS) or len(selected) != len(set(selected)):
        raise ValueError("Unknown test")
    folder = cloud.DATA / "jobs" / ("delta-direction-" + str(int(time.time())))
    folder.mkdir(mode=0o700, parents=True)
    packages(folder, selected)
    print("paired stages", folder, flush=True)
    error = cloud.run(
        folder,
        folder.name,
        PRIMARY_OUTPUTS,
        11000,
        continuation=(SUPPORT_OUTPUTS, 5500),
    )
    collect(folder)
    if error:
        raise error


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        if launch.ROOT.exists() or LOCK.exists():
            raise ValueError("Measurements already available")
        save(LOCK, design(), once=True)
    elif sys.argv[1] == "run":
        run(sys.argv[2:] or launch.PANELS)
    elif sys.argv[1] == "ingest":
        collect(sys.argv[2])
    elif sys.argv[1] == "summary":
        report.main()
        extended.analyze()
        summary()
    else:
        raise ValueError("Unknown operation")
