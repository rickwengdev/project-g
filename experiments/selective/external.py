"""Supplementary 24G studies, independent of the prespecified 27-checkpoint family voting."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import onnx

from experiments.budget.study import inspect
from experiments.colab.benchmark import wider_images
from experiments.direction.verify_results import direct
from experiments.frontier.paired import sample
from experiments.frontier.wider_ap import LEVELS, evaluate
from experiments.l4.build import audit
from experiments.l4.common import finish

from . import cert_yv2, target
from .cohorts import panels
from .common import HERE, digest, save
from .decision import LOCK, METHODS
from .frontier import public
from .score import distribution, interval, weights

REPORT = target.REPORT
WORK = target.WORK


def arm_file(k, arm):
    dest = WORK / k / (arm + ".onnx")
    return target.src(k) if arm == "base" else dest


def make(k):
    notice = REPORT / k / "lock.json"
    if notice.exists():
        raise FileExistsError(notice)
    original = target.src(k)
    if k == "yv2":
        proof = cert_yv2
    else:
        from . import cert_compact as proof
    m = onnx.load(original)
    t, c = proof.propose(k, m)
    if not proof.verify(k, m, t, c):
        raise ValueError("Certificate rejected")
    save(REPORT / k / "cert.json", c)
    entry = {
        "case": k,
        "prior_main": digest(LOCK),
        "main_panel_sha": digest(panels.LOCK),
        "before": inspect(original),
        "scope": "Supplementary diagnostic only. Never count as a vote in the primary experiment.",
        "files": {
            p.name: digest(p)
            for p in [HERE / "external.py", HERE / "target.py", Path(proof.__file__)]
        },
    }
    if k == "yv2":
        entry["note"] = (
            "WIDER original score already known; train_v2 and FDDB membership unresolved. External validation cannot eliminate this risk."
        )
    for a in METHODS:
        meta = REPORT / k / (a + ".json")
        v = json.loads(meta.read_text())
        if a != "cert" and v != target.fit(k, a):
            raise ValueError("Unexpected calibration")
        theta = np.array(v["theta"], "d")
        file = target.compile_graph(k, theta, arm_file(k, a))
        changes = audit(original, file) if theta.any() else []
        score = inspect(file)
        for field in ["nodes", "conv", "matmul", "total_mac", "conv_mac", "matmul_mac"]:
            if entry["before"][field] != score[field]:
                raise ValueError(field)
        entry[a] = {
            "cost": score,
            "theta": theta.tolist(),
            "raw": v["raw"],
            "receipt": digest(meta),
            "changes": changes,
            "refused": not bool(theta.any()),
        }
    if score["total_mac"] > 24_000_000_000:
        raise ValueError("Above engineering budget")
    save(notice, entry)
    print("Locked supplement", k, digest(notice), flush=True)


def verify(k):
    notice = REPORT / k / "lock.json"
    entry = json.loads(notice.read_text())
    if (
        digest(LOCK) != entry["prior_main"]
        or digest(panels.LOCK) != entry["main_panel_sha"]
    ):
        raise ValueError("Wrong study")
    if entry["before"]["sha256"] != digest(target.src(k)):
        raise ValueError(k)
    for path, val in entry["files"].items():
        if digest(HERE / path) != val:
            raise ValueError(path)
    for a in METHODS:
        if digest(REPORT / k / (a + ".json")) != entry[a]["receipt"]:
            raise ValueError(a)
        x = target.src(k) if entry[a]["refused"] else arm_file(k, a)
        if digest(x) != entry[a]["cost"]["sha256"]:
            raise ValueError(x)
    return entry


def output_path(k, s):
    return WORK / k / f"infer_{s}.npz"


def collect(k):
    entry = verify(k)
    base = target.capture(k)
    mods = {
        a: target.capture(k, arm_file(k, a)) for a in METHODS if not entry[a]["refused"]
    }
    print("Loaded", k, list(mods), flush=True)
    for s in ["wider", *panels.SPLITS]:
        f = output_path(k, s)
        if f.with_suffix(".ok").exists():
            continue
        images = wider_images() if s == "wider" else panels.images(s)
        start = perf_counter()
        names = []
        parts = {a: [] for a in ["base", *METHODS, "raw"]}
        for i, (name, img) in enumerate(images):
            x = base(img)
            parts["raw"].append(x)
            parts["base"].append(finish(target.replay(k, x))[:, :5])
            for a in METHODS:
                if a in mods:
                    raw = mods[a](img)
                    parts[a].append(finish(target.replay(k, raw))[:, :5])
                else:
                    parts[a].append(parts["base"][-1])
            names.append(name)
            if i and i % 500 == 0:
                print(k, s, i, round(perf_counter() - start, 2), flush=True)
        if len(names) != (3226 if s == "wider" else len(panels.table(s))):
            raise ValueError(s)
        out = {"ids": names}
        for arm, rows in parts.items():
            out[arm] = np.vstack(rows)
            out[arm + "_counts"] = list(map(len, rows))
        with f.with_suffix(".work").open("wb") as stream:
            np.savez(stream, **out)
        f.with_suffix(".work").replace(f)
        f.with_suffix(".ok").write_text(
            digest(REPORT / k / "lock.json") + " " + digest(f)
        )
        print(k, s, "done", round(perf_counter() - start, 2), flush=True)


def load(k, s):
    f = output_path(k, s)
    if f.with_suffix(".ok").read_text() != digest(
        REPORT / k / "lock.json"
    ) + " " + digest(f):
        raise ValueError("Prediction mismatch")
    with np.load(f, allow_pickle=False) as z:
        names = z["ids"].tolist()

        def unpack(a):
            return dict(
                zip(names, np.split(z[a], z[a + "_counts"][:-1].cumsum()), strict=True)
            )

        return {a: unpack(a) for a in ("base", *METHODS, "raw")}


def evaluate_case(k):
    entry = verify(k)
    panels_out = {}
    for s in ["wider", *panels.SPLITS]:
        y = load(k, s)
        raw = y.pop("raw")
        table = {}
        w = weights(61 if s == "wider" else len(raw))
        gt = panels.ground_truth(s) if s != "wider" else None
        for a in ["base", *METHODS, *[a + "_raw" for a in METHODS]]:
            if a in y:
                pred = y[a]
            else:
                theta = np.asarray(entry[a[:-4]]["raw"])
                pred = {
                    name: finish(target.replay(k, x, theta))[:, :5]
                    for name, x in raw.items()
                }
            if s == "wider":
                points = evaluate(pred)
                strict = evaluate(pred, min_iou=0.75)
                draws = sample(pred, w)
                np.testing.assert_allclose(
                    draws[0], [points[l] for l in LEVELS], rtol=0, atol=1.0e-9
                )
                levels = LEVELS
                diag = public.display(pred)
                if a == "base" and k == "yv2":
                    frontier = json.loads(public.report_path("yv2").read_text())[
                        "nominal"
                    ]["AP50"]
                    np.testing.assert_allclose(
                        list(points.values()),
                        [frontier[l] for l in levels],
                        rtol=0,
                        atol=0.0002,
                    )
            else:
                diag = direct(pred, gt)
                draws = distribution(pred, gt, w)[:, None]
                np.testing.assert_allclose(
                    draws[0, 0], diag["ap50"], rtol=0, atol=1.0e-9
                )
                points = {"overall": diag["ap50"]}
                strict = {"overall": float(distribution(pred, gt, threshold=0.75)[0])}
                levels = ("overall",)
            if a == "base":
                base = draws
            row = {
                "ap50": points,
                "ap75": strict,
                "delta": {
                    l: interval(100 * (draws[:, i] - base[:, i]))
                    for i, l in enumerate(levels)
                },
                "diagnostic": diag,
                "kept": sum(map(len, pred.values())),
            }
            if a in METHODS:
                theta = np.array(entry[a]["theta"])
                recon = {
                    name: finish(target.replay(k, x, theta))[:, :5]
                    for name, x in raw.items()
                }
                point2 = (
                    evaluate(recon)
                    if s == "wider"
                    else {"overall": direct(recon, gt)["ap50"]}
                )
                row["replay_max_pp"] = max(
                    abs(point2[l] - points[l]) * 100 for l in levels
                )
            table[a] = row
        panels_out[s] = table
        print(
            k,
            s,
            {
                a: [round(100 * z, 4) for z in row["ap50"].values()]
                for a, row in table.items()
            },
            flush=True,
        )
        save(REPORT / k / "progress.json", panels_out)
    save(
        REPORT / k / "evaluation.json",
        {"lock": digest(REPORT / k / "lock.json"), "panels": panels_out},
    )


if __name__ == "__main__":
    k = sys.argv[1]
    for step in sys.argv[2:]:
        {"seal": make, "capture": collect, "score": evaluate_case}[step](k)
