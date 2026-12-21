"""Source heads and corrections are materialized before test features are scored."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .. import solver
from ..common import HERE, digest, read, save
from . import head
from .launch import CFG, REPORT, ROOT, WEIGHTS

LOCK = REPORT / "image_lock.json"
PLAN = HERE / "vision/plan.json"
STUDENTS = tuple(WEIGHTS)
TESTS = {"c10": ["test", "test101"], "c100": ["test"]}
BUDGETS = (10, 100)
ARMS = ("base", "mean", "ball", "hull", "score_mix", "guard_mean", "guard_hull")
MEMBERS = (*ARMS, "other_three")


def pins():
    return {
        Path(p).name: digest(p)
        for p in (
            PLAN,
            CFG,
            __file__,
            solver.__file__,
            head.__file__,
            HERE / "vision/worker.py",
        )
    }


def seal():
    if LOCK.exists() or (ROOT / "c10").exists() or (ROOT / "c100").exists():
        raise ValueError("Lock must precede collection")
    save(
        LOCK,
        {
            "sources": pins(),
            "plan": read(PLAN),
            "students": STUDENTS,
            "budgets": BUDGETS,
            "arms": MEMBERS,
        },
        once=True,
    )


def sealed():
    if read(LOCK)["sources"] != pins():
        raise ValueError("Changed image operator")
    return digest(LOCK)


def acquire_tasks(task):
    folder = ROOT / task
    with np.load(folder / "labels.npz", allow_pickle=False) as z:
        counts = z["counts"].tolist()
        if "query" in z or set(z["source_ids"]) & set(z["query_ids"]):
            raise ValueError("Unexpected labels")
        labels = z["train"]
    x, q = {}, {}
    for k in STUDENTS:
        with np.load(folder / (k + ".npz"), allow_pickle=False) as z:
            features = z["features"]
            if len(features) != sum(counts):
                raise ValueError("Count drift")
            x[k] = features[: counts[0]].astype(float)
            q[k] = features[counts[0] : sum(counts[:2])].astype(float)
    return x, labels, q


def fit(task):
    lock = sealed()
    folder = ROOT / task
    files = {k: digest(folder / (k + ".npz")) for k in (*STUDENTS, "labels")}
    x, y, q = acquire_tasks(task)
    classes = 10 if task == "c10" else 100
    for n in BUDGETS:
        meta = REPORT / f"{task}_{n}_fit.json"
        if meta.exists():
            prev = read(meta)
            if prev["lock"] != lock or prev["files"] != files:
                raise ValueError("Invalid model")
            continue
        train = {k: a[: n * classes] for k, a in x.items()}
        result, evidence = head.train_all(train, y[: n * classes], q, STUDENTS, classes)
        digests = {}
        for k, arms in result.items():
            arrays = {
                name + "_" + suf: v.astype("f")
                for name, (w, b) in arms.items()
                for suf, v in (("W", w), ("b", b))
            }
            path = folder / f"head_{n}_{k}.npz"
            np.savez_compressed(path, **arrays)
            digests[k] = digest(path)
        save(
            meta,
            {
                "lock": lock,
                "files": files,
                "heads": digests,
                "evidence": evidence,
                "budget": n,
                "classes": classes,
            },
            once=True,
        )
        print(
            "fit",
            task,
            n,
            {
                k: round(v["proof"]["guard_hull"]["alpha"], 3)
                for k, v in evidence.items()
            },
            flush=True,
        )


def intervals(data, seed):
    out = {}
    k = len(data)
    rng = np.random.default_rng(seed)
    for a, b in [
        ("guard_hull", "base"),
        ("guard_hull", "guard_mean"),
        ("hull", "mean"),
        ("mean", "base"),
        ("hull", "base"),
    ]:
        d = np.stack([v[a].astype(float) - v[b] for v in data.values()])
        avg = d.mean(0)
        # Exact paired bootstrap of the macro difference; images with the
        # same delta can be pooled into a single multinomial cell.
        values, c = np.unique(avg, return_counts=True)
        draws = 100 * rng.multinomial(len(avg), c / c.sum(), 4000) @ values / len(avg)
        out[a + "_minus_" + b] = {
            "pp": float(100 * avg.mean()),
            "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
            "lower6": float(np.quantile(draws, 0.05 / 6)),
            "wins": int((d.mean(1) > 0).sum()),
            "students": k,
        }
    return out


def score(task):
    lock = sealed()
    folder = ROOT / task
    report = {}
    for n in BUDGETS:
        r = read(REPORT / f"{task}_{n}_fit.json")
        if r["lock"] != lock or any(
            digest(folder / (k + ".npz")) != v for k, v in r["files"].items()
        ):
            raise ValueError("Unbound test cache")
        with np.load(folder / "labels.npz", allow_pickle=False) as z:
            counts = z["counts"]
            repeat = z["duplicate_pixels_prev"].tolist()
            truth = {t: z[t] for t in TESTS[task]}
            reject = {t: z[t + "_repeat"] for t in TESTS[task]}
        m = {}
        for i, t in enumerate(TESTS[task], 2):
            start = int(counts[:i].sum())
            y = truth[t]
            bynet = {}
            for k in STUDENTS:
                path = folder / f"head_{n}_{k}.npz"
                if digest(path) != r["heads"][k]:
                    raise ValueError("Changed affine map")
                with np.load(folder / (k + ".npz"), allow_pickle=False) as z:
                    x = z["features"][start : start + len(y)].astype("f")
                with np.load(path, allow_pickle=False) as z:
                    bynet[k] = {a: x @ z[a + "_W"] + z[a + "_b"] for a in ARMS}
            decisions = {}
            for k, v in bynet.items():
                v["other_three"] = np.mean(
                    [z["base"] for j, z in bynet.items() if j != k], axis=0
                )
                decisions[k] = {a: z.argmax(1) == y for a, z in v.items()}
            points = {
                k: {a: float(100 * mask.mean()) for a, mask in v.items()}
                for k, v in decisions.items()
            }
            clean = {
                a: float(
                    100 * np.mean([v[a][~reject[t]].mean() for v in decisions.values()])
                )
                for a in MEMBERS
            }
            avg = {a: float(np.mean([v[a] for v in points.values()])) for a in MEMBERS}
            m[t] = {
                "n": len(y),
                "mean_pct": avg,
                "weights": points,
                "test_matches_train_or_query": int(reject[t].sum()),
                "no_pixel_overlap_mean": clean,
                "paired": intervals(decisions, 356711 + n + i),
                "overlap_counts_by_split": repeat,
            }
            print(task, n, t, {a: round(b, 3) for a, b in avg.items()}, flush=True)
        report[str(n)] = m
    save(
        REPORT / (task + "_scores.json"),
        {
            "lock": lock,
            "study": "Labelled source heads and labelled OOF interpolation; 4096 query examples without training labels; unchanged head shape. Other_three uses three different backbones.",
            "results": report,
        },
        once=True,
    )


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal()
    else:
        for d in sys.argv[1:]:
            if d not in TESTS:
                raise KeyError(d)
            fit(d)
            score(d)
