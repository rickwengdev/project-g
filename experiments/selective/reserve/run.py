"""Dual manifest lock and deterministic reproduction of the prespecified reserve test."""

import hashlib
import json
import sys
from time import perf_counter, sleep

import numpy as np

from experiments.l4.common import finish

from .. import build, decision
from ..common import HERE, ROOT, digest, save
from ..transport import law, shift, verify
from . import panels
from . import statistics as st

WORK = ROOT / "reserve"
REPORT = panels.GATE.parent
ARMS = ("base", *st.METHODS)


def source_hashes():
    return {
        f: digest(HERE / "reserve" / f)
        for f in ("panels.py", "statistics.py", "run.py")
    }


def state():
    original = build.verify()
    transport = json.loads(verify.LOCK.read_text())
    if (
        transport["main"] != digest(decision.LOCK)
        or transport["files"] != verify.source_hashes()
        or transport["eligible"] != original["eligible"]
        or (*decision.METHODS, *verify.STUDIES) != st.METHODS
    ):
        raise ValueError("Unexpected replication specification")
    verify.verify_entries(transport["models"])
    return transport


def controls(k):
    all_coeff = {}
    for a in verify.STUDIES:
        r = json.loads(verify.receipt(k, a).read_text())
        b = np.asarray(r["coeff"], "d")
        all_coeff[a + "_raw"] = np.asarray(r["raw"], "d")
        all_coeff[a + "_x"] = b * np.array([1, 0])[None, :, None]
        all_coeff[a + "_y"] = b * np.array([0, 1])[None, :, None]
        all_coeff[a + "_inverse"] = -b
        if "naive" in r:
            all_coeff[a + "_naive"] = np.asarray(r["naive"], "d")
    return all_coeff


def seal():
    if panels.GATE.exists() or WORK.exists() or (REPORT / "evaluation.json").exists():
        raise FileExistsError("A previous confirmation run already exists")
    proof = state()
    test = json.loads((verify.REPORT / "roundtrip.json").read_text())
    if (
        not test["pass"]
        or test["files"] != verify.source_hashes()
        or test["test"] != digest(HERE / "transport/roundtrip.py")
        or set(test["cases"]) != set(proof["models"])
    ):
        raise ValueError("Missing counterfactual stress test")
    if (
        digest(panels.LOCK) != panels.EXPECTED
        or digest(panels.MAIN_LOCK) != panels.EXPECTED_MAIN
    ):
        raise ValueError("Prior data lock mismatch")
    if not all(list(controls(k)) == list(controls("y5s")) for k in proof["models"]):
        raise ValueError("Asymmetric controls")
    study = {
        "reserve": panels.EXPECTED,
        "main": panels.EXPECTED_MAIN,
        "transport": digest(verify.LOCK),
        "stress": digest(verify.REPORT / "roundtrip.json"),
        "models": sorted(proof["models"]),
        "eligible": proof["eligible"],
        "files": source_hashes(),
        "arms": list(ARMS),
        "controls": list(controls("y5s")),
        "draws": st.N,
        "seed": st.SEED,
        "counts": panels.N_RESERVE,
        "design": "Each base and each accepted transform directly evaluated on the same images. Complete refusals are byte identities. Other controls use sparse replay, checked against compiled graphs. Paired resampling by sorted image ID; one shared draw matrix per panel. No supplementary controls vote. No research parameters change after this lock.",
        "thresholds": {
            "replication_abc": 15,
            "translation_de": 10,
            "exploratory_fg": 10,
            "extra_joint_dg": 20,
            "extra_joint_ag": 35,
        },
        "objective": "Each method needs simultaneous lower AP50 bounds above zero on all domains, majority families with strictly positive changes on each, strictly more than half of eligible weights active, and AP75 delta at least -1 pp on each.",
    }
    save(panels.GATE, study)
    print("Reserve sealed", digest(panels.GATE), flush=True)


def opened():
    plan = json.loads(panels.GATE.read_text())
    if (
        plan["files"] != source_hashes()
        or plan["transport"] != digest(verify.LOCK)
        or plan["stress"] != digest(verify.REPORT / "roundtrip.json")
        or plan["reserve"] != panels.EXPECTED
        or plan["main"] != panels.EXPECTED_MAIN
        or plan["arms"] != list(ARMS)
        or plan["counts"] != panels.N_RESERVE
    ):
        raise ValueError("Invalid reserve plan")
    return state()


def file(k, s):
    return WORK / "predictions" / f"{k}_{s}.npz"


def complete(f, extra=""):
    p = f.with_suffix(".ok")
    if not p.exists():
        return False
    if p.read_text() != digest(panels.GATE) + " " + extra + " " + digest(f):
        raise ValueError(("Corrupted receipt", f))
    return True


def store(f, data, extra=""):
    f.parent.mkdir(parents=True, exist_ok=True)
    if f.with_suffix(".ok").exists():
        raise FileExistsError(f)
    temp = f.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez(stream, **data)
    temp.replace(f)
    f.with_suffix(".ok").write_text(digest(panels.GATE) + " " + extra + " " + digest(f))


def collect(k, e):
    pending = [s for s in st.SPLITS if not complete(file(k, s))]
    if not pending:
        return
    sources = {"base": shift.FILES[k]}
    for a in st.METHODS:
        if not e[a]["abstain"]:
            sources[a] = verify.deploy(k, a, e)
    print("start", k, list(sources), flush=True)
    nets = {a: verify.detect(k, p) for a, p in sources.items()}
    for s in pending:
        t0 = perf_counter()
        rows = {a: [] for a in ["raw", *nets]}
        names = []
        ratios = []
        for name, im in panels.images(s):
            names.append(name)
            ratios.append(640.0 / max(im.shape[:2]))
            for a, net in nets.items():
                x = net(im)
                if not np.isfinite(x).all():
                    raise ValueError("Nonfinite source")
                if a == "base":
                    rows["raw"].append(x)
                y = shift.replay(k, x)
                rows[a].append(finish(y)[:, :5])
        if len(set(names)) != panels.N_RESERVE[s] or set(names) != set(panels.table(s)):
            raise ValueError("Panel incomplete")
        out = {"keys": names, "ratios": ratios}
        for a, y in rows.items():
            out[a] = np.concatenate(y)
            out[a + "_n"] = list(map(len, y))
        store(file(k, s), out)
        print("captured", k, s, len(names), round(perf_counter() - t0, 2), flush=True)


def predictions(k, s, e):
    f = file(k, s)
    if not complete(f):
        raise FileNotFoundError(f)
    with np.load(f, allow_pickle=False) as z:
        keys = z["keys"].tolist()

        def read(a):
            return dict(
                zip(keys, np.split(z[a], z[a + "_n"][:-1].cumsum()), strict=True)
            )

        raw = read("raw")
        rates = dict(zip(keys, z["ratios"], strict=True))
        outputs = {"base": read("base")}
        for a in st.METHODS:
            outputs[a] = outputs["base"] if e[a]["abstain"] else read(a)
    return raw, rates, outputs


def evaluate(k, s, e, gt, w):
    f = WORK / "metric" / f"{k}_{s}.npz"
    h = digest(file(k, s))
    if complete(f, h):
        with np.load(f, allow_pickle=False) as z:
            return json.loads(str(z["tab"])), {k: z[k] for k in z.files if k != "tab"}
    raw, rates, pred = predictions(k, s, e)
    refused = {a: e[a]["abstain"] for a in st.METHODS}
    memo = {}

    def replay(b, legacy=False):
        if not b.any():
            return pred["base"]
        key = legacy, b.tobytes()
        if key not in memo:
            memo[key] = {
                i: finish(
                    shift.replay(k, x, b) if legacy else law.replay(k, x, rates[i], b)
                )[:, :5]
                for i, x in raw.items()
            }
        return memo[key]

    for a, b in controls(k).items():
        pred[a] = replay(b)
    tab, samples = st.pair(pred, gt, w, refused)
    for a in ARMS:
        if a == "base":
            test = {i: finish(shift.replay(k, x))[:, :5] for i, x in raw.items()}
        else:
            legacy = a in decision.METHODS
            test = replay(np.asarray(e[a]["theta" if legacy else "coeff"], "d"), legacy)
        gap = float(100.0 * (st.measure(test, gt)[0] - tab[a]["ap50"]))
        tab[a]["replay_gap_pp"] = gap
        if (a == "base" or refused[a]) and abs(gap) > 1.0e-8:
            raise ValueError("Baseline mismatch")
    store(f, {"tab": json.dumps(tab, allow_nan=False), **samples}, h)
    print(
        "scored", k, s, [round(tab[a]["delta_pp"], 4) for a in st.METHODS], flush=True
    )
    return tab, samples


def score(data, wait):
    families = {k: e["family"] for k, e in data["models"].items()}
    eligible = data["eligible"]
    all_panels = {}
    gt = {s: panels.ground_truth(s) for s in st.SPLITS}
    sampling = {}
    draws = {}
    for i, s in enumerate(st.SPLITS):
        draws[s] = st.weights(len(gt[s]), st.SEED + i)
        draws[s].flags.writeable = False
        sampling[s] = {
            "n": len(gt[s]),
            "seed": st.SEED + i,
            "id_order": hashlib.sha256("\n".join(sorted(gt[s])).encode()).hexdigest(),
            "draw_sha256": hashlib.sha256(
                draws[s].astype("<f8", copy=False).tobytes()
            ).hexdigest(),
        }
    pending = {(k, s) for k in families for s in st.SPLITS}
    items = {s: {} for s in st.SPLITS}
    samples = {s: {} for s in st.SPLITS}
    while pending:
        ready = [(k, s) for k, s in sorted(pending) if complete(file(k, s))]
        if not ready:
            if not wait:
                raise FileNotFoundError(sorted(pending))
            sleep(8)
            continue
        for k, s in ready:
            items[s][k], samples[s][k] = evaluate(
                k, s, data["models"][k], gt[s], draws[s]
            )
            pending.remove((k, s))
    for s in st.SPLITS:
        all_panels[s] = st.summary(
            dict(sorted(items[s].items())), samples[s], eligible, families
        )
    verdict = st.decision(all_panels, eligible)
    save(
        REPORT / "evaluation.json",
        {
            "lock": digest(panels.GATE),
            "sampling": sampling,
            "panels": all_panels,
            "decision": verdict,
        },
    )
    print("complete", {a: v["pass"] for a, v in verdict.items()}, flush=True)


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "seal":
        seal()
    elif action == "check":
        opened()
        manifest = panels.verify()
        print("Clean", panels.N_RESERVE)
    elif action == "capture":
        data = opened()
        order = sorted(
            data["models"], key=lambda k: data["models"][k]["before"]["total_mac"]
        )
        for k in sys.argv[2:] or order:
            collect(k, data["models"][k])
    elif action == "score":
        score(opened(), "--wait" in sys.argv)
    else:
        raise ValueError(action)
