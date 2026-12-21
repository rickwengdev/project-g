"""One joint category bootstrap for eight pre-trained models and three fixed panels."""

import csv

import numpy as np

from ...common import digest, read, save
from . import launch

PRIMARY = ("naive", "ols", "linear", "energy_ols")
DRAWS = 10000


def sample_numerator(labels, values):
    out = np.zeros((1000, values.shape[-1]), "d")
    np.add.at(out, labels, values)
    return out


def main():
    launch.check()
    plan = read(launch.LOCK)
    w = np.random.default_rng(plan["study"]["seed"]).multinomial(
        1000, np.full(1000, 0.001), DRAWS
    )
    w = np.vstack([np.ones(1000), w])
    panels = {}
    by_domain = {}
    group = []
    data_lines = []
    compilation = None
    ids = {}
    for key in launch.PANELS:
        m = read(launch.ROOT / (key + ".json"))
        r = read(launch.REPORT / (m["receipt"] + ".json"))
        if r["lock"] != digest(launch.LOCK) or m["lock"] != r["lock"]:
            raise ValueError("Protocol mismatch")
        info = r["info"]
        if compilation is None:
            compilation = info["models"]
        else:
            for k, v in compilation.items():
                if v["conditions"] != info["models"][k]["conditions"]:
                    raise ValueError("Different calibrated weights across tests")
        arms = info["arms"]
        with np.load(launch.ROOT / (key + "_metadata.npz"), allow_pickle=False) as z:
            labels = z["labels"]
            ids[key] = {bytes(t) for t in z["ids"]}
        if any(digest(launch.ROOT / f) != d for f, d in m["files"].items()):
            raise ValueError("Changed outcomes")
        totals = np.bincount(labels, minlength=1000)
        denom = w @ totals
        if denom.min() <= 0:
            raise ValueError("Undefined bootstrap sample")
        table = {}
        bit_totals = np.zeros((len(labels), len(arms)), dtype=np.int16)
        for name in launch.NETS:
            with np.load(
                launch.ROOT / (key + "_" + name + ".npz"), allow_pickle=False
            ) as pack:
                f = pack["flags"]
                e = pack["errors"]
            out = f.mean(0) * 100
            errors = e.mean(0, dtype="d")
            bit_totals += f[:, :, 0]
            table[name] = {}
            for i, arm in enumerate(arms):
                values = info["models"][name]["physical"][arm]
                table[name][arm] = {
                    **dict(zip(info["metrics"][:4], out[i].tolist(), strict=True)),
                    "mse": float(errors[i]),
                    "mac": values["mac"],
                    "parameters": values["parameters"],
                }
                data_lines.append([key, name, arm, *table[name][arm].values()])
        den = sample_numerator(labels, bit_totals)
        scores = (100 / len(launch.NETS)) * (w @ den) / denom[:, None]
        group.append(scores)
        panels[key] = {
            "summary": info["data"][key],
            "models": table,
            "mean": dict(zip(arms, scores[0].tolist(), strict=True)),
        }
        by_domain[key] = scores
    mean = np.mean(group, axis=0)

    def contrast(data, a, b):
        d = data[:, arms.index(a)] - data[:, arms.index(b)]
        lower = float(np.quantile(d[1:], 0.05 / 4))
        return {
            "difference": float(d[0]),
            "ci95": np.quantile(d[1:], [0.025, 0.975]).tolist(),
            "lower4": lower,
        }

    comparisons = {}
    for arm in arms:
        if arm == "analytic":
            continue
        item = contrast(mean, "analytic", arm)
        models = {}
        for name in launch.NETS:
            diff = [
                p["models"][name]["analytic"]["accuracy"]
                - p["models"][name][arm]["accuracy"]
                for p in panels.values()
            ]
            models[name] = float(np.mean(diff))
        pairs = list(launch.NETS)
        families = {}
        for i in range(0, len(pairs), 2):
            family = pairs[i].split("_")[0].rstrip("0123456789")
            families[family] = 0.5 * (models[pairs[i]] + models[pairs[i + 1]])
        np.testing.assert_allclose(
            np.mean(list(families.values())), item["difference"], atol=1.0e-10
        )
        omit = [(sum(families.values()) - v) / 3 for v in families.values()]
        comparisons[arm] = {
            **item,
            "primary": arm in PRIMARY,
            "pass": bool(item["lower4"] > 0) if arm in PRIMARY else None,
            "by_model": models,
            "by_family": families,
            "drop_family": [min(omit), max(omit)],
            "per_panel": {
                k: contrast(d, "analytic", arm) for k, d in by_domain.items()
            },
        }
    path = launch.REPORT / "rates.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "panel",
                "model",
                "arm",
                "top1",
                "top5",
                "agreement",
                "restricted",
                "mse",
                "mac",
                "parameters",
            ]
        )
        writer.writerows(data_lines)
    out = {
        "study": digest(launch.LOCK),
        "csv": digest(path),
        "scope": "Exact panel frequencies; equal weights over eight models and three panels. Paired draws over 1000 category IDs shared across all datasets and arms. Restricted R accuracy is secondary. Panels are not assumed to be independent samples of all possible tasks.",
        "draws": DRAWS,
        "panels": panels,
        "models": list(launch.NETS),
        "macro": dict(zip(arms, mean[0].tolist(), strict=True)),
        "repeated_pixels_between_panels": {
            a + "-" + b: len(aa & ids[b]) for a, aa in ids.items() for b in ids if a < b
        },
        "contrasts": comparisons,
        "decisions": {a: comparisons[a]["pass"] for a in PRIMARY},
    }
    save(launch.REPORT / "result.json", out, once=True)
    print("top1", out["macro"], flush=True)
    print(out["decisions"], flush=True)


if __name__ == "__main__":
    main()
