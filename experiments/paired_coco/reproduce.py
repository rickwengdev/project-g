"""Independent NumPy-only replay of sealed aggregate tables. Run from any directory."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
REPORT = HERE.parents[1] / "reports/paired_coco"
EPS = 1.0e-8


def read(file):
    return json.loads((REPORT / file).read_bytes())


def sha(path):
    return hashlib.sha256((REPORT / path).read_bytes()).hexdigest()


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-9, equal_nan=False)


def array_bank(z, tag, k, expected=None):
    buf = z.read(f"{tag}/{k}.npz")
    if expected is not None and hashlib.sha256(buf).hexdigest() != expected:
        raise ValueError("Wrong aggregate " + k)
    with np.load(io.BytesIO(buf), allow_pickle=False) as source:
        return {key: source[key] for key in source.files}


def verify_chain():
    manifest = read("aggregates.json")
    for name, file in [
        ("sha256", "aggregates.zip"),
        ("main", "result.json"),
        ("extra", "factorial.json"),
        ("bounds", "envelope.json"),
        ("code", HERE / "aggregates.py"),
    ]:
        if sha(file) != manifest[name]:
            raise ValueError(f"Changed {file}")
    design = read("design_lock.json")["design"]
    score = read("score_lock.json")
    inf = read("inference_lock.json")
    inv = read("inventory.json")
    extra = read("supplement_lock.json")
    post = read("followup_lock.json")
    for name, h in {
        **design["files"],
        **score["implementation"],
        "envelope.py": extra["method"],
        "followup.py": post["code"],
        "followup.json": post["plan"],
        "dataset.py": inv["parser"],
        "predict.py": inf["implementation"],
        "audit.py": read("audit.json")["program"],
    }.items():
        assert sha(HERE / name) == h, name
    assert extra["plan"] == read(HERE / "envelope_plan.json")
    assert read(HERE / "protocol.json") == design["plan"]
    assert (
        inf["design"]
        == score["design"]
        == inv["lock"]
        == read("downloads.json")["design"]
        == sha("design_lock.json")
    )
    assert inv["archives"] == sha("downloads.json") and inf["panels"] == score[
        "inventory"
    ] == sha("inventory.json")
    assert score["predict"] == sha("inference_lock.json")
    assert (
        post["study"]
        == extra["parent"]
        == read("result.json")["lock"]
        == sha("score_lock.json")
    )
    assert post["parent_result"] == sha("result.json")
    assert (
        read("factorial.json")["lock"]
        == read("followup_fits.json")["lock"]
        == sha("followup_lock.json")
    )
    assert read("factorial.json")["fit"] == sha("followup_fits.json")
    assert read("envelope.json")["plan"] == sha("supplement_lock.json")
    for parent, field, path in [
        ("result", "table", "comparisons.csv"),
        ("envelope", "table", "envelope.csv"),
        ("diagnostics", "csv", "methods.csv"),
    ]:
        assert read(parent + ".json")[field] == sha(path)
    return design


def critical(values):
    a = np.array(values).reshape(-1, 2001)
    draw = a[:, 1:]
    spread = np.std(draw, axis=1, ddof=1)
    z = np.max(np.abs(draw - a[:, :1]) / np.maximum(spread[:, None], EPS), axis=0)
    return float(np.percentile(z, 95))


def classify(lo, hi):
    return bool(
        all(
            (a[0] > EPS and b[1] < -EPS) or (b[0] < -EPS and a[1] > EPS)
            for a, b in zip(lo, hi, strict=True)
        )
    )


def contrasts(bank, spec, tag, level):
    k, u, m, v = spec
    y = []
    for s in "AB":

        def gap(pol, s=s):
            return bank[s, m][v + "_" + pol][level] - bank[s, k][u + "_" + pol][level]

        p, q = gap("coco"), gap(tag)
        y.append([p, q, q - p])
    return np.array(y)


def replay(p, bank, design):
    w = design["plan"]["within"]
    a = [[k, "stock", k, "update"] for k in w]
    b = [[k, "stock", m, "stock"] for k, m in design["plan"]["across"]]
    raw = [contrasts(bank, spec, "sama", 1) for spec in a + b]
    c = critical(raw)
    close(c, p["critical"])
    primary = {}
    n = 0
    for endpoint, groups in p["all"].items():
        label, cut = endpoint.rsplit("_", 1)
        j = {"AP50": 0, "AP75": 1}[cut]
        for g, group in groups.items():
            records = group["details"]
            if not group["pairs"]:
                assert not records
                continue
            main = endpoint == "sama_AP75" and g in ("within", "across")
            if g in ("within", "across"):
                assert [e["spec"] for e in records] == (a if g == "within" else b)
            f, m, repeated, big, support, interaction = [], [], [], [], [], []
            for row in records:
                nd = contrasts(bank, row["spec"], label, j)
                point = nd[..., 0]
                close(point, row["values"])
                if nd.shape[-1] > 1:
                    close(
                        np.percentile(nd[..., 1:], [2.5, 97.5], axis=-1),
                        row["pointwise95"],
                    )
                else:
                    assert g == "expand" and "pointwise95" not in row
                sign = np.sign(np.where(np.abs(point) > EPS, point, 0))
                flip = sign[:, 0] * sign[:, 1] < 0
                mat = flip & (np.abs(point[:, :2]).min(axis=1) >= 0.1)
                rep = bool(all(flip) and sign[0, 0] == sign[1, 0])
                ok = bool(rep and all(mat))
                assert row["flip"] == flip.tolist() and row["material"] == mat.tolist()
                assert row["replicated"] == rep and row["replicated_material"] == ok
                f.append(flip)
                m.append(mat)
                repeated.append(rep)
                big.append(ok)
                if main:
                    margin = c * nd[..., 1:].std(axis=-1, ddof=1)
                    lo, hi = point - margin, point + margin
                    close(lo, row["lower"])
                    close(hi, row["upper"])
                    support.append(rep and classify(lo, hi))
                    interaction.append((lo[:, 2] > EPS) | (hi[:, 2] < -EPS))
                    assert row["supported"] == support[-1]
                n += 1
            assert group["pairs"] == len(records)
            close(group["flips"], np.sum(f, axis=0))
            close(group["material"], np.sum(m, axis=0))
            assert group["replicated"] == sum(repeated) and group[
                "replicated_material"
            ] == sum(big)
            if main:
                assert group["supported"] == sum(support)
                assert group["material_supported"] == sum(
                    u and v for u, v in zip(big, support, strict=True)
                )
                close(group["supported_change_each"], np.sum(interaction, axis=0))
                assert p["main"][g] == {
                    k: v for k, v in group.items() if k != "details"
                }
                primary[g] = sum(big), sum(support)
    families = set()
    for row in p["all"]["sama_AP75"]["within"]["details"]:
        if row["replicated_material"]:
            families.add(design["architecture"][row["spec"][0]])
    assert sorted(families) == p["main"]["replicated_material_families"]
    (u, i), (v, j) = primary["within"], primary["across"]
    result = (
        "proceed"
        if u >= 3 and u - v >= 2 and i and len(families) >= 2
        else "stop_flip_methods"
        if max(u, v) <= 1 and not i + j
        else "inconclusive"
    )
    assert result == p["main"]["decision"]
    return result, n


def finite_checks(finite, p):
    data = read("envelope.json")
    n = 0
    for alt, blocks in data["results"].items():
        for g, block in blocks.items():
            details = p["all"][alt + "_geom_AP75"][g]["details"]
            stable = 0
            for row, ref in zip(block["pairs"], details, strict=True):
                assert row["pair"] == ref["key"]
                k, a, l, b = ref["spec"]
                both = True
                for h, s in enumerate("AB"):
                    val = row["policies"][s]
                    x = finite[s, k][alt + "_" + a]
                    y = finite[s, l][alt + "_" + b]
                    d = y - x
                    assert d.shape == (16, 80)
                    means = np.mean(d, axis=1)
                    close(means, val["global_scores"])
                    close([means.min(), means.max()], val["global"])
                    close([means[0], means[-1]], ref["values"][h][:2])
                    low, high = d.min(axis=0), d.max(axis=0)
                    close([low.mean(), high.mean()], val["by_class"])
                    close(
                        [(y.min(0) - x.max(0)).mean(), (y.max(0) - x.min(0)).mean()],
                        val["independent"],
                    )
                    close(low, d[val["lower_witness"], np.arange(80)])
                    close(high, d[val["upper_witness"], np.arange(80)])
                    risk = np.sign(means[0]) * d
                    close(risk[0] - risk.min(0), val["risk"])
                    fixed = bool(low.mean() > EPS or high.mean() < -EPS)
                    assert fixed == val["sign_stable"]
                    both &= fixed
                    n += 1
                stable += both
            assert stable == block["both_stable"]
    return n


def mechanism(z, bank, roster):
    f = read("factorial.json")
    out = []
    for alt in ("sama", "rem"):
        block = f["results"][alt]
        group = []
        plays = []
        for s in "AB":
            models = []
            controls = []
            for k in roster:
                rec = block[s]["models"][k]
                opp = array_bank(z, "followup", f"{s}_{alt}_{k}", rec["evidence"])

                def scores(a, opp=opp, s=s, k=k, rec=rec, alt=alt):
                    u = bank[s, k][a + "_coco"]
                    g = bank[s, k][a + "_" + alt + "_geom"]
                    x = opp[a]
                    v = bank[s, k][a + "_" + alt]
                    close(x[:, 0], opp[a + "_class"].mean(axis=1))
                    close(x[:, 0], rec["uv"][a])
                    diff1 = g - u
                    diff2 = v - x
                    other1 = x - u
                    other2 = v - g
                    net = v - u
                    ga = 0.5 * (net + g - x)
                    return np.array(
                        [diff1, diff2, other1, other2, ga, net - ga, diff2 - diff1, net]
                    )

                base = scores("stock")
                pair = np.stack([base, scores("update") - base])
                close(pair[..., 0], rec["values"])
                played = opp["replay"] - bank[s, k]["stock_coco"][1, 0]
                close(played, rec["controls"])
                models.append(pair)
                controls.append(played)
            group.append(np.mean(models, axis=0))
            close(group[-1][..., 0], block[s]["values"])
            plays.append(np.mean(controls, axis=0))
        out.append(np.mean(group, axis=0))
        for ctrl, summary in zip(
            [*plays, np.mean(plays, axis=0)],
            [block["A"], block["B"], block],
            strict=True,
        ):
            t = summary["controls"]
            close(
                [ctrl[0], ctrl[1], ctrl[2:].mean()],
                [t["global"], t["by_class"], t["shuffled_mean"]],
            )
            close(np.percentile(ctrl[2:], [5, 95]), t["shuffled_q05_q95"])
    c = critical(out)
    close(c, f["critical"])
    assert f["family_size"] == 64
    for tag, table in zip(("sama", "rem"), out, strict=True):
        for j, what in enumerate(f["axes"][0]):
            for i, kind in enumerate(f["axes"][1]):
                for h, cut in enumerate(f["axes"][2]):
                    values = table[j, i, h]
                    a = values[0]
                    m = c * values[1:].std(ddof=1)
                    close(
                        [a, a - m, a + m],
                        f["results"][tag]["equal_panel"][what + "_" + cut][kind],
                    )
    return f["family_size"]


def direction_and_midpoint(keys):
    label = read("orientation.json")
    plan = read("orientation_lock.json")
    assert plan["source"] == sha(HERE / "orientation.py")
    assert plan["plan"] == sha(HERE / "orientation.json")
    assert plan["factorial"] == sha("factorial.json")
    assert plan["parent"] == sha("followup_lock.json")
    assert label["lock"] == sha("orientation_lock.json")
    assert label["checks"] == 2880 and label["max_error"] < EPS
    for name, record in label["results"].items():
        batches = []
        for s in "AB":
            x = np.array([record[s]["models"][k] for k in keys])
            assert x.shape == (10, 3 if name == "common" else 67)
            batches.append(x.mean(0))
        for row, stats in zip(
            [*batches, np.mean(batches, axis=0)],
            [record["A"]["mean"], record["B"]["mean"], record["average"]],
            strict=True,
        ):
            close(row[:3], [stats[t] for t in label["spec"][name]])
            if len(row) > 3:
                close(row[3:].mean(), stats["random_sign_mean"])
                close(np.quantile(row[3:], [0.05, 0.95]), stats["random_sign_q05_q95"])
    table = read("midpoint.json")
    pin = read("midpoint_lock.json")
    assert table["lock"] == sha("midpoint_lock.json")
    assert pin["parent"] == sha("orientation.json") and pin["design"] == label["lock"]
    assert pin["code"] == sha(HERE / "midpoint.py")
    assert table["traces"] == sha("midpoint_draws.zip")
    with np.load(REPORT / "midpoint_draws.zip", allow_pickle=False) as a:
        assert a.files == ["contrasts"]
        gap = a["contrasts"]
    assert gap.shape == (2, 10, 2, 2, 2001)
    full = np.concatenate((gap, gap.mean(axis=1, keepdims=True)), axis=1)
    assert table["family"] == 88
    c = critical(full)
    close(c, table["critical"])
    for i, s in enumerate("AB"):
        common = label["results"]["common"][s]
        for j, k in enumerate([*keys, "mean"]):
            a = full[i, j]
            if k != "mean":
                u, v, w = common["models"][k]
                close(a[:, 1, 0], [w - u, w - v])
            for h, other in enumerate(["sama", "rem"]):
                for l, cut in enumerate(["AP50", "AP75"]):
                    x = a[h, l]
                    radius = c * np.std(x[1:], ddof=1)
                    close(
                        [x[0], x[0] - radius, x[0] + radius],
                        table["bands"][s][k][other + "_" + cut],
                    )
    return table["family"]


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    d = verify_chain()
    p = read("result.json")
    names = d["plan"]["within"]
    bank = {}
    finite = {}
    with ZipFile(REPORT / "aggregates.zip") as z:
        assert len(z.namelist()) == len(set(z.namelist())) == 80
        for s in "AB":
            geom = read(f"geometry_{s}.json")
            assert geom["policy"] == p["lock"]
            for k in names:
                ref = f"{s}_{k}"
                file = f"evidence/{ref}.json"
                assert sha(file) == p["inputs"][ref]
                rec = read(file)
                assert rec["classes"] == geom["classes"] == d["categories"]
                assert rec["resampling"] == geom["weights"]
                assert (
                    rec["fit"] == sha(f"fitted/{k}.json") and rec["lock"] == p["lock"]
                )
                assert (
                    rec["predictions"]
                    == read(f"fitted/{k}.json")["trace"]
                    == sha(f"predictions/{k}.json")
                )
                assert (
                    read(f"predictions/{k}.json")["source"] == d["models"][k]["sha256"]
                )
                x = array_bank(z, "evaluation", ref, rec["samples"])
                bank[s, k] = x
                finite[s, k] = array_bank(z, "finite", ref)
                for arm, points in rec["points"].items():
                    close(np.mean(points["by_class"], axis=1), points["mean"])
                    close(points["mean"], x[arm][:, 0])
                    close(points["mean"], p["scores"][s][k][arm])
        state, n = replay(p, bank, d)
        count = finite_checks(finite, p)
        m = mechanism(z, bank, names)
    extra = direction_and_midpoint(names)
    print(f"PASS {extra} midpoint intervals")
    print(
        f"PASS {state} | {n} pair rows | {count} policy curves | {m} follow-up contrasts"
    )


if __name__ == "__main__":
    main()
