"""Render the stand-alone report from sealed aggregate outputs, without source images."""

from __future__ import annotations

import json
import sys

import numpy as np

from . import audit, resolution
from .sources import HERE, REPORT, digest, read

TARGET = REPORT / "index.html"


def check_direction():
    result = read(REPORT / "orientation.json")
    stamp = read(REPORT / "orientation_lock.json")
    assert result["lock"] == digest(REPORT / "orientation_lock.json")
    assert stamp["source"] == digest(HERE / "orientation.py")
    assert stamp["plan"] == digest(HERE / "orientation.json")
    assert stamp["factorial"] == digest(REPORT / "factorial.json")
    assert stamp["parent"] == digest(REPORT / "followup_lock.json")
    assert result["checks"] == 2880 and result["max_error"] < 1e-8
    roster = list(audit.NAMES)
    for k, p in result["results"].items():
        avg = []
        for s in "AB":
            v = p[s]["models"]
            assert set(v) == set(roster)
            matrix = np.asarray([v[name] for name in roster])
            assert matrix.shape == (10, 3 if k == "common" else 67)
            assert np.isfinite(matrix).all()
            avg.append(matrix.mean(axis=0))
        for x, rec in zip(
            [*avg, np.mean(avg, axis=0)],
            [p["A"]["mean"], p["B"]["mean"], p["average"]],
            strict=True,
        ):
            np.testing.assert_allclose(
                x[:3], [rec[t] for t in result["spec"][k]], rtol=0, atol=1e-10
            )
            if len(x) > 3:
                np.testing.assert_allclose(
                    x[3:].mean(), rec["random_sign_mean"], rtol=0, atol=1e-10
                )
                np.testing.assert_allclose(
                    np.percentile(x[3:], [5, 95]),
                    rec["random_sign_q05_q95"],
                    rtol=0,
                    atol=1e-10,
                )
    return result


def render():
    if not __debug__:
        raise RuntimeError("Assertions required")
    main = read(REPORT / "result.json")
    bounds = read(REPORT / "envelope.json")
    diag = read(REPORT / "diagnostics.json")
    check = read(REPORT / "audit.json")
    power = read(REPORT / "resolution.json")
    assert check["program"] == digest(HERE / "audit.py")
    assert check["main"] == digest(REPORT / "result.json")
    assert check["extra"] == digest(REPORT / "envelope.json")
    assert power == resolution.build()
    orientation = check_direction()
    extra = read(REPORT / "factorial.json")
    mid = read(REPORT / "midpoint.json")
    if mid["lock"] != digest(REPORT / "midpoint_lock.json") or mid["traces"] != digest(
        REPORT / "midpoint_draws.zip"
    ):
        raise ValueError("Wrong midpoint archive")
    train = None
    if (REPORT / "triangle/result.json").is_file():
        from .triangle import stats

        stats.verify()
        train = {
            "outcome": read(REPORT / "triangle/result.json")["summary"],
            "inventory": read(REPORT / "triangle/inventory.json"),
        }
    for q in bounds["results"].values():
        for g in q.values():
            for p in g["pairs"]:
                for policy in p["policies"].values():
                    for field in ("lower_witness", "upper_witness", "risk"):
                        del policy[field]
    for t in extra["results"].values():
        for s in "AB":
            del t[s]["models"]
    for t in orientation["results"].values():
        for s in "AB":
            del t[s]["models"]
    vals = {
        "main": {"main": main["main"], "all": main["all"]},
        "bounds": bounds,
        "diag": diag,
        "audit": check["checked"],
        "names": audit.NAMES,
        "precision": power,
        "geometry": {s: read(REPORT / f"geometry_{s}.json")["pairs"] for s in "AB"},
        "info": {
            k: {"side": read(REPORT / "predictions" / (k + ".json"))["side"]}
            for k in audit.NAMES
        },
        "effects": extra,
        "orientation": orientation,
        "midpoint": mid,
        "triangle": train,
    }
    data = json.dumps(
        vals, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    html = (HERE / "dashboard.html").read_text()
    if html.count("DATA_SLOT") != 1:
        raise ValueError("Missing render marker")
    return html.replace("DATA_SLOT", data)


if __name__ == "__main__":
    page = render().encode()
    if "--check" in sys.argv:
        if TARGET.read_bytes() != page:
            raise ValueError("Dashboard out of sync")
    else:
        TARGET.write_bytes(page)
    print("HTML", len(page), digest(TARGET))
