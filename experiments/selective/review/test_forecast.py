"""Synthetic-only unit tests, with the published model membership for schema checks."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from . import forecast as f


def fake_models(keys=("a", "b", "c")):
    return {
        k: {
            "family": "g0" if k in ["a", "b"] else "g1",
            "theta": {a: [[0.0, 0.0, 0.0, 0.0, 0.0] for _ in range(3)] for a in f.ARMS},
        }
        for k in keys
    }


def fake(k, axis, stride, n, y, model):
    i = f.STRIDES.index(stride)
    j = f.AXES.index(axis)
    r = {
        "key": k,
        "stride": stride,
        "axis": axis,
        "truth": y,
        "reliable_count": n >= f.MIN_N,
        "n": n,
    }
    for arm in f.ARMS:
        t = model["theta"][arm][i]
        r[arm] = {
            "accepted": bool(t[j] or t[2 + j]),
            "proposal": t[j],
            "risk_reduction": t[j] * (2 * y - t[j]),
        }
    return r


def pair(models, k="a", stride=8, n=12, y=0.01):
    return [fake(k, a, stride, n, y if a == "x" else -y, models[k]) for a in f.AXES]


class Forecast(TestCase):
    def test_counts_and_unavailable(self):
        models = fake_models()
        m = models["a"]
        m["theta"]["cert"][0][0] = 0.01
        m["theta"]["cert"][1][0] = 0.01
        cells = pair(models) + pair(models, "a", 16, 11) + pair(models, "b", 8, 12)
        f.check_rows(cells, models)
        v = f.evaluate(cells, models, list(models), f.STRIDES, "x")
        self.assertEqual(v["expected_axis_cells"], 9)
        self.assertEqual(v["no_pairs"], 6)
        self.assertEqual(v["below_12"], 1)
        self.assertEqual(v["eligible_cells"], 2)
        self.assertEqual(v["unsupported_keys"], ["c"])
        self.assertEqual(v["structural_support"]["cert"]["center_nonzero"], 2)
        self.assertEqual(v["metrics"]["cert"]["center_parameter_cells"], 1)
        self.assertEqual(v["metrics"]["cert"]["conditional_sign_accuracy"], 1.0)
        self.assertEqual(
            v["metrics"]["cert"]["correct_fraction_including_abstentions"], 0.5
        )
        self.assertAlmostEqual(v["metrics"]["cert"]["rmse_pct"], 0.5**0.5)
        self.assertIsNone(v["metrics"]["cert"]["centered_r2_zero"])
        self.assertEqual(v["metrics"]["base"]["r2_zero"], 0.0)
        self.assertIsNone(v["metrics"]["base"]["conditional_rmse_pct"])
        self.assertEqual(
            v["metrics"]["base"]["correct_fraction_including_abstentions"], 0.0
        )
        u = f.evaluate(cells, models, list(models), (32,), "xy")
        self.assertEqual(u["metrics"], None)
        self.assertEqual(u["no_pairs"], 6)

    def test_family_weighting(self):
        models = fake_models()
        r = (
            pair(models)
            + pair(models, "a", 16)
            + pair(models, "b")
            + pair(models, "c", 32)
        )
        np.testing.assert_allclose(
            f.balanced_weight(r, models), [1 / 16] * 4 + [1 / 8] * 2 + [1 / 4] * 2
        )
        z = f.evaluate(r, models, list(models), f.STRIDES, "xy")
        self.assertEqual(z["fixed_pairs_included"], 48)
        self.assertAlmostEqual(z["metrics"]["base"]["signed_truth_pct"], 0.0)
        self.assertAlmostEqual(z["metrics"]["base"]["rmse_pct"], 1.0)
        self.assertAlmostEqual(z["metrics"]["base"]["mean_peer_fallback_cells"], 8)

    def test_motion_and_extent(self):
        models = fake_models()
        models["a"]["theta"]["real"][0][2] = 0.03
        models["b"]["theta"]["real"][0][0] = 0.005
        models["c"]["theta"]["real"][0][0] = -0.005
        rows = pair(models) + pair(models, "b") + pair(models, "c")
        rows[0]["real"]["risk_reduction"] = 0.01
        f.check_rows(rows, models)
        tab = f.evaluate(rows, models, list(models), (8,), "x")["metrics"]["real"]
        self.assertEqual(tab["size_only_cells"], 1)
        self.assertEqual(tab["center_parameter_cells"], 2)
        self.assertEqual(tab["motion_cells"], 2)
        self.assertEqual(tab["active_axis_cells"], 3)
        self.assertAlmostEqual(tab["conditional_sign_accuracy"], 1 / 3)
        self.assertAlmostEqual(tab["correct_fraction_including_abstentions"], 0.25)
        rows[0]["real"]["proposal"] = 0.001
        tab = f.evaluate(rows, models, list(models), (8,), "x")["metrics"]["real"]
        self.assertEqual(tab["motion_without_center_cells"], 1)
        self.assertAlmostEqual(tab["center_param_sign_accuracy"], 1 / 3)
        self.assertAlmostEqual(tab["conditional_sign_accuracy"], 0.5)
        tab = f.evaluate(rows, models, list(models), (8,), "y")["metrics"]["real"]
        self.assertEqual(tab["active_axis_cells"], 0)

    def test_demean_and_controls(self):
        models = fake_models()
        y = np.array([0.1, -0.1, 0.2, -0.2, 0.3, -0.3])
        x = y + np.array([0.02, -0.03] * 3)
        rows = pair(models) + pair(models, "b") + pair(models, "c")
        ix = f.offsets(rows)
        w = f.balanced_weight(rows, models)
        np.testing.assert_allclose(f.demean(x, w, ix), f.demean(y, w, ix))
        donor, miss = f.donor_mean(rows, models, y, ix)
        self.assertEqual(miss, 0)
        np.testing.assert_allclose(donor, [0.3, -0.3, 0.3, -0.3, 0.15, -0.15])
        rows = (
            pair(models) + pair(models, "b", 16) + pair(models, "c") + pair(models, "b")
        )
        idx = f.offsets(rows)
        permutation = f.permutations(rows, idx)
        self.assertEqual(permutation.shape, (1000, len(rows)))
        np.testing.assert_array_equal(permutation[:, 0::2] + 1, permutation[:, 1::2])
        np.testing.assert_array_equal(permutation[:, 2], 2)
        np.testing.assert_array_equal(permutation, f.permutations(rows, idx))
        np.testing.assert_array_equal(
            np.sort(permutation, axis=1), np.tile(np.arange(len(rows)), (f.COUNT, 1))
        )

    def test_published_sets_without_predictions(self):
        state = json.loads(f.LOCK.read_text())
        sets = f.groups(state)
        self.assertEqual([len(s) for s in sets.values()], [18, 5, 26])
        self.assertNotIn("y5p", sets["all26"])
        self.assertNotIn("yolo12l", sets["new5"])
        self.assertEqual(len({state["models"][k]["family"] for k in sets["new5"]}), 2)
        self.assertEqual(len({state["models"][k]["family"] for k in sets["all26"]}), 9)
        self.assertEqual(
            {state["models"][k]["family"] for k in sets["primary18"]},
            {
                "YOLO11",
                "YOLO12",
                "YOLOv5",
                "YOLOv6",
                "YOLOv7",
                "YOLOv8",
                "SCRFD",
                "YuNet",
            },
        )

    def test_reject_malformed(self):
        models = fake_models()
        rows = pair(models)
        for broken in [rows[:1], rows + rows, [], deepcopy(rows)]:
            if not broken:
                continue
            if len(broken) == 2:
                broken[1]["n"] += 1
            with self.assertRaises(ValueError):
                f.check_rows(broken, models)
        rows[0]["real"]["accepted"] = True
        with self.assertRaises(ValueError):
            f.check_rows(rows, models)

    def test_full_synthetic_run_and_tamper(self):
        state = json.loads(f.LOCK.read_text())
        model = state["models"]
        cells = []
        for i, (k, m) in enumerate(sorted(model.items())):
            for g in f.STRIDES:
                for a in f.AXES:
                    cells.append(fake(k, a, g, [0, 8, 12, 15][i % 4] or 1, 0.001, m))
        state["files"] = {}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "freeze.json"
            path.write_text(json.dumps(state))
            plan = root / "protocol.json"
            plan.write_text(json.dumps({"panels": {"unit": 100}}))
            summary = root / "bias.json"
            stamp = f.digest(path)
            summary.write_text(
                json.dumps(
                    {
                        "lock": stamp,
                        "min_pairs": f.MIN_N,
                        "panels": {"unit": {"cells": cells}},
                    }
                )
            )
            (root / "heldout").mkdir()
            (root / "bias").mkdir()
            for k in model:
                digest = hashlib.sha256(k.encode()).hexdigest()
                (root / "heldout" / f"{k}_unit.ok").write_text(stamp + " " + digest)
                (root / "bias" / f"{k}_unit.json").write_text(
                    json.dumps(
                        {
                            "source": stamp + digest,
                            "items": [row for row in cells if row["key"] == k],
                        }
                    )
                )
            with patch.multiple(
                f, DATA=root, LOCK=path, PARAMS=plan, BIAS=summary, REVIEW=root
            ):
                f.run()
                out = json.loads((root / "forecast.json").read_text())
                self.assertEqual(
                    out["panels"]["unit"]["primary18"]["all"]["expected_axis_cells"],
                    108,
                )
                self.assertEqual(len(out["inputs"]["items_sha256"]), 27)
                self.assertTrue((root / "forecast.md").is_file())
                (root / "heldout" / "m6n_unit.ok").write_text(stamp + " wrong")
                with self.assertRaises(ValueError):
                    f.verified_input()
