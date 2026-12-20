"""Synthetic confirmation checks. Does not call the reserve panel loader."""

import json
from copy import deepcopy
from unittest import TestCase

import numpy as np

from . import statistics as s


def dataset():
    gt = {
        "c": (np.empty((0, 4)), np.empty(0, bool)),
        "a": (np.array([[0.0, 0, 10, 10], [40, 40, 3, 4]]), np.array([True, False])),
        "b": (np.array([[20.0, 10, 4, 5]]), np.array([True])),
    }
    x = {
        "a": np.array(
            [[40, 40, 3, 4, 0.99], [0, 0, 10, 10, 0.95], [0, 0, 10, 10, 0.9]], "f"
        ),
        "b": np.array([[100, 100, 4, 5, 0.1]], "f"),
        "c": np.array([[0, 0, 1, 1, 0.975]], "f"),
    }
    return gt, x


def fake_record(delta, refused=False, c=0.5):
    return {
        "ap50": c + delta / 100,
        "ap75": c - 0.2 + delta / 100,
        "delta_pp": float(delta),
        "delta75_pp": float(delta),
        "refused": refused,
        "changed_frames": 0 if refused else 4,
    }


def fixture():
    # Eight equally weighted families with 18 primary weights. Derived and
    # extra engineering measurements must never gain a vote.
    families = {
        **{f"s{i}": "scrfd" for i in range(5)},
        "ys05": "scrfd",
        "ys25": "scrfd",
        "ys10": "scrfd",
        "m6n": "six",
        "m6s": "six",
        "y5a": "five",
        "y5b": "five",
        "y7": "seven",
        "y8": "eight",
        "y11a": "eleven",
        "y11b": "eleven",
        "y12": "twelve",
        "u": "yunet",
    }
    main = list(families)
    for j in range(7):
        families["large" + str(j)] = "heavy"
    families.update(yolo12l="twelve", yv2="five", y5p="five")
    items = {}
    samples = {}
    for k, g in families.items():
        baseline = 0.4 if g == "scrfd" else 0.5
        control = fake_record(0.0, c=baseline)
        rows = {"base": control}
        for a in s.METHODS:
            if g == "scrfd":
                rows[a] = fake_record(0.0, refused=True, c=baseline)
            elif k not in main:
                rows[a] = fake_record(-10.0, c=baseline)
            else:
                rows[a] = fake_record(1.0, c=baseline)
        draws = {}
        for a, r in rows.items():
            draws[a] = np.full(s.N + 1, r["ap50"])
            draws[a + "_75"] = np.full(s.N + 1, r["ap75"])
        rows["secondary"] = fake_record(-1.0, c=baseline)
        items[k] = rows
        samples[k] = draws
    return items, samples, main, families


class Metrics(TestCase):
    def test_reference_denominators(self):
        gt, x = dataset()
        w = np.array([[1.0, 1, 1], [2, 1, 0], [1, 2, 0], [1, 0, 2], [4, 0, 0]])
        np.testing.assert_allclose(
            s.measure(x, gt, w), [0.25, 2 / 3, 1 / 3, 1 / 3, 1.0]
        )
        with self.assertRaises(ValueError):
            s.measure(x, gt, [[0.0, 0, 1.0]])
        with self.assertRaises(ValueError):
            s.measure(x, gt, np.array([[1.0, 1, -1]]))

    def test_flat_and_empty_predictions(self):
        gt, x = dataset()
        x = {k: np.empty((0, 5)) for k in gt}
        self.assertEqual(s.measure(x, gt)[0], 0.0)
        x["a"] = np.array([[0.0, 0, 10, 10, 0.6]])
        self.assertEqual(s.measure(x, gt)[0], 0.5)
        x["c"] = np.array([[0.0, 0, 1, 1, 0.6]])
        self.assertEqual(s.measure(x, gt)[0], 0.25)
        x["b"] = np.array([[20.0, 10.0, 4.0, 5.0, 0.6]])
        self.assertAlmostEqual(s.measure(x, gt)[0], 2 / 3)

    def test_bbox_convention_and_thresholds(self):
        gt = {"test": (np.array([[0.0, 0.0, 5.0, 9.0]]), np.ones(1, bool))}
        pred = {"test": np.array([[2.0, 0.0, 5.0, 9.0, 0.5]])}
        # Inclusive dimensions give 40 / 80; non-inclusive would be 27 / 63.
        self.assertEqual(s.measure(pred, gt)[0], 1.0)
        self.assertEqual(s.measure(pred, gt, cut=0.75)[0], 0.0)
        pred["test"][0, 0] += 1.0e-4
        self.assertEqual(s.measure(pred, gt)[0], 0.0)

    def test_fixed_histogram_vs_unique_scores(self):
        gt, x = dataset()
        x["a"] = np.array([[0.0, 0, 10, 10, 0.500002]])
        x["b"] = np.array([[20.0, 10.0, 4.0, 5.0, 0.500001]])
        x["c"] = np.array([[0.0, 0.0, 2.0, 2.0, 0.5000015], [0.0, 0.0, 2.0, 2.0, 0.1]])
        tab, _ = s.pair({"base": x}, gt, np.ones((s.N + 1, 3)), {})
        self.assertAlmostEqual(tab["base"]["ap50"], 2 / 3)
        self.assertAlmostEqual(tab["base"]["ap_all_scores"], (1 + 2 / 3) / 2)
        self.assertEqual(tab["base"]["empty_images_with_fp_at_half"], 1)
        self.assertEqual(tab["base"]["fp_in_empty_at_half"], 1)
        self.assertEqual(tab["base"]["correct_at_half"], 2)

    def test_hard_fail_on_drift(self):
        gt, x = dataset()
        w = np.ones((s.N + 1, 3))
        with self.assertRaises(ValueError):
            s.pair({"base": x, "cert": x}, gt, w, {})
        for bad in (None, 1, "False"):
            with self.assertRaises(TypeError):
                s.pair({"base": x, "cert": x}, gt, w, {"cert": bad})
        y = deepcopy(x)
        y["b"][0, 4] += 0.03
        with self.assertRaises(ValueError):
            s.pair({"base": x, "cert": y}, gt, w, {"cert": True})
        with self.assertRaises(ValueError):
            s.pair({"base": x}, gt, w[:-1], {})
        with self.assertRaises(ValueError):
            s.pair({"base": {k: v for k, v in x.items() if k != "c"}}, gt, w, {})
        x["a"] = x["a"][::-1]
        with self.assertRaises(ValueError):
            s.measure(x, gt)

    def test_actual_in_memory_pair(self):
        gt, x = dataset()
        # duplicate c gets no draw entirely composed of negatives.
        w = np.ones((s.N + 1, 3))
        w[1::2] = [2.0, 1.0, 0.0]
        y = deepcopy(x)
        y["b"][0, :2] = [20.0, 10.0]
        outputs = {"base": x, "field": y, "real": x, "real_raw": x}
        t, curves = s.pair(outputs, gt, w, {"field": False, "real": True})
        self.assertEqual(
            set(curves), {"base", "base_75", "field", "field_75", "real", "real_75"}
        )
        self.assertAlmostEqual(t["real"]["delta_pp"], 0.0)
        self.assertEqual(t["real"]["changed_frames"], 0)
        self.assertEqual(t["field"]["changed_frames"], 1)
        self.assertEqual(t["field"]["target_count"], 2)
        np.testing.assert_array_equal(curves["real"], curves["base"])
        np.testing.assert_allclose(curves["base"][:3], [0.25, 2 / 3, 0.25])
        self.assertEqual(t["real_raw"]["ap50"], t["base"]["ap50"])
        self.assertNotIn("delta", t["real_raw"])

    def test_grouped_and_repeated_weights(self):
        a = s.weights(12)
        b = s.weights(12)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, s.weights(12, seed=s.SEED + 1)))
        np.testing.assert_array_equal(a.sum(1), 12.0)
        w = s.grouped_weights([5, 5, 10, 20])
        self.assertEqual(w.shape, (4001, 4))
        np.testing.assert_array_equal(w[:, 0], w[:, 1])
        np.testing.assert_array_equal(w[:, [0, 2, 3]].sum(1), 3.0)
        self.assertGreater(np.ptp(w.sum(1)), 0)
        with self.assertRaises(ValueError):
            s.grouped_weights([0, -1, 0])

    def test_multiplicity_and_monte_carlo(self):
        v = np.r_[0.1, np.linspace(-0.004, 0.996, s.N)]
        a = s.interval(v)
        self.assertTrue(a["lower10"] > 0 > a["lower15"] > a["lower20"] > a["lower35"])
        self.assertTrue(a["ci95"][0] > 0)
        self.assertFalse(s.reliability(v, 10)["quantile_sign_stable"])
        self.assertTrue(s.reliability(v + 1, 35)["quantile_sign_stable"])
        self.assertAlmostEqual(s.reliability(v, 20)["expected_tail_count"], 10.0)


class Summary(TestCase):
    def test_full_membership(self):
        items, draw, main, fam = fixture()
        r = s.summary(items, draw, main, fam)
        self.assertEqual(r["primary"]["base"]["weights"], 18)
        self.assertEqual(r["new5"]["base"]["weights"], 5)
        self.assertEqual(r["prior20"]["base"]["weights"], 20)
        self.assertEqual(r["all_originals"]["base"]["weights"], 26)
        self.assertEqual(set(r["extra"]), {"y5p", "yv2"})
        self.assertEqual(len(r["eligible_families"]), 8)
        a = r["primary"]["contrast_real"]
        self.assertEqual(a["updated"], 10)
        self.assertEqual(a["ties"], 8)
        self.assertEqual(a["family_wins"], 7)
        self.assertEqual(a["family_win_rate"], 7 / 8)
        self.assertEqual(a["win_rate"], 10 / 18)
        self.assertAlmostEqual(a["balanced_weight_win_rate"], 7 / 8)
        self.assertEqual(a["worst"]["family"], "scrfd")
        self.assertAlmostEqual(a["gain"]["pp"], 0.875)
        self.assertAlmostEqual(a["strict"]["pp"], 0.875)
        self.assertAlmostEqual(a["active"]["gain"]["pp"], 1.0)
        self.assertEqual(a["active"]["families"], 7)
        self.assertEqual(a["active"]["weights"], 10)
        self.assertAlmostEqual(a["active"]["baseline_ap50"], 0.5)
        self.assertAlmostEqual(a["baseline_ap50"], (0.4 + 0.5 * 7) / 8)
        self.assertIsNone(r["eligible_families"]["scrfd"]["cert"]["active"])
        v = s.decision({key: r for key in s.SPLITS}, main)
        self.assertTrue(all(d["pass"] and d["pass35"] for d in v.values()))
        self.assertTrue(all(v[a]["pass20"] for a in s.METHODS[3:]))
        self.assertTrue(all(v[a]["pass20"] is None for a in s.METHODS[:3]))
        json.dumps(r, allow_nan=False)

    def test_partial_activation_and_controls(self):
        items, draw, main, fam = fixture()
        del items["y7"]["secondary"]
        report = s.summary(items, draw, main, lambda k: fam[k])
        self.assertEqual(report["primary"]["secondary"]["weights"], 17)
        self.assertEqual(report["primary"]["secondary"]["families"], 7)
        draw["ys25"]["cert"][5] += 0.01
        with self.assertRaises(ValueError):
            s.summary(items, draw, main, fam)
        draw["ys25"]["cert"][5] -= 0.01
        del items["m6n"]["cert"]
        with self.assertRaises(ValueError):
            s.summary(items, draw, main, fam)
        with self.assertRaises(ValueError):
            s.summary(items, draw, main + ["yv2"], fam)

    def test_pairing_precedes_interval(self):
        items, draw, main, fam = fixture()
        # Opposite fluctuations, same family. Family bootstrap must cancel them.
        alternating = np.tile([0.2, -0.2], s.N // 2)
        draw["y5a"]["field"][1:] += alternating
        draw["y5b"]["field"][1:] -= alternating
        r = s.summary(items, draw, main, fam)
        self.assertLess(r["primary"]["field"]["gain"]["bootstrap_sd_pp"], 1.0e-10)
        draw["y5a"]["field"][1:] -= 2 * alternating
        r = s.summary(items, draw, main, fam)
        self.assertGreater(r["primary"]["field"]["gain"]["bootstrap_sd_pp"], 1.0)

    def test_gates(self):
        items, draw, main, fam = fixture()
        record = s.summary(items, draw, main, fam)
        results = {k: deepcopy(record) for k in s.SPLITS}
        test = results["dark"]["primary"]
        test["cert"]["gain"]["lower15"] = 0
        test["field"]["updated"] = 9
        test["real"]["delta75_pp"] = -1.0001
        test["synthetic"]["gain"]["lower20"] = 0
        test["synthetic"]["gain"]["lower35"] = -1
        test["photographic"]["gain"]["lower10"] = 0
        test["contrast_field"]["delta75_pp"] = -1
        test["contrast_real"]["gain"]["lower35"] = 0
        v = s.decision(results, main)
        self.assertFalse(any(v[a]["pass"] for a in s.METHODS[:3]))
        self.assertTrue(v["synthetic"]["pass"])
        self.assertFalse(v["synthetic"]["pass20"])
        self.assertFalse(v["photographic"]["pass"])
        self.assertTrue(v["contrast_field"]["pass"])
        self.assertTrue(v["contrast_real"]["pass20"])
        self.assertFalse(v["contrast_real"]["pass35"])
        del results["fddb"]
        with self.assertRaises(ValueError):
            s.decision(results, main)
