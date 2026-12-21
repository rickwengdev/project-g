"""Fully synthetic regression and independent exact-resampling checks."""

import json
import unittest

import numpy as np

from . import bootstrap, matching
from .assess import evaluate


def labels(*rect):
    return list(rect), [True] * len(rect)


def point(pred, gt, **kwargs):
    return evaluate(
        {"base": pred}, gt, draws=0, fppi=kwargs.pop("fppi", 0.1), **kwargs
    )["methods"]["base"]


class DetectionTests(unittest.TestCase):
    def test_whole_ties(self):
        gt = {0: labels([0, 0, 12, 14]), 1: labels()}
        p = {0: [[0, 0, 12, 14, 0.7]], 1: [[0, 0, 10, 10, 0.7]]}
        d = point(p, gt, fppi=(0, 0.49, 0.5))
        for b in ("0", "0.49"):
            self.assertEqual(d[b]["exclude_score_le"], 0.7)
            self.assertEqual(d[b]["tp"], 0)
            self.assertEqual(d[b]["fp"], 0)
        self.assertEqual(d["0.5"]["tp"], 1)
        self.assertEqual(d["0.5"]["empty"]["fppi"], 1)

    def test_ignored_and_empty_differ(self):
        gt = {1: ([[0, 0, 20, 20]], [False]), 2: labels(), 3: labels([0, 0, 20, 20])}
        pred = {
            1: [[0, 0, 20, 20, 0.99], [50, 50, 20, 20, 0.9]],
            2: [[1, 2, 3, 4, 0.8]],
            3: [[0, 0, 20, 20, 0.68]],
        }
        r = evaluate({"base": pred}, gt, draws=0, fppi=1)
        d = r["methods"]["base"]["1"]
        self.assertEqual(r["empty_images"], 1)
        self.assertEqual(r["ignore_only_images"], 1)
        self.assertEqual(d["fp"], 2)
        self.assertEqual(d["ignored_predictions"], 1)
        self.assertEqual(d["empty"]["images_with_fp"], 1)
        self.assertEqual(d["empty"]["fp"], 1)
        self.assertEqual(d["recall"], 1.0)

    def test_nearest_ignore_wins(self):
        gt = {"k": ([[0, 0, 10, 10], [2, 0, 10, 10]], [0, 1])}
        d = point({"k": [[0, 0, 10, 10, 0.7]]}, gt)["0.1"]
        self.assertEqual(d["ignored_predictions"], 1)
        self.assertEqual(d["tp"], 0)
        self.assertEqual(d["misses"]["match_competition"], 1)

    def test_duplicate_and_localization(self):
        gt = {0: labels([0, 0, 10, 10])}
        p = {
            0: [
                [6, 0, 10, 10, 0.4],
                [0, 0, 10, 10, 0.8],
                [0, 0, 10, 10, 0.7],
                [40, 40, 10, 10, 0.65],
            ]
        }
        d = point(p, gt, fppi=3)["3"]
        self.assertEqual(d["tp"], 1)
        self.assertEqual(
            d["fp_types"], {"localization": 1, "background": 1, "duplicate": 1}
        )
        self.assertEqual(point({0: p[0][::-1]}, gt, fppi=3)["3"], d)

    def test_pixel_inclusive(self):
        gt = {0: labels([0, 0, 5, 5])}
        p = {0: [[2, 0, 5, 5, 0.9]]}
        self.assertEqual(point(p, gt)["0.1"]["tp"], 1)
        self.assertEqual(point(p, gt, pixel_inclusive=False)["0.1"]["tp"], 0)
        self.assertEqual(point(p, gt, iou=0.75)["0.1"]["tp"], 0)

    def test_wider_preserves_invalid_hard_flag_without_inventing_tiny_face(self):
        gt = {
            0: ([[0, 0, -2, 23], [0, 0, 0, 0], [20, 20, 24, 21]], [True, False, True])
        }
        pred = {0: [[20, 20, 24, 21, 0.9]]}
        with self.assertRaises(ValueError):
            point(pred, gt)
        m = point(pred, gt, wider_protocol=True)["0.1"]
        self.assertEqual(m["recall"], 0.5)
        self.assertEqual(m["bins"]["invalid_dimensions"]["faces"], 1)
        self.assertEqual(m["bins"]["short_lt16"]["faces"], 0)
        self.assertEqual(m["bins"]["short_16_32"]["faces"], 1)

    def test_stable_tie_mode(self):
        p = [[12, 5, 23, 24, 0.9], [2, 5, 23, 24, 0.9]]
        self.assertEqual(matching.detections(p, True)[:, 0].tolist(), [12.0, 2.0])
        self.assertEqual(matching.detections(p)[:, 0].tolist(), [2.0, 12.0])

    def test_size_bins_and_640_resize(self):
        gt = {
            0: labels(
                [0, 0, 12, 49],
                [60, 15, 16, 31],
                [150, 50, 32, 64],
                [210, 50, 64, 64],
                [285, 50, 20, 20],
            )
        }
        pred = {0: [[0, 0, 12, 49, 0.9], [60, 15, 16, 31, 0.7]]}
        bins = point(pred, gt, image_wh={0: (1280, 480)})["0.1"]["bins"]
        self.assertEqual(bins["width_lt16"]["tp"], 1)
        self.assertEqual(bins["height_lt16"]["faces"], 0)
        self.assertIsNone(bins["height_lt16"]["recall"])
        self.assertEqual(bins["short_16_32"]["faces"], 2)
        self.assertEqual(bins["short_32_64"]["faces"], 1)
        self.assertEqual(bins["short_ge64"]["faces"], 1)
        self.assertEqual(bins["fit640_short_lt16"]["faces"], 3)
        self.assertEqual(bins["small_crowd"]["faces"], 3)
        self.assertEqual(bins["crowd_ge5"]["tp"], 2)

    def test_no_faces_no_nan(self):
        gt = {0: labels(), 1: labels()}
        methods = {"base": {0: [], 1: []}, "alt": {0: [[0, 0, 1, 1, 0.8]], 1: []}}
        out = evaluate(methods, gt, draws=20, fppi=1)
        self.assertIsNone(out["methods"]["alt"]["1"]["recall"])
        self.assertIsNone(out["paired"]["alt"]["1"]["all"]["delta_pp"])
        self.assertEqual(out["paired"]["alt"]["1"]["all"]["valid_draws"], 0)
        self.assertEqual(
            out["paired"]["alt"]["1"]["auxiliary"]["delta_empty_fppi"], 0.5
        )
        json.dumps(out, allow_nan=False)

    def test_malformed_inputs_fail(self):
        gt = {0: labels([1, 2, 3, 4])}
        for pred in (
            {},
            {0: [[0, 0, -2, 5, 0.2]]},
            {0: [[1, 2, 4, 8, np.nan]]},
            {0: np.zeros((0, 4))},
        ):
            with self.assertRaises(ValueError):
                point(pred, gt)
        for option in (
            {"image_wh": {}},
            {"fppi": [0.1, 0.1]},
            {"fppi": -1},
            {"scene_ids": [None]},
            {"iou": 2},
            {"pre_nms": {"bad": {0: []}}},
        ):
            with self.assertRaises(ValueError):
                point({0: []}, gt, **option)

    def test_no_raw_no_causal_claim(self):
        r0, r1 = [0, 0, 20, 20], [7, 0, 20, 20]
        gt = {0: labels(r0, r1)}
        d = point({0: [r0 + [0.9]]}, gt)["0.1"]
        self.assertEqual(d["neighbor_pairs"]["only_one"], 1)
        self.assertNotIn("nms_compatible", d["misses"])
        self.assertEqual(d["near_misses"]["match_competition"], 1)

    def test_raw_near_suppression_and_rescue(self):
        for dx in (
            6,
            8,
        ):  # The surviving neighbor can also overlap the missed face above IoU 0.5.
            a, b = [0, 0, 20, 20], [dx, 0, 20, 20]
            gt = {0: labels(a, b)}
            ref = {0: [a + [0.9]]}
            pre = {0: [a + [0.9], b + [0.8]]}
            out = evaluate(
                {"base": ref, "alt": pre}, gt, pre_nms={"base": pre}, draws=0, fppi=0.1
            )
            d = out["methods"]["base"]["0.1"]
            self.assertEqual(d["near_misses"]["nms_compatible"], 1)
            self.assertEqual(sum(d["misses"].values()), 1)
            self.assertEqual(out["paired"]["alt"]["0.1"]["near"]["rescued"], 1)
            self.assertEqual(
                out["paired"]["alt"]["0.1"]["auxiliary"]["delta_both_neighbors_pp"],
                100.0,
            )

    def test_changed_survivor_or_weak_overlap_not_suppression(self):
        a, b = [0, 0, 20, 20], [8, 0, 20, 20]
        gt = {0: labels(a, b)}
        ref = {0: [a + [0.9]]}
        raw = {0: [a + [0.88], b + [0.8]]}
        d = point(ref, gt, pre_nms={"base": raw})["0.1"]
        self.assertEqual(d["near_misses"]["nms_compatible"], 0)
        self.assertEqual(d["near_misses"]["pre_only_other"], 1)
        raw[0][0][-1] = 0.9
        d = point(ref, gt, pre_nms={"base": raw}, nms_iou=0.55)["0.1"]
        self.assertEqual(d["near_misses"]["nms_compatible"], 0)

    def test_paired_nms_support_both_arms_needed(self):
        a, b = [0, 0, 20, 20], [6, 0, 20, 20]
        gt = {i: labels(a, b) for i in range(8)}
        ref = {k: [a + [0.90]] for k in gt}
        alt = {k: [a + [0.90], b + [0.85]] for k in gt}
        methods = {"base": ref, "ours": alt}
        d = evaluate(
            methods, gt, pre_nms={"base": alt, "ours": alt}, fppi=0.1, draws=30
        )
        e = d["paired"]["ours"]["0.1"]["auxiliary"]
        self.assertEqual(e["delta_near_nms_compatible_pp"], -50.0)
        self.assertEqual(e["delta_near_nms_compatible_pp_ci95"], [-50.0, -50.0])
        d = evaluate(methods, gt, pre_nms={"base": alt}, fppi=0.1, draws=30)
        e = d["paired"]["ours"]["0.1"]["auxiliary"]
        self.assertIsNone(e["delta_near_nms_compatible_pp"])
        self.assertIsNone(e["delta_near_nms_compatible_pp_ci95"])

    def test_rescues_and_regressions_are_separate(self):
        gt = {i: labels([0, 0, 10, 10]) for i in range(6)}

        def found(indexes):
            return {i: ([[0, 0, 10, 10, 0.9]] if i in indexes else []) for i in gt}

        out = evaluate(
            {
                "base": found([0, 1, 2]),
                "tiles": found([1, 2, 3]),
                "ours": found([1, 2, 3, 4]),
            },
            gt,
            draws=20,
            fppi=0,
            contrasts={"vs_tiles": ("tiles", "ours")},
        )
        d = out["paired"]["ours"]["0"]["all"]
        self.assertEqual((d["rescued"], d["lost"], d["net_tp"]), (2, 1, 1))
        self.assertAlmostEqual(d["delta_pp"], 100 / 6)
        self.assertAlmostEqual(d["recovered_fraction"], 2 / 3)
        self.assertEqual(out["paired"]["vs_tiles"]["0"]["all"]["lost"], 0)
        self.assertIsNone(d["positive_simultaneous"])


class ResamplingTests(unittest.TestCase):
    def test_all_scene_members_stay_together(self):
        k = bootstrap.codes(
            ["a", "b", "c", "d"], {"a": "q", "b": "p", "c": "q", "d": "y"}
        )
        direct = np.vstack([w for _, w in bootstrap.samples(k, 101, 93, 13)])
        alternate = np.vstack([w for _, w in bootstrap.samples(k, 101, 93, 7)])
        np.testing.assert_equal(direct, alternate)
        np.testing.assert_equal(direct[:, 0], direct[:, 2])
        np.testing.assert_equal(direct[:, [0, 1, 3]].sum(1), 3)
        self.assertTrue((direct.sum(1) != 4).any())

    def test_cutoff_matches_slow_expanded_ties(self):
        rng = np.random.default_rng(38)
        truth = matching.Truth.create({i: labels() for i in range(9)})
        raw = {
            i: np.column_stack([np.ones((40, 4)), rng.integers(0, 8, 40) / 7])
            for i in truth.keys
        }
        state = matching.Matches.create(truth, raw)
        weights = rng.integers(0, 5, (70, 9))
        budgets = [0, 0.1, 1, 10, 39, 40]
        cut = matching.thresholds(state, weights, budgets)
        for i, w in enumerate(weights):
            expanded = sorted(
                [
                    float(row[-1])
                    for j in truth.keys
                    for row in raw[j]
                    for _ in range(w[j])
                ],
                reverse=True,
            )
            for j, b in enumerate(budgets):
                index = int(np.floor(b * sum(w) + 1.0e-10))
                target = expanded[index] if index < len(expanded) else -np.inf
                self.assertEqual(cut[i, j], target)

    def test_bootstrap_recomputes_budget_and_denominator(self):
        gt = {
            0: labels([0, 0, 12, 12]),
            1: labels([0, 0, 12, 12], [40, 30, 20, 10]),
            2: labels(),
            3: labels([0, 0, 12, 12]),
        }
        base = {
            0: [[0, 0, 12, 12, 0.5]],
            1: [[40, 30, 20, 10, 0.8]],
            2: [[40, 40, 5, 5, 0.7]],
            3: [],
        }
        alt = {
            0: [[0, 0, 12, 12, 0.71]],
            1: [[40, 30, 20, 10, 0.6], [0, 0, 12, 12, 0.4]],
            2: [[40, 40, 5, 5, 0.64]],
            3: [[0, 0, 12, 12, 0.68]],
        }
        t = matching.Truth.create(gt)
        m = {
            k: matching.Matches.create(t, p)
            for k, p in {"base": base, "alt": alt}.items()
        }
        labels_ = np.array([0, 0, 1, 2])
        bs = bootstrap.curves(t, m, {"alt": ("base", "alt")}, labels_, (0.25,), 41, 77)[
            "alt", 0.25
        ]
        first = np.vstack([w for _, w in bootstrap.samples(labels_, 41, 77, 41)])
        expected = []
        expected_counts = []
        expected_empty = []
        for w in first:
            ids = np.repeat(np.arange(4), w)
            by_key = {j: gt[i] for j, i in enumerate(ids)}
            winners = []
            empty = []
            for pred in (base, alt):
                explicit = {j: pred[i] for j, i in enumerate(ids)}
                result = point(explicit, by_key, fppi=0.25)["0.25"]
                winners.append(result["tp"])
                empty.append(result["empty"]["fppi"])
            denom = sum(len(gt[i][0]) for i in ids)
            net = winners[1] - winners[0]
            expected.append(100 * net / denom if denom else np.nan)
            expected_counts.append(net)
            expected_empty.append(
                empty[1] - empty[0] if empty[0] is not None else np.nan
            )
        np.testing.assert_allclose(bs["delta"][:, 0], expected, equal_nan=True)
        np.testing.assert_allclose(bs["net"][:, 0], expected_counts)
        np.testing.assert_allclose(bs["aux"][:, 0], expected_empty, equal_nan=True)
        self.assertGreater(len(set(expected_counts)), 1)

    def test_identical_predictions_zero_even_under_grouping(self):
        gt = {i: labels([0, 0, 20, 20]) for i in range(30)}
        pred = {i: [[0, 0, 20, 20, 0.8]] if i % 2 else [] for i in gt}
        out = evaluate(
            {"base": pred, "same": pred},
            gt,
            scene_ids={k: k // 2 for k in gt},
            draws=201,
        )
        r = out["paired"]["same"]["0.1"]["all"]
        self.assertEqual(r["ci95_pp"], [0.0, 0.0])
        self.assertEqual(r["changed_scenes"], 0)
        self.assertIsNone(r["positive_simultaneous"])

    def test_simultaneous_family_has_support_and_exact_seed_replay(self):
        gt = {i: labels([0, 0, 10, 10]) for i in range(60)}
        a = {i: [] for i in gt}
        b = {i: [[0, 0, 10, 10, 0.9]] if i % 3 else [] for i in gt}
        inputs = {"base": a, "new": b}
        out = evaluate(inputs, gt, seed=2, draws=250)
        self.assertEqual(out, evaluate(inputs, gt, seed=2, draws=250))
        row = out["paired"]["new"]["0.1"]["all"]
        self.assertTrue(row["positive_simultaneous"])
        self.assertGreater(row["simultaneous_lower95_pp"], 0)
        self.assertLessEqual(row["simultaneous_lower95_pp"], row["delta_pp"])
        self.assertEqual(out["protocol"]["uncertainty"]["family_size"], 6)
