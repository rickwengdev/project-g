"""Check the published evidence without local photos, weights or GPU access."""

import json
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / "reports/budget"


def record(key):
    return json.loads((BASE / f"{key}.json").read_text())


class Evidence(unittest.TestCase):
    def test_budget_equivalence(self):
        c = record("freeze")["cost"]
        self.assertEqual(len(c), 12)
        for k in ["pruned", "geometry", "temperature", "yolo"]:
            self.assertEqual((c[k]["conv_mac"], c[k]["conv"]), (23999385600, 88))
        for k in ["light", "other", "compact", "yolo"]:
            self.assertLessEqual(c[k]["total_mac"], 24_000_000_000)
            self.assertFalse(record("decision")[k]["passes"])

    def test_same_outputs_and_two_independent_apis(self):
        labels = record("freeze")["cost"].keys()
        for s, n in [("wider", 3226), ("oi", 512), ("ufdd", 512)]:
            rows = record(s)
            self.assertEqual(rows["paired_draws"], 4000)
            self.assertEqual(rows["images"], n)
            self.assertEqual(rows["results"].keys(), labels)
            self.assertEqual(rows["unit"], "event" if s == "wider" else "image")
            for k, v in rows["results"].items():
                for metric in v["ap"].values():
                    self.assertTrue(0 <= metric <= 1)
                if s != "wider":
                    self.assertAlmostEqual(
                        v["ap"]["overall"], v["display"]["ap50"], places=9
                    )
            for k, comparisons in rows["comparisons"].items():
                for b, metrics in comparisons.items():
                    for level, result in metrics.items():
                        expected = 100 * (
                            rows["results"][k]["ap"][level]
                            - rows["results"][b]["ap"][level]
                        )
                        self.assertAlmostEqual(result["pp"], expected, places=8)
                        self.assertLessEqual(result["lower16_pp"], result["ci95_pp"][0])

    def test_timing_coverage(self):
        for backend in ["cpu", "coreml"]:
            measured = record("timing")[backend]["ms"]
            self.assertEqual(measured.keys(), record("freeze")["cost"].keys())
            for item in measured.values():
                self.assertTrue(0 < item["p50_ms"] <= item["p95_ms"])

    def test_no_ranking_claim_from_coverage(self):
        data = record("mechanism")["wider"]
        self.assertGreater(data["raw"]["yolo"]["n"], data["raw"]["geometry"]["n"])
        self.assertGreater(data["common"]["yolo"]["fraction_of_parent"], 0.99)
        self.assertLess(abs(data["common"]["yolo"]["exact_delta_pp"]["hard"]), 0.001)


if __name__ == "__main__":
    unittest.main()
