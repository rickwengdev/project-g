"""Recompute paper summaries and statistical gates from frozen per-weight records."""

import csv
import json
import unittest

import numpy as np

from experiments.l4.registry import family
from experiments.robust.data import digest

from .core import DIRECT, FAMILIES, FILES, LOCK, ORIGINAL, OUT, PLAN, ROOT
from .panels import SPLITS
from .report import read


class Evidence(unittest.TestCase):
    def test_macros(self):
        result = read("blind")
        self.assertEqual(result["freeze"], digest(LOCK))
        self.assertEqual(len(result["under24"]), 13)
        for s, p in result["panels"].items():
            self.assertIn(s, SPLITS)
            self.assertEqual(set(p["models"]), set(FILES))
            for arm, v in p["macro"].items():
                for metric in ["ap50", "ap75"]:
                    vals = [
                        np.mean(
                            [
                                p["models"][k][arm][metric]
                                for k in ORIGINAL
                                if family(k) == g
                            ]
                        )
                        for g in FAMILIES
                    ]
                    self.assertAlmostEqual(v[metric], np.mean(vals))
                    self.assertAlmostEqual(
                        v[metric + "_pp"],
                        100 * (v[metric] - p["macro"]["base"][metric]),
                    )
                if arm in DIRECT:
                    self.assertAlmostEqual(v["vs_base"]["pp"], v["ap50_pp"])
                    self.assertAlmostEqual(v["strict_vs_base"]["pp"], v["ap75_pp"])
                    self.assertLessEqual(
                        v["vs_base"]["lower8_pp"], v["vs_base"]["ci95_pp"][0]
                    )
            for m in ["ap50", "ap75"]:
                self.assertAlmostEqual(
                    sum(p["components"][m].values()), p["macro"]["adapt"][m + "_pp"]
                )
        for arm in DIRECT:
            passed = all(
                p["macro"][arm]["vs_base"]["lower8_pp"] > 0
                and p["macro"][arm]["ap75_pp"] >= -1
                and sum(q[arm]["ap50_pp"] > 0 for q in p["family"].values()) >= 5
                for p in result["panels"].values()
            )
            self.assertEqual(passed, result["decision"][arm]["passes"])
        specific = all(
            p["macro"]["adapt"]["vs_" + c]["lower8_pp"] > 0
            for p in result["panels"].values()
            for c in ["equal", "shuffle"]
        )
        self.assertEqual(specific, result["decision"]["weight_specific"])

    def test_blind_integrity(self):
        result = read("blind")["panels"]
        for s in SPLITS:
            for k in FILES:
                r = result[s]["models"][k]
                self.assertEqual(set(r), set(PLAN["controls"]))
                self.assertEqual(
                    r["base"]["target_count"], read("panels/lock")["panels"][s]["faces"]
                )
                for a in DIRECT:
                    v = r[a]
                    self.assertTrue(np.isfinite(v["replay_ap50"]))
                    self.assertLess(abs(v["replay_gap_pp"]), 0.05)
                    self.assertAlmostEqual(
                        v["vs_base"]["pp"], (v["ap50"] - r["base"]["ap50"]) * 100
                    )
                path = ROOT / "cache" / f"{k}_{s}.npz"
                self.assertEqual(
                    path.with_suffix(".ok").read_text(),
                    digest(LOCK) + " " + digest(path),
                )

    def test_rotation_and_replay(self):
        for s, p in read("rotation")["panels"].items():
            self.assertEqual(len(p["destination_rows"]), 22)
            self.assertEqual(p["between_n"], 56)
            self.assertEqual(len(p["shuffle_macro_pp"]), 12)
            blind = read("blind")["panels"][s]
            self.assertAlmostEqual(
                p["shuffle_macro_pp"][0], blind["macro"]["shuffle"]["ap50_pp"]
            )
            for row in p["destination_rows"].values():
                self.assertTrue(set(ORIGINAL).issubset(row))
                self.assertEqual(len(row), 32)
            self.assertEqual(len(read("diagnosis")["panels"][s]["seed_macro_pp"]), 5)
            for r in read("ambiguity")["model_panels"][s].values():
                for m in DIRECT:
                    self.assertLessEqual(r[m]["max_excess"], 1.0e-10)
                    for q in ["50", "75"]:
                        self.assertLessEqual(
                            r[m]["stable_bound_" + q]
                            + r[m]["gain_" + q]
                            + r[m]["loss_" + q],
                            r[m]["pairs"],
                        )

    def test_controls(self):
        for label in ["probe", "nonnegative"]:
            r = read(label)
            self.assertEqual(r["freeze"], digest(LOCK))
            self.assertEqual(set(r["conditional_proposals"]), set(FILES))
            for k, theta in r["conditional_proposals"].items():
                self.assertTrue(np.all(np.asarray(theta)[:, 2:] == 0))
                if not np.any(theta):
                    for p in r["panels"].values():
                        self.assertAlmostEqual(p["output"][k]["change_pp"]["pp"], 0)

    def test_public_and_clock(self):
        public = read("public")
        timer = read("timing")
        for item in [public, timer]:
            self.assertEqual(item["lock"], digest(LOCK))
            self.assertEqual(set(item["models"]), set(FILES))
        self.assertEqual(timer["frames"], 60)
        for k, r in public["models"].items():
            if r["cached"]:
                prev = json.loads((OUT.parent / "l4/public.json").read_text())
                self.assertEqual(r["base"], prev["models"][k]["base"])
            for mode in ("base", *DIRECT):
                self.assertEqual(set(r[mode]), {"easy", "medium", "hard"})
                self.assertTrue(all(0 <= v <= 1 for v in r[mode].values()))
                t = timer["models"][k][mode]
                self.assertTrue(0 < t["p50_ms"] <= t["p95_ms"])

    def test_exports(self):
        for filename, n in [("results", 1584), ("rotation", 1760), ("wider", 66)]:
            with (OUT / (filename + ".csv")).open(
                encoding="utf-8-sig", newline=""
            ) as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), n)
            self.assertFalse(any(None in r for r in rows))


if __name__ == "__main__":
    unittest.main()
