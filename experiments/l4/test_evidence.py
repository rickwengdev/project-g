"""Independent checks of final coverage and arithmetic. Requires the archived experiment."""

import csv
import hashlib
import json
import unittest
from zipfile import ZipFile

import numpy as np

from .common import OUT, PLAN, PROJECT, ROOT
from .confirm_data import table
from .convert import compile_bytes
from .deploy import resolve
from .novel import _panel
from .registry import FILES, LOCK, family
from .report import load


class Evidence(unittest.TestCase):
    def test_alignment(self):
        panels = load("blind")["panels"] | {"fddb256": load("extra")}
        groups = sorted({family(k) for k in FILES} - {"YOLOv5"})
        self.assertEqual(len(groups), 7)
        for name, x in panels.items():
            self.assertEqual(x["unseen"], groups)
            self.assertEqual(set(x["models"]), set(FILES))
            for r in x["models"].values():
                self.assertEqual(set(r), set(PLAN["arms"]))
                for v in r.values():
                    self.assertAlmostEqual(
                        100 * (v["ap50"] - r["base"]["ap50"]), v["delta_pp"], places=8
                    )
                    self.assertTrue(0 <= v["ap75"] <= 1 and 0 <= v["ap50"] <= 1)
                    self.assertGreaterEqual(v["proposals"], v["kept"])
                self.assertLess(abs(r["zero"]["replay_gap_pp"]), 0.001)
            sens = load("sensitivity")["panels"][name]
            for key in PLAN["arms"]:
                values = [
                    np.mean(
                        [
                            r[key]["delta_pp"]
                            for k, r in x["models"].items()
                            if family(k) == g
                        ]
                    )
                    for g in groups
                ]
                self.assertAlmostEqual(np.mean(values), x["macro"][key]["pp"], places=9)
            self.assertAlmostEqual(
                sum(sens["components_pp"].values()), x["macro"]["zero"]["pp"]
            )
            self.assertEqual(len(sens["seed_macro_ap50_pp"]), 5)
            self.assertAlmostEqual(
                np.mean(
                    [
                        np.mean(
                            [
                                r["zero"]["ap75"] - r["base"]["ap75"]
                                for k, r in x["models"].items()
                                if family(k) == g
                            ]
                        )
                        for g in groups
                    ]
                )
                * 100,
                sens["paired_macro_ap75"]["pp"],
            )
        winners = [
            g
            for g in groups
            if all(panels[s]["family"][g]["zero"]["pp"] > 0 for s in ("oi", "ufdd"))
        ]
        self.assertEqual(winners, load("blind")["positive_on_both"])
        self.assertFalse(load("blind")["passed"])

    def test_confirmation(self):
        lock = load("freeze")
        records = load("confirm_results")
        summary = load("confirm_lock")
        self.assertEqual(len(summary["models"]), 7)
        older = {
            "oi": json.loads((ROOT / "audit_oi.json").read_text()),
            "ufdd": json.loads((ROOT / "audit_ufdd.json").read_text()),
            "fddb": _panel(),
        }
        for name, x in records["panels"].items():
            self.assertEqual(x["count"], len(table(name)))
            self.assertEqual(len(set(table(name).values())), 256)
            self.assertFalse(set(table(name).values()) & set(older[name].values()))
            self.assertFalse(set(table(name)) & set(older[name]))
            self.assertEqual(set(x["models"]), set(summary["models"]))
            for k in x["models"]:
                self.assertEqual(
                    lock["models"][k]["before"]["conv_mac"],
                    min(
                        lock["models"][j]["before"]["conv_mac"]
                        for j in FILES
                        if family(k) == family(j)
                    ),
                )
            gap = (
                np.mean(
                    [
                        r["shift"]["ap50"] - r["base"]["ap50"]
                        for r in x["models"].values()
                    ]
                )
                * 100
            )
            self.assertAlmostEqual(gap, x["shift_vs_base"]["pp"])
        self.assertEqual(
            records["passed"],
            all(x["shift_vs_base"]["lower3"] > 0 for x in records["panels"].values()),
        )

    def test_portable_package(self):
        actual = PROJECT / "output/l4/project-g-transfer.zip"
        ref = load("package")
        self.assertEqual(hashlib.sha256(actual.read_bytes()).hexdigest(), ref["sha256"])
        with ZipFile(actual) as z:
            self.assertEqual(
                set(z.namelist()),
                {"convert.py", "README.md", "layouts.json", "requirements.txt"},
            )
            for k in z.namelist():
                self.assertEqual(
                    hashlib.sha256(z.read(k)).hexdigest(), ref["entry_hashes"][k]
                )
        for k, x in load("confirm_lock")["models"].items():
            self.assertEqual(load("portable")["shift"][k], x["sha256"])
        with self.assertRaises(ValueError):
            resolve("scrfd10", "shift")
        with self.assertRaises(ValueError):
            compile_bytes(FILES["scrfd10"], "shift")

    def test_rotation(self):
        result = load("rotation")
        self.assertEqual(set(result["sources"]), set(FILES))
        for s, d in result["deltas"].items():
            self.assertEqual(set(d), set(FILES))
            self.assertTrue(all(set(v) == set(FILES) | {"base"} for v in d.values()))
            r = result["aggregate"][s]
            matrix = r["family_delta_pp"]
            scores = [
                v for k, cols in matrix.items() for j, v in cols.items() if j != k
            ]
            self.assertEqual(len(scores), 56)
            self.assertEqual(sum(v > 0 for v in scores), r["positive_pairs"])
            self.assertAlmostEqual(np.mean(scores), r["cross_family_pp"])

    def test_public_and_files(self):
        ref = hashlib.sha256(LOCK.read_bytes()).hexdigest()
        for label in ["public", "timing", "rotation", "blind"]:
            x = load(label)
            self.assertEqual(x["lock_sha256" if label == "blind" else "lock"], ref)
            if label in ["public", "timing"]:
                self.assertEqual(set(x["models"]), set(FILES))
        for r in load("public")["models"].values():
            self.assertEqual(set(r), {"base", "zero"})
            for d in r.values():
                self.assertEqual(set(d), {"easy", "medium", "hard"})
                self.assertTrue(all(0 <= v <= 1 for v in d.values()))
        for name, rows in [("results", 756), ("transfer", 1323)]:
            with (OUT / (name + ".csv")).open(encoding="utf-8-sig") as f:
                self.assertEqual(len(list(csv.DictReader(f))), rows)


if __name__ == "__main__":
    unittest.main()
