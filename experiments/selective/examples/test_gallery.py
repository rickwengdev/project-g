"""Verify the exported gallery without opening any photographs or blind panels."""

import json
import unittest
from collections import Counter

from .core import BUDGETS, METHODS, PRIVATE, REPORT


class Gallery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((REPORT / "examples.json").read_bytes())
        cls.rows = cls.report["examples"]

    def test_same_payload(self):
        self.assertEqual(
            (REPORT / "examples.json").read_bytes(),
            (PRIVATE / "examples.json").read_bytes(),
        )
        self.assertEqual(len({r["id"] for r in self.rows}), 6)
        self.assertNotIn("data:image", json.dumps(self.report))

    def test_cutoffs_and_reverse_map(self):
        for row in self.rows:
            gt = row["gt"]
            for m in METHODS:
                matrix = row["pred"][m]
                self.assertEqual([x["index"] for x in matrix], list(range(len(matrix))))
                for b in BUDGETS:
                    cut = self.report["cutoffs"][m][b]
                    included = [x for x in matrix if x["xywhscore"][4] > cut]
                    count = Counter(x["status"] for x in included)
                    summary = row["by_budget"][b][m]
                    for code in ("tp", "fp", "ignore"):
                        self.assertEqual(count[code], summary[code])
                    pairs = [x["gt"] for x in included if x["status"] == "tp"]
                    self.assertEqual(sorted(pairs), summary["tp_gt"])
                    self.assertEqual(len(set(pairs)), len(pairs))
                    self.assertEqual(
                        set(pairs) | set(summary["miss_gt"]),
                        {g["index"] for g in gt if g["valid"]},
                    )
                    if b == "0.1":
                        for r in gt:
                            idx = r["hit"][m]
                            self.assertEqual(r["index"] in pairs, idx is not None)
                            if idx is not None:
                                self.assertEqual(matrix[idx]["gt"], r["index"])

    def test_recovery_and_losses(self):
        for row in self.rows:
            for b in BUDGETS:
                current = row["by_budget"][b]
                q = set(current["quartet_dynamic"]["tp_gt"])
                for ref in ("y7", "quartet_vote"):
                    p = set(current[ref]["tp_gt"])
                    x = row["differences"][b]["quartet_dynamic_vs_" + ref]
                    self.assertEqual(sorted(q - p), x["rescued"])
                    self.assertEqual(sorted(p - q), x["lost"])
                    self.assertEqual(len(q) - len(p), x["net_tp"])
            if row["role"].startswith("tiny_"):
                for i in row["focus_gt"]:
                    r = row["gt"][i]
                    self.assertTrue(r["tiny"])
                    self.assertIsNone(r["hit"]["y7"])
                    self.assertIsNotNone(r["hit"]["quartet_vote"])
                    self.assertIsNotNone(r["hit"]["quartet_dynamic"])
        self.assertTrue(any(e["lost"] for e in self.rows))

    def test_focus_inside_and_full_context(self):
        for e in self.rows:
            x, y, w, h = e["focus_xywh"]
            self.assertGreaterEqual(w, 320)
            self.assertGreaterEqual(h, 210)
            self.assertLessEqual(x + w, e["wh"][0])
            self.assertLessEqual(y + h, e["wh"][1])
            for i in e["focus_gt"]:
                a, b, u, v = e["gt"][i]["xywh"]
                self.assertGreaterEqual(a, x)
                self.assertGreaterEqual(b, y)
                self.assertLessEqual(a + u, x + w)
                self.assertLessEqual(b + v, y + h)
