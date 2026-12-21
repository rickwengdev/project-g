"""Check real project loading and one-pass analysis with no camera or private image."""

import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch as mock

import numpy as np

from experiments.l4.common import finish
from experiments.selective import fields, models

from ..common import BASE, DATA, read
from . import calibrate as cal
from . import deploy, heavier, patch


class Deployment(unittest.TestCase):
    def test_pins(self):
        self.assertEqual(set(deploy.catalog()), set(cal.KEYS) | set(deploy.larger.KEYS))
        for k, r in deploy.catalog().items():
            if k in deploy.larger.KEYS:
                rec = read(heavier.LOCK)["models"][k]
                self.assertEqual(r["source"], rec["base"]["sha256"])
                self.assertEqual(r["output"], rec["output"]["sha256"])
                continue
            self.assertEqual(
                r["source"], read(cal.LOCK)["models"][k]["source"]["sha256"]
            )
        with self.assertRaises(ValueError):
            deploy.resolve("y5p", "folded")
        with self.assertRaises(ValueError):
            deploy.resolve("y7", "other")

    def test_sources(self):
        net_calls = []
        x = np.array([[12, 34, 15, 20, 0.88, 0]], "f")

        def model(k, path, coreml):
            def predict(im):
                net_calls.append((k, path, coreml))
                return x

            return predict

        e = read(cal.LOCK)["models"]["yunet"]
        with (
            mock.object(models, "capture", model),
            mock.object(models, "replay", lambda k, t: t),
        ):
            for j, a in enumerate(deploy.MODES):
                q = deploy.detector("yunet", a)(np.zeros((320, 640, 3), "u1"))
                self.assertEqual(len(net_calls), j + 1)
                self.assertEqual(q.shape, (1, 5))
                if a in ("plain", "minimax"):
                    b = cal.apply(
                        e,
                        "constant4" if a == "plain" else "worst4",
                        finish(x)[:, :5],
                        (640, 320),
                    )
                    np.testing.assert_allclose(q, b)

    def test_no_overwrite(self):
        with TemporaryDirectory(dir=DATA) as f:
            p = Path(f) / "unit.onnx"
            patch.write(b"example", p)
            with self.assertRaises(FileExistsError):
                patch.write(b"other", p)
            self.assertEqual(p.read_bytes(), b"example")
            with self.assertRaises(ValueError):
                patch.update(b"other", deploy.catalog()["yunet"])

    def test_real_cli(self):
        with TemporaryDirectory(dir=DATA) as d:
            p = Path(d) / "arrays.png"
            self.assertTrue(fields.cv2.imwrite(str(p), fields.generate(2)))
            for a in deploy.MODES:
                out = subprocess.run(
                    [
                        str(BASE / "face"),
                        "detect",
                        str(p),
                        "--backbone",
                        "yunet",
                        "--variant",
                        "delta-" + a,
                        "--threshold",
                        ".05",
                    ],
                    capture_output=True,
                    check=True,
                    text=True,
                    timeout=60,
                )
                values = json.loads(out.stdout)
                self.assertTrue(values)
                self.assertIn("box_xyxy", str(values))


if __name__ == "__main__":
    unittest.main()
