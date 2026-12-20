"""Cross-check native inference, NMS, flip and source geometry on analytic arrays."""

import hashlib
import unittest
from io import BytesIO
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .. import fields, models
from ..heavy import models as heavy
from ..public import catalog, pg_models
from . import bank, views, worker


class View(unittest.TestCase):
    def test_selection(self):
        for v in chain.from_iterable(bank.PHASES.values()):
            self.assertEqual(bank.view_name(*bank.parse(v)), v)
        for v in bank.PHASES:
            cfg = bank.recipe(v)
            self.assertEqual(sum(map(len, cfg["keys"].values())), 7834)

    def test_flip(self):
        p = np.zeros((261, 323, 3), "u1")
        p[:, 4] = 255
        x, geom, crop = views.prepare(p, "y7", 640, True)
        self.assertEqual(x.shape, (1, 3, 640, 640))
        self.assertGreater(x[0, 0, 320].argmax(), 620)
        self.assertEqual(geom[0], 640 / 323)
        self.assertEqual(crop, (0, 0, 323, 261))

    def test_native(self):
        rng = np.random.default_rng(24)
        with TemporaryDirectory() as d:
            file = Path(d) / "nms.cpp"
            file.write_bytes(catalog.nms_code())
            nms = pg_models.Suppression(file, Path(d))
            for n in (0, 45, 48, 980, 7000):
                raw = rng.uniform(
                    [0, 0, 6, 7, 0.0501, 0], [634, 634, 116, 117, 1, 3], size=(n, 6)
                ).astype("f")
                raw[:, 5] = raw[:, 5].astype(int)
                y = views.suppress(raw, nms)
                np.testing.assert_array_equal(y[:, :5], nms(raw[:, :5]))
                np.testing.assert_array_equal(y, views.suppress(raw, None))

    def test_cpu(self):
        pics = [fields.generate(i)[70:510] for i in (0, 4)]
        original = {**models.FILES, **heavy.FILES}
        for k, edge in [
            ("y7", 640),
            ("y7", 1280),
            ("y7", 1920),
            ("m6l", 640),
            ("m6l", 1280),
            ("scrfd10", 1280),
            ("scrfd34", 640),
            ("scrfd05", 1920),
        ]:
            src = original[k].read_bytes()
            model, meta = views.model_graph(
                k, src, edge, hashlib.sha256(src).hexdigest()
            )
            self.assertEqual(meta["shape"], [edge, edge])
            session, opts = worker.backend.session(model, False)
            del src, model
            raw, n, m, _ = worker.execute(
                session, None, k, edge, False, pics, [0, 1], float("inf")
            )
            self.assertEqual(n, 2)
            self.assertGreater(m, 0)
            with np.load(BytesIO(raw)) as z:
                self.assertEqual(z["x"].shape, (m, 6))
                self.assertEqual(z["n"].sum(), m)
                self.assertTrue(np.isin(z["x"][:, 5], [8, 16, 32]).all())
                if k == "y7" and edge == 640:
                    probe = models.capture(k, coreml=False)
                    from experiments.l4.common import finish

                    baseline = np.concatenate(
                        [finish(models.replay(k, probe(im)))[:, :5] for im in pics]
                    )
                    np.testing.assert_array_equal(
                        z["x"][z["x"][:, 4] > 0.05, :5], baseline
                    )
            print(k, edge, opts["provider"], m, flush=True)
            del session


if __name__ == "__main__":
    unittest.main()
