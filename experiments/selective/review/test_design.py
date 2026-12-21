"""Isolated synthetic audits of selected frozen evaluator functions.

Import only named function definitions from checked local sources, never their
module-level data loading. No detector is created and no calibration cache,
prediction array, image, or evaluation annotation is read. Numerical tests use
synthetic boxes, GT, readout cells, and receipts.
"""

import ast
import hashlib
import json
from collections import defaultdict
from itertools import product
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
from scipy.sparse import csr_matrix

from silicon import indexed_nms

from .forecast import BASE, LOCK, PARAMS, groups


def frozen(name, functions, **env):
    """Retain only whitelisted definitions and fail closed on source changes."""
    source = "experiments/" + name + ".py"
    path = BASE / source
    raw = path.read_bytes()
    expected = json.loads(LOCK.read_text())["files"][source]
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Not the locked implementation: " + source)
    tree = ast.parse(raw, filename=str(path))
    use = set(functions.split())
    tree.body = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in use
    ]
    if {n.name for n in tree.body} != use:
        raise ValueError("Missing definition")
    env["np"] = np
    exec(compile(tree, str(path), "exec"), env)  # noqa: S102 - selected functions from the locked source digest only
    return SimpleNamespace(**{k: env[k] for k in use})


def reference():
    a = frozen("frontier/wider_ap", "flags")
    b = frozen(
        "l4/evaluate",
        "measure",
        flags=a.flags,
        csr_matrix=csr_matrix,
        GRID=1 - np.arange(1, 1001) / 1000,
    )
    c = frozen("direction/verify_results", "direct")
    return b.measure, c.direct


def head():
    return frozen("l4/common", "finish", indexed_nms=indexed_nms)


def family_weights():
    state = json.loads(LOCK.read_text())
    labels = {k: e["family"] for k, e in state["models"].items()}
    return (
        state,
        groups(state),
        frozen(
            "selective/score",
            "balanced decision interval weights",
            family=labels.__getitem__,
            METHODS=("cert", "field", "real"),
            PLAN=json.loads(PARAMS.read_text()),
            LEVEL=0.05 / 15,
            N=4000,
        ),
    )


def naive_nms(p):
    """Slow index-agnostic greedy suppression with continuous, not AP, extents."""
    kept = []
    for i in np.argsort(-p[:, 4], kind="stable")[:5000]:
        if p[i, 4] <= 0.05:
            continue
        x, y, w, h = p[i, :4].astype("d")
        overlap = False
        for j in kept:
            a, b, c, d = p[j, :4].astype("d")
            inter = max(0, min(a + c, x + w) - max(a, x)) * max(
                0, min(b + d, y + h) - max(b, y)
            )
            if inter and np.float32(inter / (w * h + c * d - inter)) > np.float32(0.4):
                overlap = True
                break
        if not overlap:
            kept.append(i)
            if len(kept) == 750:
                break
    return p[kept]


class Design(TestCase):
    def test_mac_and_membership(self):
        state, sets, f = family_weights()
        labels = {k: e["family"] for k, e in state["models"].items()}
        for k, e in state["models"].items():
            before = e["before"]
            if k.startswith("m6"):
                self.assertEqual(
                    before["conv_mac"],
                    before["convtranspose_mac"] + before["standard_mac"],
                )
            for a in ("cert", "field", "real"):
                for term in (
                    "conv_mac",
                    "total_mac",
                    "matmul_mac",
                    "nodes",
                    "conv",
                    "convtranspose_mac",
                ):
                    self.assertEqual(e[a]["cost"].get(term, 0), before.get(term, 0))
                self.assertEqual(e[a]["abstain"], not np.any(e["theta"][a]))
                if e[a]["abstain"]:
                    self.assertEqual(e[a]["cost"]["sha256"], before["sha256"])
                self.assertFalse(np.any(np.asarray(e["theta"][a])[:, 4]))
        self.assertEqual(len(sets["primary18"]), 18)
        for group in {labels[k] for k in sets["primary18"]}:
            one = {k: float(g == group) for k, g in labels.items()}
            self.assertAlmostEqual(f.balanced(one, sets["primary18"]), 0.125)
        one = {k: float(k.startswith("m6")) for k in labels}
        self.assertAlmostEqual(f.balanced(one, sets["new5"]), 0.5)
        self.assertAlmostEqual(f.balanced(one, sets["all26"]), 1 / 9)

    def test_scene_resampling(self):
        _, _, f = family_weights()
        c = json.loads(
            (BASE / "reports/selective/cohorts/scene_sensitivity.json").read_text()
        )
        self.assertEqual(
            c["main_lock_sha256"], json.loads(PARAMS.read_text())["locked_data"]
        )
        for r in c["by_domain"].values():
            ids = np.array(r["block_ids_in_sorted_key_order"])
            w = f.weights(r["n_blocks"])
            z = w[:, ids]
            self.assertEqual(z.shape, (4001, r["n_images"]))
            np.testing.assert_array_equal(z[0], 1)
            np.testing.assert_array_equal(w.sum(1), r["n_blocks"])
            np.testing.assert_array_equal(z.sum(1), w @ np.bincount(ids))
            if r["max_block"] > 1:
                self.assertGreater(np.ptp(z[1:].sum(1)), 0)

    def test_ap_denominator_and_fixed_binning(self):
        measure, direct = reference()
        truth = {
            "a": (
                np.array([[0.0, 0, 10, 10], [40, 40, 3, 4]]),
                np.array([True, False]),
            ),
            "b": (np.array([[20.0, 10, 4, 5]]), np.array([True])),
            "c": (np.empty((0, 4)), np.empty(0, bool)),
        }
        boxes = {
            "a": np.array(
                [[40, 40, 3, 4, 0.99], [0, 0, 10, 10, 0.95], [0, 0, 10, 10, 0.90]], "f"
            ),
            "b": np.array([[100, 100, 4, 5, 0.1]], "f"),
            "c": np.array([[0, 0, 1, 1, 0.975]], "f"),
        }
        # The 0.99 matched ignore does not contribute to either side.
        # One TP, preceded by an empty-frame FP; b always contributes a denominator.
        w = np.array([[1, 1, 1], [2, 1, 0], [1, 2, 0], [1, 0, 2], [4, 0, 0]], "d")
        a = measure(boxes, truth, w)
        np.testing.assert_allclose(
            a, [0.25, 2 / 3, 1 / 3, 1 / 3, 1], rtol=0, atol=1.0e-12
        )
        self.assertAlmostEqual(a[0], direct(boxes, truth)["ap50"])
        # Freeze original score calibration for bootstrap normalization.
        # Dropping the extreme FP changes per-resample re-normalization.
        p = {
            "a": np.array([[0.0, 0, 1, 1, 0.600002]]),
            "b": np.array([[5.0, 5, 2, 2, 0.600001]]),
            "c": np.array([[5.0, 5, 2, 2, 0.05], [7.0, 9, 1, 1, 0.01]]),
        }
        gt = {
            "a": (np.array([[0.0, 0, 1, 1]]), np.array([True])),
            "b": truth["c"],
            "c": truth["c"],
        }
        d = measure(p, gt, np.array([[1.0, 1, 0.0]]))[0]
        self.assertTrue(np.isfinite(d))
        self.assertEqual(d, 0.5)
        rerun = measure({k: p[k] for k in ["a", "b"]}, {k: gt[k] for k in ["a", "b"]})
        self.assertEqual(rerun[0], 1.0)

    def test_all_empty_and_constant_score_edge(self):
        measure, direct = reference()
        score = frozen("selective/score", "distribution", measure=measure)
        gt = {"a": (np.array([[0.0, 0, 1, 1]]), np.ones(1, bool))}
        p = {"a": np.empty((0, 5))}
        self.assertEqual(score.distribution(p, gt)[0], 0.0)
        with self.assertRaises(ValueError):
            direct(p, gt)
        # Keep this repro for reviewers. The double-checker does not handle
        # a constant score even though the main histogram path does.
        p["a"] = np.array([[0.0, 0, 1, 1, 0.8]])
        self.assertEqual(measure(p, gt)[0], 1.0)
        with np.errstate(invalid="ignore"):
            try:
                value = direct(p, gt)["ap50"]
            except ValueError:
                value = None
        self.assertNotEqual(value, 1.0)

    def test_nms_sparse_native_and_caps(self):
        f = head()
        rng = np.random.default_rng(808)
        for n in (0, 1, 47, 48, 49, 120):
            x = rng.uniform(
                [-500, -200, 20, 30, 0.051], [1350, 540, 130, 120, 1], (n, 5)
            )
            data = np.column_stack([x, np.arange(n)]).astype("f")
            if n > 10:
                data[:5, :4] = data[0, :4]
                data[:5, 4] = 0.9
            np.testing.assert_allclose(f.finish(data), naive_nms(data), rtol=0, atol=0)
        # At IoU .4 no suppression, at >.4 only the higher-confidence remains.
        for n in [47, 48]:
            a = np.array([[i * 12, 0, 7, 3, 0.9 - i * 0.001, i] for i in range(n)], "f")
            a[1, 0] = 3
            self.assertEqual(len(f.finish(a)), n)
            a[1, 0] = 2.95
            self.assertEqual(len(f.finish(a)), n - 1)
        n = 5020
        a = np.column_stack(
            [
                np.zeros((n, 2)),
                np.ones((n, 2)) * 10,
                np.linspace(0.9, 0.2, n),
                np.arange(n),
            ]
        ).astype("f")
        a[5000:, 0] = np.arange(20) * 100 + 100
        self.assertEqual(len(f.finish(a)), 1)
        n = 800
        a = np.array([[i * 10, 0, 7, 7, 0.8, i] for i in range(n)], "f")
        np.testing.assert_array_equal(f.finish(a)[:, 5], np.arange(750))

    def test_mixed_stride_and_physical_sources(self):
        fn = frozen("selective/frontier/six", "decode", FLOOR=0.005)
        z = np.zeros((1, 8400, 16), "f")
        z[:, :, 14] = 1
        z[0, [0, 6399, 6400, 7999, 8000, 8399], 15] = 0.9
        p = fn.decode([z], 1.0, 0.0, 0.0)
        np.testing.assert_array_equal(p[:, 5], [0, 0, 1, 1, 2, 2])
        fn = frozen("selective/frontier/yakhyo", "decode", FLOOR=0.005)
        z = np.zeros((1, 16800, 1), "f")
        z[0, [0, 12799, 12800, 15999, 16000, 16799], 0] = 0.9
        p = fn.decode(
            [np.ones((1, 16800, 4)), z, np.zeros((1, 16800, 10))], 1.0, 0.0, 0.0
        )
        np.testing.assert_array_equal(p[:, 5], [0, 0, 1, 1, 2, 2])
        np.testing.assert_array_equal(p[:, 2], [16, 16, 32, 32, 64, 64])

    def test_robust_interval_extrema(self):
        v = frozen("selective/peers", "lower independent risk", RATIO=1.25)
        rng = np.random.default_rng(150)
        for n in (1, 3, 7, 10):
            weights = np.asarray(list(product([1.0, 1.25], repeat=n)))
            for _ in range(7):
                x = rng.normal(size=n)
                gold = np.min((weights @ x) / weights.sum(1))
                self.assertAlmostEqual(v.lower(x)[0], gold, places=12)
                self.assertAlmostEqual(v.independent(x), gold, places=12)
        lo = rng.normal(size=(16, 2))
        hi = lo + rng.uniform(0, 1, (16, 2))
        d = rng.normal(size=(16, 2))
        expected = np.min(
            [
                ((np.where(mask, lo, hi) * 2 - d) * d).sum(1)
                for mask in product([True, False], repeat=2)
            ],
            axis=0,
        )
        np.testing.assert_allclose(v.risk(d, lo, hi), expected, atol=1.0e-12, rtol=0)

    def test_sign_and_squared_edge_normalization(self):
        v = frozen("selective/peers", "motion")
        p = np.array([[0.0, 0.0, 10.0, 5.0]])
        q = np.array([[1.0, -2.0, 14.0, 7.0]])
        m = v.motion(p, q)
        np.testing.assert_allclose(m, [[0.3, -0.2, 0.2, 0.2]], atol=1.0e-12, rtol=0)
        for a in [0, 1]:
            x = 0.1
            s = 0.03
            direct = np.array(
                [
                    (q[0, a] - p[0, a]) / p[0, a + 2],
                    (q[0, a] + q[0, a + 2] - p[0, a] - p[0, a + 2]) / p[0, a + 2],
                ]
            )
            gain = np.mean(direct**2 - (direct - np.array([x - s, x + s])) ** 2)
            self.assertAlmostEqual(
                float(gain), 2 * m[0, a] * x - x * x + 2 * m[0, a + 2] * s - s * s
            )

    def test_bias_is_not_one_to_one(self):
        arms = ["base"]
        # Neither duplicate is suppressed: IoU=2/10, both individually
        # match the same truth with inclusive IoU=7/11.
        p = np.array([[0.0, 0.0, 6.0, 8.0, 0.8, 0], [4, 0, 6, 8, 0.7, 0]], "f")
        c = SimpleNamespace(read=lambda *_: ({"a": p}, None, None))
        v = frozen(
            "selective/bias",
            "rows_for_model",
            capture=c,
            replay=lambda k, x, t=None: x,
            finish=head().finish,
            defaultdict=defaultdict,
            ARMS=arms,
            MIN_N=12,
        )
        gt = {"a": (np.array([[0.0, 0.0, 10.0, 8.0]]), np.ones(1, bool))}
        state = {"theta": {"base": np.zeros((3, 5))}}
        rows = v.rows_for_model("mock", "demo", gt, state)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["n"], 2)
        self.assertAlmostEqual(rows[0]["truth"], 0.0)
        self.assertAlmostEqual(rows[1]["truth"], 0.0)

    def test_gate_summary_equivalence(self):
        _, sets, f = family_weights()
        schema = {
            g: {
                "cert": {"delta_pp": 1.0},
                "field": {"delta_pp": 1.0},
                "real": {"delta_pp": 1.0},
            }
            for g in range(8)
        }
        val = {
            a: {"gain": {"lower15": 0.01}, "updated": 10, "delta75_pp": -1.0}
            for a in ["cert", "field", "real"]
        }
        s = {"m": {"eligible_families": schema, "primary": val}}
        self.assertTrue(f.decision(s, sets["primary18"])["field"]["pass"])
        val["field"]["updated"] = 9
        schema[0]["cert"]["delta_pp"] = 0.0
        schema[1]["cert"]["delta_pp"] = 0.0
        schema[2]["cert"]["delta_pp"] = 0.0
        schema[3]["cert"]["delta_pp"] = 0.0
        val["real"]["delta75_pp"] = -1.001
        summary = f.decision(s, sets["primary18"])
        self.assertFalse(any(v["pass"] for v in summary.values()))

    def test_peer_shallow_receipt_is_not_recomputation(self):
        # A self-consistent set of synthetic scalars need not be obtainable by
        # any matching process. Only the deep check rebuilds the source arrays.
        params = {
            "EPS": 1.0e-6,
            "MIN_FRAMES": 12,
            "RATIO": 1.25,
            "CENTER_TOL": 0.001,
            "HALF_TOL": 0.025,
            "OVERLAP": 0.45,
            "QUORUM": 4,
        }
        v = frozen(
            "selective/peers",
            "lower independent verify",
            **params,
            ZERO=np.zeros((3, 5)),
            FILES={"mock": "stub"},
            peers=lambda k: ["a", "b", "c", "d"],
            digest=lambda k: "synthetic",
            responses=SimpleNamespace(result=lambda *args: "fake"),
            _ties=lambda *args: [[0], [1], [2]],
            onnx=SimpleNamespace(load=lambda x: None),
        )
        raw = np.zeros((3, 5))
        raw[0, :2] = [0.01, -0.02]
        receipt = {
            "key": "mock",
            "domain": "field",
            "reference": ["a", "b", "c", "d"],
            "base": "synthetic",
            "source_sha256": dict.fromkeys(("mock", "a", "b", "c", "d"), "synthetic"),
            "constants": {
                k.lower() if k != "RATIO" else "weight_ratio": x
                for k, x in params.items()
            },
            "raw": raw.tolist(),
            "theta": raw.tolist(),
            "abstain": False,
            "groups": [
                {
                    "levels": [i],
                    "fit": 0,
                    "witness": 0,
                    "axes": [],
                    "status": "no_consensus",
                }
                for i in range(3)
            ],
        }
        r = receipt["groups"][0]
        r.update(status="checked", fit=12, witness=12)
        for j in range(2):
            trials = []
            for which in ["both", "center", "size"]:
                for factor in [1.0, 0.5, 0.25]:
                    step = [0.0 if which == "size" else raw[0, j] * factor, 0.0]
                    # Even the zero step is given a positive improvement here.
                    trials.append(
                        {
                            "step": step,
                            "which": which,
                            "factor": factor,
                            "bound": 1.0,
                            "per_frame": [1.0] * 12,
                            "pivot": 0,
                        }
                    )
            r["axes"].append(
                {
                    "name": "xy"[j],
                    "trials": trials,
                    "best": 0,
                    "accepted": True,
                    "step": trials[0]["step"],
                }
            )
        self.assertTrue(v.verify("mock", "field", raw, receipt))
        receipt["groups"][0]["axes"][0]["trials"][0]["bound"] = 0.99
        self.assertFalse(v.verify("mock", "field", raw, receipt))

    def test_projection_per_xy_independence_on_synthetic_distances(self):
        v = frozen(
            "selective/frontier/six", "rule transform_rows", PIVOT=-2.945, LOW=0.05
        )
        p = np.array(
            [
                [8.0, 11.0, 9.0, 6.0, 0.81, 0],
                [9.0, 7.0, 8.0, 12.0, 0.63, 1],
                [0.0, 3.0, 20.0, 15.0, 0.77, 2],
            ],
            "f",
        )
        theta = np.array(
            [
                [0.018, 0.0, 0.0, 0.01, 0.0],
                [0.0, -0.016, 0.04, 0.0, 0.0],
                [0.007, 0.014, 0.0, 0.0, 0.0],
            ]
        )
        joint = v.transform_rows(p, theta)
        for axis in [0, 1]:
            dims = [axis, 2 + axis]
            arm = np.zeros_like(theta)
            arm[:, dims] = theta[:, dims]
            one = v.transform_rows(p, arm)
            np.testing.assert_array_equal(one[:, dims], joint[:, dims])
            untouched = [1 - axis, 3 - axis, 4, 5]
            np.testing.assert_array_equal(one[:, untouched], p[:, untouched])
