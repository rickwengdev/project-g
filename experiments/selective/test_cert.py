"""Check the response-envelope arguments using only algebra, ONNX and synthetic arrays."""

import hashlib
import json
import sys
import unittest
from collections import Counter
from copy import deepcopy
from itertools import combinations, pairwise, product
from pathlib import Path

import numpy as np
import onnx
from scipy.special import expit, logit, logsumexp, softmax

from experiments.adapt import project
from experiments.adapt.core import FILES, layout
from experiments.adapt.test_prior import transformed
from experiments.l4.convert import transform

from . import cert as c

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/selective/cert"


class Geometry(unittest.TestCase):
    def test_corners(self):
        rng = np.random.default_rng(79103)
        for _ in range(128):
            boxes = []
            for j in range(3):
                boxes.append(np.sort(rng.uniform(-0.1, 0.1, (3, 2)), axis=1).tolist())
            low, _ = c._bound([c._gain(b) for b in boxes])
            self.assertAlmostEqual(low, c._corner_minimum(boxes), places=13)
            lo, hi = np.array(boxes).transpose(2, 0, 1)
            q = rng.uniform(lo, hi, (128, 3, 3))
            w = rng.uniform(*c.WEIGHT_BAND, (128, 3))
            e, d, s = q.transpose(2, 0, 1)
            u = rng.uniform(-c.HALF_SIZE_TOL, c.HALF_SIZE_TOL, d.shape)
            obj = e**2 + u**2 - (e + d) ** 2 - (u + s) ** 2
            self.assertTrue(np.all((obj * w).sum(1) / w.sum(1) >= low - 1.0e-14))

    def test_anchor_mixture_veto(self):
        # A favorable uniform mean need not imply an acceptable robust bound.
        vals = [0.002, -0.001]
        self.assertGreater(np.mean(vals), 0)
        bound, counter = c._bound(vals)
        self.assertLess(bound, 0)
        self.assertEqual(counter, [0.5, 2.0])

    def test_opposing_centers(self):
        status = {"status": "ok"}
        ref = np.array([[0.75, 1.0, 1.25, 1.0], [1.05, 1.0, 0.95, 1.0]])
        levels = [("distance", [(0, None, ref, status)])]
        verdict = c._select("direct", levels, [0], 0)
        self.assertNotEqual(verdict["raw"], 0)
        self.assertFalse(verdict["accepted"])
        self.assertEqual(verdict["step"], 0)
        self.assertTrue(all(t["bound"] < 0 for t in verdict["trials"]))
        safe = c._select("direct", [("distance", [(0, None, ref[:1], status)])], [0], 0)
        self.assertTrue(safe["accepted"])
        self.assertLess(safe["step"], 0)
        partial = c._select(
            "direct",
            [("distance", [(0, None, ref[:1], {"status": "incomplete_reference"})])],
            [0],
            0,
        )
        self.assertEqual(partial["step"], 0)
        self.assertEqual(partial["reason"], "reference_not_covered")

    def test_ordinate_translation(self):
        box = np.array([[0.5, 0.5, np.log(2.0), np.log(3.0)]])
        mu, _ = c._coords("cell", box, None)
        self.assertTrue(np.array_equal(mu, np.zeros((1, 2))))
        for kind in ["anchor", "ssd", "dfl", "distance"]:
            b = np.zeros((1, 64 if kind == "dfl" else 4))
            center, _ = c._coords(kind, b, np.ones(2))
            self.assertTrue(np.all(center == 0))

    def test_degenerate_readout(self):
        b = np.ones(4)
        w = np.zeros((4, 2, 1, 1))
        score = np.zeros((1, 2, 1, 1))
        r, meta = c._affine_profiles(
            "distance", b, w, np.array([0.0]), score, None, True
        )
        self.assertIsNone(r)
        self.assertEqual(meta["status"], "excluded_by_score_bound")
        g = [
            (np.eye(3), np.zeros(3), np.ones(3)),
            (-np.ones((1, 3)) * 0.01, np.array([-1.0]), np.ones(3)),
        ]
        r, meta = c._controlled_dfl("shared", None, g)
        self.assertIsNone(r)
        self.assertLess(meta["upper"], 0.55)


class Distribution(unittest.TestCase):
    def test_silu_and_pullback(self):
        rng = np.random.default_rng(117)
        chain = [
            (rng.normal(size=(i, j)), rng.normal(size=i), None)
            for i, j in [(6, 3), (7, 6), (1, 7)]
        ]
        x = np.array([[0.7, 0.1, 0.2]])
        eps = 1.0e-6
        num = (
            (c._dc(x + eps * np.eye(3), chain) - c._dc(x - eps * np.eye(3), chain))
            / (2 * eps)
        ).ravel()
        np.testing.assert_allclose(c._dc(x, chain, True), num, rtol=1.0e-6, atol=1.0e-7)
        rad = np.full_like(x, 0.4)
        lo, hi = c._ibp(x, rad, chain)
        samples = rng.uniform(np.clip(x - rad, 0, None), x + rad, (10000, 3))
        responses = c._dc(samples, chain)
        self.assertTrue((responses >= lo).all() and (responses <= hi).all())

    def test_dfl_expectation_interval_exact(self):
        rng = np.random.default_rng(891)
        x = rng.normal(size=(1, 64))
        r = rng.uniform(0, 1, size=(1, 64))
        lo, hi = c._expectation_range(x, r)
        signs = np.asarray(list(product((-1.0, 1.0), repeat=16)))
        for i in range(4):
            a = slice(16 * i, 16 * (i + 1))
            means = softmax(x[:, a] + r[:, a] * signs, axis=1) @ np.arange(16)
            self.assertAlmostEqual(lo[0, i], means.min(), places=12)
            self.assertAlmostEqual(hi[0, i], means.max(), places=12)

    def test_dfl_projected_interval(self):
        rng = np.random.default_rng(30978)
        raw = rng.normal(size=(1, 64))
        radius = rng.uniform(0, 0.005, size=(1, 64))
        profiles = np.stack([raw, radius], axis=1)
        a = raw + rng.uniform(-radius, radius, size=(8192, 64))
        for axis in (0, 1):
            step = -0.013
            delta = np.zeros(2)
            delta[axis] = step
            b = c._after("dfl", "dfl", 0, 0, a, delta)
            center, wh = c._coords("dfl", a, None)
            after, shift = c._coords("dfl", b, None)
            values = np.stack(
                [center / wh, (after - center) / wh, (shift / wh - 1) * 0.5], axis=1
            )[:, :, axis]
            lo, hi = np.array(c._dfl_interval(profiles, axis, step)).T
            self.assertTrue((values >= lo).all() and (values <= hi).all())

    def test_decoupled_head_nonidentifiability(self):
        # An identical high classification response does not determine the
        # horizontal sign of regression when the latter sees a free coordinate.
        x = np.array([[4.0, 1.0, 0.0], [4.0, 0.0, 1.0]])
        score = expit(x[:, 0])
        bins = np.arange(16)
        z = np.zeros((2, 4, 16))
        z[:, 0, :] = (x[:, 1] - x[:, 2])[:, None] * bins
        z[:, 2, :] = -z[:, 0, :]
        center, _ = c._coords("dfl", z.reshape(2, 64), None)
        self.assertTrue(score[0] == score[1] > 0.9)
        self.assertLess(center[0, 0] * center[1, 0], 0)

    def test_shared_cut_tracing(self):
        g = onnx.load(FILES["yolo8n"]).graph
        params = {t.name: t for t in g.initializer}
        r, meta = c._dfl_profiles(g, params, 0)
        self.assertIsNotNone(r)
        self.assertEqual(meta["branch_depth"], [3, 3])
        self.assertGreaterEqual(meta["minimum_margin"], 0)
        self.assertIn(
            meta["cut"], [node.input[0] for node in g.node if node.op_type == "Conv"]
        )
        # Replace only the input to the class branch with a disjoint source.
        n = next(
            n
            for n in g.node
            if n.op_type == "Conv" and n.input[1].endswith("cv3.0.0.conv.weight")
        )
        independent = onnx.helper.make_node(
            "Identity", [g.input[0].name], ["unrelated"]
        )
        g.node.append(independent)
        n.input[0] = "unrelated"
        r, meta = c._dfl_profiles(g, params, 0)
        self.assertIsNone(r)
        self.assertEqual(meta["status"], "no_common_feature")


def _frontier_permute(k, m):
    """Apply an exact common-feature channel permutation inside a frontier graph."""
    tensors = {p.name: p for p in m.graph.initializer}
    prod = {o: n for n in m.graph.node for o in n.output}
    by_name = {n.input[1]: n for n in m.graph.node if n.op_type == "Conv"}

    def swap(name, axis):
        src = tensors[name]
        arr = onnx.numpy_helper.to_array(src)
        src.CopyFrom(onnx.numpy_helper.from_array(np.flip(arr, axis=axis).copy(), name))

    for level in range(3):
        if k.startswith("ys"):
            feature = by_name[f"class_head.class_head.{level}.weight"].input[0]
            assert prod[feature].op_type == "Relu"
            prev = prod[prod[feature].input[0]]
        else:
            prev = by_name[f"detect.stems.{level}.conv.weight"]
            feature = by_name[f"detect.cls_convs.{level}.conv.weight"].input[0]
            activation = prod[feature]
            assert activation.op_type == "Mul"
            assert prev.output[0] in activation.input
            (sigmoid,) = [prod[o] for o in activation.input if o != prev.output[0]]
            assert sigmoid.op_type == "Sigmoid" and sigmoid.input[0] == prev.output[0]
        assert prev.op_type == "Conv"
        swap(prev.input[1], 0)
        swap(prev.input[2], 0)
        for n in m.graph.node:
            if feature in n.input:
                assert n.op_type == "Conv" and n.input[0] == feature
                swap(n.input[1], 1)
    onnx.checker.check_model(m)
    return "shared_channel_permutation"


def fold_heldout(k, m, t):
    from .frontier.six import fold, mix

    tensors = {x.name: x for x in m.graph.initializer}
    branch = "bbox_head.bbox_head" if k.startswith("ys") else "detect.reg_preds"
    count = 2 if k.startswith("ys") else 1
    old = {name: p.SerializeToString() for name, p in tensors.items()}
    for i, row in enumerate(t):
        fold(tensors, f"{branch}.{i}", mix(row, count), 0.0)
    return [n for n, p in tensors.items() if old[n] != p.SerializeToString()]


class Additional(unittest.TestCase):
    def test_heldout_stems(self):
        for k in ("m6s", "m6n"):
            src = ROOT / f"data/selective/frontier/{k}.onnx"
            if not src.is_file():
                self.skipTest("Install optional YOLOv6 weights")
            m = onnx.load(src)
            t, rec = c.propose(k, m)
            for i, entry in enumerate(rec["levels"]):
                self.assertEqual(entry["anchors"][0]["branch_depth"], [2, 2])
                if entry["anchors"][0]["status"] != "ok":
                    self.assertTrue(np.all(t[i] == 0))
            self.assertTrue(c.verify(k, m, t, rec))

    def test_affine_distance_support(self):
        rng = np.random.default_rng(701)
        mean = rng.uniform(0.3, 2, (30, 4))
        radius = rng.uniform(0.01, 0.1, size=mean.shape)
        h = np.stack([mean, radius], 1)
        for j in (0, 1):
            lo, hi = np.array(c._interval("m6n", "distance", 0, 0, h, None, j, 0.01)).T
            for _ in range(100):
                z = rng.uniform(mean - radius, mean + radius)
                d = np.zeros(2)
                d[j] = 0.01
                x, w = c._coords("distance", z, None)
                y, t = c._coords(
                    "distance", c._after("m6n", "distance", 0, 0, z, d), None
                )
                sampled = np.stack([x / w, (y - x) / w, 0.5 * (t / w - 1.0)], axis=1)[
                    :, :, j
                ]
                self.assertTrue(np.all(sampled >= lo) and np.all(sampled <= hi))

    def test_projection_independent_axes(self):
        # A jointly folded update may have both nonzero coordinates, but
        # certifying each axis separately is valid only if they commute.
        rng = np.random.default_rng(4135)
        z = rng.normal(size=(100, 64))
        t = np.array([0.013, -0.011])
        new = c._after("yolo8n", "dfl", 0, 0, z, t).reshape(-1, 4, 16)
        for j in (0, 1):
            d = np.zeros(2)
            d[j] = t[j]
            moved = c._after("yolo8n", "dfl", 0, 0, z, d).reshape(-1, 4, 16)
            np.testing.assert_allclose(
                new[:, j::2], moved[:, j::2], atol=1.0e-12, rtol=0
            )

    def test_refused_separate_heads(self):
        # Different latent channels can have the same score and opposite
        # center deltas. An entirely positive classifier cannot resolve this.
        n = np.eye(2)
        bias = np.array([0.3, 0.4, 0.3, 0.4])
        r = np.array([[0.3, 0], [0, 0.3], [0, 0.15], [0.3, 0]])
        s = np.array([[1.0, 1.0]])
        z = np.array([0.5])
        self.assertEqual(float((s @ n[0] + z)[0]), float((s @ n[1] + z)[0]))
        centers, _ = c._coords("distance", bias + n @ r.T, None)
        self.assertLess(centers[0, 0] * centers[1, 0], 0)


class Verification(unittest.TestCase):
    def test_binding(self):
        for k in ("scrfd05", "y5n"):
            m = onnx.load(FILES[k])
            t, receipt = c.propose(k, m)
            self.assertTrue(c.verify(k, m, t, json.loads(json.dumps(receipt))))
            self.assertTrue(np.array_equal(c.unfiltered(k, m), receipt["raw"]))
            edited = deepcopy(receipt)
            edited["groups"][0]["axes"][0]["trials"][0]["levels"][0]["minima"][0] += (
                1.0e-9
            )
            self.assertFalse(c.verify(k, m, t, edited))
            edited = deepcopy(receipt)
            edited["groups"][0]["axes"][0]["reason"] = "pretend"
            self.assertFalse(c.verify(k, m, t, edited))
            self.assertFalse(c.verify(k, m, t + 1.0e-12, receipt))
            self.assertFalse(c.verify(k, m, t[:1], receipt))
            self.assertFalse(c.verify(k, m, np.full(t.shape, np.nan), receipt))
            self.assertFalse(c.verify(k, m, t, {}))
            m.doc_string += "nonsemantic mutation invalidates binding"
            self.assertFalse(c.verify(k, m, t, receipt))

    def test_refusal_noop(self):
        k = "scrfd34plain"
        m = onnx.load(FILES[k])
        t, receipt = c.propose(k, m)
        self.assertTrue(receipt["abstain"])
        self.assertFalse(t.any())
        self.assertTrue(c.verify(k, m, t, receipt))
        before = m.SerializeToString()
        updates = transform(m, project.make_ops(m, k, t))
        self.assertEqual(updates, [])
        self.assertEqual(before, m.SerializeToString())
        self.assertFalse(c.verify(k, m, np.asarray(receipt["raw"]), receipt))


def _summarize(t, rec):
    trials = [a for row in rec["groups"] for a in row["axes"]]
    active = [a for a in trials if a["accepted"]]
    bounds = [max(q["bound"] for q in a["trials"]) for a in active]
    n = len(rec["groups"]) * 2
    return {
        "raw": rec["raw"],
        "theta": rec["theta"],
        "nonzero": int(np.count_nonzero(t)),
        "xy": [int(x) for x in np.count_nonzero(t[:, :2], axis=0)],
        "independent_decisions": n,
        "accepted": len(active),
        "reasons": dict(Counter(a["reason"] for a in trials)),
        "minimum_gain": min(bounds, default=None),
        "bounds": bounds,
        "full_DFL_coverage": sum(
            item["anchors"][0]["status"] == "ok" and item["decoder"] == "dfl"
            for item in rec["levels"]
        ),
    }


def audit():
    OUT.mkdir(exist_ok=True, parents=True)
    full = {}
    rows = {}
    from .frontier import six, yakhyo

    all_files = {**FILES, **six.models(), **yakhyo.models()}
    for k, src in all_files.items():
        m = onnx.load(src)
        t, proof = c.propose(k, m)
        if not c.verify(k, m, t, json.loads(json.dumps(proof))):
            raise AssertionError("verification " + k)
        t0, old = c._propose(k, m, legacy=True)
        full[k] = proof
        rec = _summarize(t, proof)
        rec["v1"] = _summarize(t0, old)
        before = m.SerializeToString()
        changes = (
            transform(m, project.make_ops(m, layout(k), t))
            if k in FILES
            else fold_heldout(k, m, t)
        )
        onnx.checker.check_model(m)
        if not np.any(t) and (changes or before != m.SerializeToString()):
            raise ValueError("unexpected edit to refused layer")
        m = onnx.load(src)
        method = transformed(k, m) if k in FILES else _frontier_permute(k, m)
        updated, alt = c.propose(k, m)
        rec["gauge_test"] = method
        rec["gauge_max"] = float(np.max(np.abs(updated - t)))
        rec["gauge_raw_max"] = float(
            np.max(np.abs(np.asarray(alt["raw"]) - proof["raw"]))
        )
        rec["changed"] = len(changes)
        if max(rec["gauge_max"], rec["gauge_raw_max"]) > 1.0e-7:
            raise ValueError((k, "gauge change"))
        print(k, rec["nonzero"], rec["accepted"], rec["minimum_gain"], flush=True)
        rows[k] = rec
    summary = {}
    for v in ["v1", "v2"]:
        r = [x["v1"] if v == "v1" else x for x in rows.values()]
        initial = [rows[k]["v1"] if v == "v1" else rows[k] for k in FILES]
        bounds = [y for x in r for y in x["bounds"]]
        summary[v] = {
            "models": len(r),
            "prior_22": {
                "active_weights": sum(x["nonzero"] > 0 for x in initial),
                "full_DFL_coverage": sum(x["full_DFL_coverage"] for x in initial),
                "independent_axes": sum(x["independent_decisions"] for x in initial),
                "accepted_independent": sum(x["accepted"] for x in initial),
            },
            "active_weights": sum(x["nonzero"] > 0 for x in r),
            "directions": np.sum([x["xy"] for x in r], 0).tolist(),
            "independent_axes": sum(x["independent_decisions"] for x in r),
            "accepted_independent": sum(x["accepted"] for x in r),
            "full_DFL_coverage": sum(x["full_DFL_coverage"] for x in r),
            "gain_quantiles": np.quantile(bounds, [0, 0.25, 0.5, 0.75, 1]).tolist(),
            "reasons": dict(sum((Counter(x["reasons"]) for x in r), Counter())),
        }
    summary["max_gauge"] = max(r["gauge_max"] for r in rows.values())
    summary["max_raw_gauge"] = max(r["gauge_raw_max"] for r in rows.values())
    summary["module_hash"] = hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest()
    for filename, obj in [
        ("audit", {"summary": summary, "rows": rows}),
        ("certificates", full),
    ]:
        (OUT / f"{filename}.json").write_text(
            json.dumps(obj, allow_nan=False, ensure_ascii=False, indent=2) + "\n"
        )
    print(summary)


def _slack(trial, origin=c.ORIGIN_TOL, half=c.HALF_SIZE_TOL, arbitrary=False):
    """Recalculate a fixed trial under changed *hypotheses*. Never reselect."""
    levels = []
    for level in trial["levels"]:
        gains = []
        for e, d, s in level["intervals"]:
            widened = (e[0] + c.ORIGIN_TOL - origin, e[1] - c.ORIGIN_TOL + origin)
            gains.append(
                min(-2 * x * u - u * u for x, u in product(widened, d))
                - max(v * v + 2 * abs(v) * half for v in s)
            )
        levels.append(min(gains) if arbitrary else c._bound(gains)[0])
    return min(levels)


def _uncertainty_radius(trial):
    lo, hi = c.ORIGIN_TOL, 1.0
    if _slack(trial, origin=lo) <= c.EPS or _slack(trial, origin=hi) > c.EPS:
        raise AssertionError("Invalid bracketing")
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if _slack(trial, origin=mid) > c.EPS:
            lo = mid
        else:
            hi = mid
    return lo


def _hull_anchor(k, i, j, unit, r, axis, step):
    # Enclose the entire raw logit rectangle. For the center shift, a
    # mean-value derivative bound retains the old/new dependency.
    theta = np.zeros((3, 5), "d")
    theta[i, axis] = step
    gain, bias, cross = project._anchor_map(k, theta.tobytes())
    g, h, q = gain[i, j, axis], bias[i, j, axis], cross[i, j, axis]
    np.testing.assert_allclose(
        [gain[i, j, axis + 2], bias[i, j, axis + 2]], [1, 0], rtol=0, atol=1.0e-14
    )

    def grid(col):
        vals = np.linspace(r[:, col].min(), r[:, col].max(), 17)
        return np.column_stack([vals[:-1], vals[1:]])

    z, ln = grid(axis), grid(axis + 2)
    z = np.repeat(z, 16, axis=0)
    ln = np.tile(ln, (16, 1))
    w = unit[axis] * (2 * expit(ln)) ** 2
    mu = 2 * expit(z) - 1
    e = (mu[:, :, None] / w[:, None, :]).reshape(len(z), -1)
    residual = np.stack([e.min(1) - c.ORIGIN_TOL, e.max(1) + c.ORIGIN_TOL], axis=1)
    dz = ((g - 1) * z[:, :, None] + q * ln[:, None, :] + h).reshape(len(z), -1)
    lo = z[:, 0] + np.minimum(0, dz.min(1))
    hi = z[:, 1] + np.maximum(0, dz.max(1))
    magnitude = np.stack(
        [np.maximum(abs(lo), abs(hi)), np.maximum(0, np.maximum(lo, -hi))], axis=1
    )
    derivative = 2 * expit(magnitude) * expit(-magnitude)
    u = (
        dz[:, :, None, None] * derivative[:, None, :, None] / w[:, None, None, :]
    ).reshape(len(z), -1)
    motion = np.stack([u.min(1) - 3.0e-6, u.max(1) + 3.0e-6], axis=1)
    return min(
        c._gain([e1, m1, [-3.0e-6, 3.0e-6]])
        for e1, m1 in zip(residual, motion, strict=True)
    )


def _hull_exp(k, r, axis, step):
    loc, scale, origin = (0.1, 0.2, 0.0) if k == "retina50" else (1.0, 1.0, 0.5)
    c0, c1 = loc * np.quantile(r[:, axis], [0, 1]) - origin
    z0, z1 = scale * np.quantile(r[:, axis + 2], [0, 1])
    a, b = project._exp_projection(k)
    z = [z0, z1]
    if b and z0 <= 1 - a / b <= z1:
        z.append(1 - a / b)
    err = [x * np.exp(-y) for x, y in product([c0, c1], [z0, z1])]
    motion = [step * (a + b * y) * np.exp(-y) for y in z]
    return c._gain(
        [
            [min(err) - c.ORIGIN_TOL, max(err) + c.ORIGIN_TOL],
            [min(motion) - 3.0e-6, max(motion) + 3.0e-6],
            [-3.0e-6, 3.0e-6],
        ]
    )


def _hull_dfl(m, i, meta, axis, step):
    """Enclose the full convex hull of all common-feature neighborhoods.
    A failed enclosure only means the stronger claim was not proved.
    """
    g = m.graph
    params = {p.name: p for p in g.initializer}
    prod = {o: n for n in g.node for o in n.output}

    def branch(j, depth):
        (node,) = [
            n
            for n in g.node
            if n.op_type == "Conv"
            and n.input[1].endswith(f".cv{j}.{i}.2.weight")
            and "detect" not in n.input[1]
        ]
        return c._chain(node, prod, params, depth)

    geom, score = [
        branch(j, n) for j, n in zip([2, 3], meta["branch_depth"], strict=True)
    ]
    norm = np.sqrt(geom[0][2] + score[0][2])
    refs = [hit for power in c.POWERS for hit in c._directions(score, norm, power)]
    x = np.vstack([v for v, _ in refs])
    assert (
        hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
        == meta["hidden_sha256"]
    )
    inv = np.divide(1.0, norm, out=np.zeros_like(norm), where=norm > 0)
    lo = x.min(0, keepdims=True)
    hi = x.max(0, keepdims=True)
    center = 0.5 * (lo + hi)
    rad = 0.5 * (hi - lo) + meta["feature_radius"] * inv
    if expit(c._ibp(center, rad, score)[0][0, 0]) < min(c.TARGETS):
        return None
    mat, bias, scale = geom[-1]

    def centered(x):
        y = x.reshape(4, 16, -1)
        y = y - y[:, :1]
        return (y - y.mean(1, keepdims=True)).reshape(x.shape)

    geom = geom[:-1] + [(centered(mat), centered(bias), scale)]
    lower, upper = c._ibp(center, rad, geom)
    r = np.stack([0.5 * (lower + upper), 0.5 * (upper - lower)], axis=1)
    try:
        return c._gain(c._dfl_interval(r, axis, step))
    except ValueError:
        return None


def _hull(k, m, levels, group, axis, step):
    bounds = []
    for i in group:
        kind, anchors = levels[i]
        gains = []
        for j, unit, r, meta in anchors:
            if r is None:
                if meta["status"] != "excluded_by_score_bound":
                    raise AssertionError("Missing active reference")
                continue
            if kind == "distance":
                gain = c._gain(c._interval(k, kind, i, j, r, unit, axis, step))
            elif kind in ("cell", "ssd"):
                gain = _hull_exp(k, r, axis, step)
            elif kind == "anchor":
                gain = _hull_anchor(k, i, j, unit, r, axis, step)
            elif kind == "dfl":
                gain = _hull_dfl(m, i, meta, axis, step)
                if gain is None:
                    return None
            else:
                raise ValueError(kind)
            gains.append(gain)
        bounds.append(float(c._bound(gains)[0]))
    return min(bounds)


def robustness():
    from .frontier import six, yakhyo

    files = {**FILES, **six.models(), **yakhyo.models()}
    data = json.loads((OUT / "certificates.json").read_text())
    items = []
    for k, src in files.items():
        m = onnx.load(src)
        proof = data[k]
        if not c.verify(k, m, proof["theta"], proof):
            raise ValueError("Certificate drift")
        if proof["abstain"]:
            continue
        levels = list(c._levels(k, m))
        for group in proof["groups"]:
            for j, a in enumerate(group["axes"]):
                if not a["accepted"]:
                    continue
                trial = next(t for t in a["trials"] if t["step"] == a["step"])
                np.testing.assert_allclose(
                    _slack(trial), trial["bound"], atol=1.0e-14, rtol=0
                )
                extra = _hull(k, m, levels, group["indices"], j, trial["step"])
                record = {
                    "model": k,
                    "layout": levels[0][0],
                    "slots": group["indices"],
                    "axis": a["axis"],
                    "step": trial["step"],
                    "bound": trial["bound"],
                    "free_anchor_bound": _slack(trial, arbitrary=True),
                    "min_radius": _uncertainty_radius(trial),
                    "continuous_hull_bound": extra,
                    "head_size_stress": {
                        str(v): _slack(trial, half=v / 2.0)
                        for v in (0.02, 0.05, 0.10, 0.20)
                    },
                }
                items.append(record)
    summary = {
        "count": len(items),
        "any_anchor": sum(x["free_anchor_bound"] > c.EPS for x in items),
        "continuous_hull": sum(
            x["continuous_hull_bound"] is not None
            and x["continuous_hull_bound"] > c.EPS
            for x in items
        ),
        "continuous_unresolved": sum(x["continuous_hull_bound"] is None for x in items),
        "origin_quantiles": np.quantile(
            [x["min_radius"] for x in items], [0, 0.25, 0.5, 0.75, 1]
        ).tolist(),
        "half_pixel_stable": {
            str(w): sum(x["min_radius"] > 0.5 / w for x in items)
            for w in (8, 16, 32, 64, 128, 256)
        },
        "head_size_stable": {
            str(v): sum(x["head_size_stress"][str(v)] > c.EPS for x in items)
            for v in (0.02, 0.05, 0.10, 0.20)
        },
    }
    print(summary)
    (OUT / "stress.json").write_text(
        json.dumps({"summary": summary, "rows": items}, allow_nan=False, indent=2)
        + "\n"
    )


def _mirror_target(kind, axis, sign, j, unit):
    """Two equal-size reference boxes at +/-4% of extent on the decoder lattice."""
    offset = np.zeros(2)
    offset[axis] = sign * 0.04
    if kind == "distance":
        size = 2.0 * (1 + j)
        return np.r_[size * (0.5 - offset), size * (0.5 + offset)]
    if kind == "anchor":
        return np.r_[c.logit((1 + unit * offset) / 2), 0.0, 0.0]
    if kind == "cell":
        return np.r_[0.5 + 2 * offset, np.log(2.0), np.log(2.0)]
    if kind == "ssd":
        return np.r_[10 * offset, 0.0, 0.0]
    raise ValueError(kind)


def _sparse_values(h):
    nz = np.flatnonzero(h)
    return [nz.tolist(), h[nz].tolist()]


def _dense_values(values, n):
    ids, v = values
    if not len(ids) == len(set(ids)) == len(v) or any(not 0 <= i < n for i in ids):
        raise ValueError("Invalid sparse witness")
    out = np.zeros(n)
    out[ids] = v
    if not (np.isfinite(out).all() and out.min() >= 0):
        raise ValueError("Witness must be finite nonnegative")
    return out


def _mirror_lp(kind, j, b, w, z, s, unit, axis):
    from scipy.optimize import linprog

    thresholds = np.full(len(z), c.logit(np.sqrt(0.55) if kind == "anchor" else 0.55))
    # A small margin protects the score predicate from numerical noise. We
    # never infer infeasibility from a solver failure.
    needed = thresholds - z + 0.01
    R = w.reshape(4, -1)
    S = s.reshape(len(z), -1)
    n = R.shape[1]
    A = np.zeros((8 + len(z), 2 * n))
    A[:4, :n] = A[4:8, n:] = R
    A[8:, :n], A[8:, n:] = S, -S
    rhs = np.zeros(8 + len(z))
    rhs[:4] = _mirror_target(kind, axis, 1, j, unit) - b
    rhs[4:8] = _mirror_target(kind, axis, -1, j, unit) - b
    # L1 objective is only a request to the solver. Existence follows by
    # independently reconstructing the sparse result, not solver status.
    ans = linprog(
        np.ones(2 * n),
        A_ub=np.column_stack([-S, np.zeros_like(S)]),
        b_ub=-needed,
        A_eq=A,
        b_eq=rhs,
        bounds=(0, None),
        method="highs",
    )
    if not ans.success:
        return None
    return [_sparse_values(h.clip(0)) for h in np.split(ans.x, 2)]


def _check_mirror(key, i, j, args, axis, points, step):
    kind, b, w, z, s, unit, _ = args
    h = np.stack([_dense_values(v, w[0].size) for v in points])
    if h.shape[0] != 2:
        raise ValueError("Two points required")
    old = h @ w.reshape(4, -1).T + b
    logits = h @ s.reshape(len(z), -1).T + z
    scores = expit(logits).prod(1)
    if kind == "cell":
        scores = np.sqrt(scores)
    desired = np.stack([_mirror_target(kind, axis, sign, j, unit) for sign in (1, -1)])
    residual = max(
        float(np.abs(old - desired).max()), float(np.abs(logits[1] - logits[0]).max())
    )
    if not residual <= 1.0e-6 or not np.min(scores) >= 0.55:
        raise ValueError("No common score or inconsistent geometry")
    rel, size = c._coords(kind, old, unit)
    nominal = np.zeros((2, 2))
    nominal[:, axis] = [0.04, -0.04]
    if not np.allclose(rel / size, nominal, atol=1.0e-6, rtol=0):
        raise ValueError("Decoder did not confirm sign reversal")
    proposal = np.zeros(2)
    proposal[axis] = step
    corrected = c._after(key, kind, i, j, old, proposal)
    new, grown = c._coords(kind, corrected, unit)
    delta = ((new / size) ** 2 + 0.25 * (grown / size - 1) ** 2 - (rel / size) ** 2)[
        :, axis
    ]
    return {
        "score_floor": float(scores.min()),
        "residual": residual,
        "normalized_edge_loss_increase": delta.tolist(),
        "maximum_feature": float(h.max()),
    }


def mirror():
    from .frontier import six, yakhyo

    files = {**FILES, **six.models(), **yakhyo.models()}
    proofs = json.loads((OUT / "certificates.json").read_text())
    rows = []
    for k, p in files.items():
        if k.startswith(("yolo8", "yolo11", "yolo12", "m6")):
            continue
        m = onnx.load(p)
        if c._model_id(m) != proofs[k]["model_sha256"]:
            raise ValueError("Different source")
        t = np.asarray(proofs[k]["theta"])
        g = m.graph
        params = {v.name: v for v in g.initializer}
        read, conv, named = c.prior._linear(params)
        for i in range(3):
            for j, args in enumerate(c._affines(k, g, i, params, read, conv, named)):
                kind, b, w, z, s, unit, _ = args
                for axis in (0, 1):
                    r = {
                        "key": k,
                        "i": i,
                        "j": j,
                        "axis": axis,
                        "step": float(t[i, axis]),
                    }
                    pts = _mirror_lp(kind, j, b, w, z, s, unit, axis)
                    if pts is not None:
                        result = _check_mirror(k, i, j, args, axis, pts, r["step"])
                        r.update(result, points=pts)
                    rows.append(r)
        print(k, len(rows), sum("points" in row for row in rows), flush=True)
    found = [r for r in rows if "points" in r]
    active = [r for r in found if r["step"] != 0]
    failed = [r for r in active if max(r["normalized_edge_loss_increase"]) > 0]
    summary = {
        "trials": len(rows),
        "pairs": len(found),
        "max_residual": max(r["residual"] for r in found),
        "score_floor": min(r["score_floor"] for r in found),
        "accepted_trials": sum(r["step"] != 0 for r in rows),
        "accepted_pairs": len(active),
        "accepted_pairs_with_a_loss_increase": len(failed),
        "maximum_feature_quantiles": np.quantile(
            [r["maximum_feature"] for r in found], [0, 0.5, 0.95, 1.0]
        ).tolist(),
    }
    print(summary)
    (OUT / "mirror.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, allow_nan=False, indent=2) + "\n"
    )


class AlternativeWitness(unittest.TestCase):
    def test_mirror(self):
        # Shared class signal is orthogonal to a free position coordinate.
        b = np.full(4, 1.0)
        w = np.array([[-1.0, 1.0, 0.0], [0, 0, 0], [1.0, -1.0, 0.0], [0, 0, 0]])[
            :, :, None, None
        ]
        z = np.array([-0.5])
        s = np.array([0.0, 0.0, 1.0])[None, :, None, None]
        layout = ("distance", b, w, z, s, None, True)
        pts = _mirror_lp("distance", 0, b, w, z, s, None, 0)
        self.assertIsNotNone(pts)
        r = _check_mirror("example", 0, 0, layout, 0, pts, 0.01)
        self.assertGreater(max(r["normalized_edge_loss_increase"]), 0.0)
        self.assertLess(min(r["normalized_edge_loss_increase"]), 0.0)
        pts[0][1][0] *= 2
        with self.assertRaises(ValueError):
            _check_mirror("example", 0, 0, layout, 0, pts, 0.01)

    def test_slack_decreases(self):
        item = {
            "levels": [
                {"intervals": [[[0.01, 0.02], [-0.005, -0.002], [-0.0001, 0.0003]]]}
            ]
        }
        lo = _uncertainty_radius(item)
        self.assertGreater(lo, c.ORIGIN_TOL)
        self.assertGreater(_slack(item, origin=lo), c.EPS)
        self.assertLessEqual(_slack(item, origin=lo + 1.0e-9), c.EPS)


def _value_jac(x, chain, project=False, derivative=True):
    y = x
    gradients = []
    for j, (w, b, _) in enumerate(chain):
        y = w @ y + b
        if j + 1 < len(chain):
            p = expit(y)
            gradients.append(p + y * p * (1 - p))
            y = y * p
    raw = y
    if project == "dfl":
        probs = softmax(y.reshape(4, 16), axis=1)
        values = probs @ np.arange(16)
        if derivative:
            jac = np.einsum(
                "ij,ijk->ik",
                probs * (np.arange(16) - values[:, None]),
                chain[-1][0].reshape(4, 16, -1),
            )
    else:
        count = 4 if project == "distance" else 1
        values = y[:count]
        if derivative:
            jac = chain[-1][0][:count]
    if not derivative:
        return values, None, raw
    for (w, _, _), der in zip(chain[-2::-1], gradients[::-1], strict=True):
        jac = (der[None, :] * jac) @ w
    return values, jac, raw


def _fit(x, kind, box, cls, goal, inv):
    x = x / inv

    def err(h, gradient):
        distances, a, _ = _value_jac(h * inv, box, kind, derivative=gradient)
        logits, b, _ = _value_jac(h * inv, cls, None, derivative=gradient)
        residual = np.concatenate([distances, logits]) - goal
        if gradient:
            return residual, np.vstack([a, b]) * inv
        return np.linalg.norm(residual)

    eta = 1.0e-7
    for i in range(70):
        e, A = err(x, True)
        v = np.linalg.norm(e)
        if v < 1.0e-9:
            return x * inv, v
        free = (x > 1.0e-11) | ((A.T @ e) < 0.0)
        for q in range(8):
            R = A * free
            d = -R.T @ np.linalg.solve(R @ R.T + eta * np.eye(5), e)
            if not (free & (x <= 1.0e-11) & (d < 0)).any():
                break
            free &= (x > 1.0e-11) | (d >= 0.0)
        for t in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625):
            z = (x + t * d).clip(0)
            if err(z, False) < v:
                x = z
                eta = max(0.5 * eta, 1.0e-10)
                break
        else:
            eta = min(eta * 10, 1.0e5)
            if eta >= 1.0e4:
                break
    return x * inv, err(x, False)


def _pair(key, i, m, axis, metadata):
    kind = "distance" if key.startswith("m6") else "dfl"
    box, cls = _bridge_chains(m, i, key, metadata)
    norm = np.sqrt(box[0][2] + cls[0][2])
    inv = 1.0 / norm.clip(1.0e-12)
    refs = [x for p in c.POWERS for x, _ in c._directions(cls, norm, p)]
    refs.append(np.zeros_like(norm))
    for x in refs:
        base = _value_jac(x, box, kind)[0]
        size = (base[:2] + base[2:]).clip(0.5, 16)
        if (base <= 0).any():
            size = np.ones(2) * 3.0
        found = []
        for side in [1.0, -1.0]:
            e = np.zeros(2)
            e[axis] = 0.04 * side
            goal = np.r_[size * (0.5 - e), size * (0.5 + e), logit(0.60)]
            y, res = _fit(x, kind, box, cls, goal, inv)
            if res > 1.0e-7:
                break
            found.append(y)
        if len(found) == 2:
            return np.stack(found), size, res
    return None, None, None


def _bridge_nodes(m, i, key):
    weights = {n.input[1]: n for n in m.graph.node if n.op_type == "Conv"}
    if key.startswith("m6"):
        return [weights[f"detect.{name}_preds.{i}.weight"] for name in ("reg", "cls")]
    return [
        next(
            n
            for name, n in weights.items()
            if name.endswith(f".cv{j}.{i}.2.weight") and "detect" not in name
        )
        for j in (2, 3)
    ]


def _bridge_chains(m, i, key, metadata):
    params = {t.name: t for t in m.graph.initializer}
    prod = {o: n for n in m.graph.node for o in n.output}
    return [
        c._chain(n, prod, params, depth)
        for n, depth in zip(
            _bridge_nodes(m, i, key), metadata["branch_depth"], strict=True
        )
    ]


def _spatial(m, i, key, cut, x, dtype):
    """Direct valid cross-correlation on the smallest interior patch.

    Unlike the optimizer, this check never collapses the 3x3 kernels into
    a single spatial coefficient. Each nonlinearity is applied per pixel.
    """
    params = {t.name: t for t in m.graph.initializer}
    prod = {o: n for n in m.graph.node for o in n.output}
    outputs = []
    for terminal in _bridge_nodes(m, i, key):
        n = terminal
        chain = []
        side = 1
        while True:
            if n.op_type != "Conv" or len(chain) > 6:
                raise ValueError("Unexpected nonlinear branch")
            w, b = [
                onnx.numpy_helper.to_array(params[name]).astype(dtype)
                for name in n.input[1:]
            ]
            if w.shape[-2] != w.shape[-1]:
                raise ValueError("Unexpected kernel")
            side += w.shape[-1] - 1
            groups = next((a.i for a in n.attribute if a.name == "group"), 1)
            if any(
                tuple(a.ints) != (1, 1)
                for a in n.attribute
                if a.name in ("strides", "dilations")
            ):
                raise ValueError("Unknown effective stride")
            chain.append((w, b, groups))
            if n.input[0] == cut:
                break
            act = prod[n.input[0]]
            a, b = (prod[z] for z in act.input)
            if a.op_type == "Sigmoid":
                a, b = b, a
            if (
                act.op_type != "Mul"
                or b.op_type != "Sigmoid"
                or b.input[0] != a.output[0]
            ):
                raise ValueError("Unverified branch")
            n = a
        f = np.broadcast_to(
            x.astype(dtype)[:, :, None, None], (*x.shape, side, side)
        ).copy()
        for w, b, groups in reversed(chain):
            field = np.lib.stride_tricks.sliding_window_view(
                f, w.shape[-2:], axis=(2, 3)
            )
            if groups == 1:
                f = np.einsum("ncijhw,ochw->noij", field, w, optimize=True)
            elif groups == len(w) == field.shape[1] and w.shape[1] == 1:
                f = np.einsum("ncijhw,chw->ncij", field, w[:, 0], optimize=True)
            else:
                raise ValueError("Unknown group layout")
            f += b[None, :, None, None]
            if f.shape[-1] > 1 or w is not chain[0][0]:
                f *= expit(f)
        if f.shape[-2:] != (1, 1):
            raise ValueError("Incorrect support")
        outputs.append(f[:, :, 0, 0])
    return outputs


def _bridge_eval(key, i, m, changed, axis, metadata, x, size):
    if np.min(x) < 0 or not np.isfinite(x).all() or len(x) != 2:
        raise ValueError("Invalid feature pair")
    kind = "distance" if key.startswith("m6") else "dfl"
    expected = np.zeros((2, 2))
    expected[:, axis] = [0.04, -0.04]
    check = {}
    for dtype, tol in ((np.float64, 1.0e-6), (np.float32, 1.0e-4)):
        old, score = _spatial(m, i, key, metadata["cut"], x, dtype)
        new, post = _spatial(changed, i, key, metadata["cut"], x, dtype)
        if kind == "distance":
            old = old[:, :4]
            new = new[:, :4]
        before, wh = c._coords(kind, old, None)
        after, out_wh = c._coords(kind, new, None)
        eps = max(
            float(abs(expit(score) - 0.6).max()),
            float(abs(before / wh - expected).max()),
            float(abs(wh / size - 1).max()),
        )
        if not eps < tol or not np.array_equal(score, post):
            raise ValueError("Nonlinear pair failed independent spatial verification")
        delta = (after / wh) ** 2 + 0.25 * (out_wh / wh - 1) ** 2 - (before / wh) ** 2
        check[dtype.__name__] = {
            "maximum_error": eps,
            "edge_loss_increase": delta[:, axis].astype("d").tolist(),
        }
    return check


def bridge():
    """Produce explicit witness pairs using the actual cls/reg nonlinearities."""
    from .frontier import six

    files = {**FILES, **six.models()}
    proofs = json.loads((OUT / "certificates.json").read_text())
    records = []
    for key, path in files.items():
        if not key.startswith(("m6", "yolo8", "yolo11", "yolo12")):
            continue
        m = onnx.load(path)
        proof = proofs[key]
        t = np.asarray(proof["theta"])
        if not c.verify(key, m, t, proof):
            raise ValueError("Certificate changed")
        changed = onnx.ModelProto()
        changed.CopyFrom(m)
        if key in FILES:
            transform(changed, project.make_ops(changed, layout(key), t))
        else:
            fold_heldout(key, changed, t)
        onnx.checker.check_model(changed)
        for i in range(3):
            metadata = proof["levels"][i]["anchors"][0]
            for axis in range(2):
                entry = {
                    "key": key,
                    "level": i,
                    "axis": axis,
                    "step": float(t[i, axis]),
                }
                x, size, _ = _pair(key, i, m, axis, metadata)
                if x is not None:
                    entry["points"] = [_sparse_values(row) for row in x]
                    entry["extents"] = size.tolist()
                    entry["channels"] = x.shape[1]
                    decoded = np.stack(
                        [_dense_values(row, x.shape[1]) for row in entry["points"]]
                    )
                    np.testing.assert_array_equal(decoded, x)
                    entry["checks"] = _bridge_eval(
                        key, i, m, changed, axis, metadata, x, size
                    )
                records.append(entry)
        print(key, len(records), flush=True)
    reached = [v for v in records if "checks" in v]
    active = [v for v in reached if v["step"] != 0]
    summary = {
        "trials": len(records),
        "verified": len(reached),
        "accepted": sum(bool(v["step"]) for v in records),
        "accepted_verified": len(active),
    }
    for prec in ["float64", "float32"]:
        losses = [v["checks"][prec]["edge_loss_increase"] for v in active]
        summary[prec] = {
            "max_error": float(
                max(v["checks"][prec]["maximum_error"] for v in reached)
            ),
            "opposite_loss_signs": sum(min(pair) < 0 < max(pair) for pair in losses),
            "smallest_worst_increase": float(min(max(pair) for pair in losses)),
        }
    print(summary)
    (OUT / "bridge.json").write_text(
        json.dumps({"summary": summary, "rows": records}, indent=2, allow_nan=False)
        + "\n"
    )


class NonlinearWitness(unittest.TestCase):
    def test_spatial(self):
        k = "yolo8n"
        m = onnx.load(FILES[k])
        t, cert = c.propose(k, m)
        meta = cert["levels"][0]["anchors"][0]
        x, size, _ = _pair(k, 0, m, 0, meta)
        changed = onnx.ModelProto()
        changed.CopyFrom(m)
        transform(changed, project.make_ops(changed, layout(k), t))
        result = _bridge_eval(k, 0, m, changed, 0, meta, x, size)
        self.assertGreater(max(result["float32"]["edge_loss_increase"]), 0)
        self.assertLess(min(result["float32"]["edge_loss_increase"]), 0)
        x[0] = -x[0]
        with self.assertRaises(ValueError):
            _bridge_eval(k, 0, m, changed, 0, meta, x, size)


def _ray_samples(args):
    kind, b, w, z, s, unit, _ = args
    if kind == "distance":
        tangent = c.prior._edges(b, w)[1]
    elif kind == "anchor":
        p = expit(b)
        scale = np.r_[
            2 * p[:2] * (1 - p[:2]) / (unit * (2 * p[2:]) ** 2).clip(1.0e-8),
            2 * (1 - p[2:]),
        ]
        tangent = scale[:, None, None, None] * w
    elif kind == "ssd":
        tangent = np.array([0.1, 0.1, 0.2, 0.2])[:, None, None, None] * w
    else:
        tangent = w
    _, grad = c.prior._product(z, s, root=kind == "cell")
    g = grad[0]
    norm = np.sqrt((g * g).sum((1, 2)) + (tangent * tangent).sum((0, 2, 3)))[
        :, None, None
    ]
    positive = np.divide(g, norm, out=np.zeros_like(g), where=norm > 0).clip(0)
    probes = []
    for p in c.POWERS:
        v = positive**p
        for beta in [0.0, 0.5] if v.shape[-1] > 1 else [0.0]:
            mix = (1 - beta) * v + beta * v.mean((1, 2), keepdims=True)
            u = np.divide(mix, norm, out=np.zeros_like(g), where=norm > 0)
            probes.append(u / (g * u).sum())
    h = np.stack(probes).reshape(len(probes), -1)
    coeff = h @ s.reshape(len(z), -1).T

    def score(u):
        return z + np.repeat(coeff, len(u) // len(h), axis=0) * u[:, None]

    alpha, ok, _ = c._boundary(kind, score, h)
    assert ok.all()
    return (alpha[:, :, None] * h[:, None, :]).reshape(-1, h.shape[1])


def _physical(key, i, j, m, x, dt):
    """Actual FP32 initializer arrays, not inverse-mapped proposal logits."""
    g = m.graph
    params = {v.name: v for v in g.initializer}

    def get(k):
        return onnx.numpy_helper.to_array(params[k]).astype(dt)

    def direct(name, h):
        return h @ get(name + ".weight").reshape(len(get(name + ".bias")), -1).T + get(
            name + ".bias"
        )

    h = x.astype(dt)
    if key.startswith(("yolo5", "y5", "y7")):
        (prefix,) = [
            k.removesuffix(".m.0.weight")
            for k in params
            if k.startswith("model.")
            and k.endswith(".m.0.weight")
            and k.count(".") == 4
        ]
        if key.startswith("y7"):
            if j:
                arr = direct(prefix + f".m_kpt.{i}", h)
                off = 21 * j - 18
                return arr[:, off : off + 4]
            offset = get(prefix + f".ia.{i}.implicit").ravel()
            gain = get(prefix + f".im.{i}.implicit").ravel()
            return (direct(prefix + f".m.{i}", h + offset) * gain)[:, :4]
        pred = direct(prefix + f".m.{i}", h)
        off = pred.shape[1] // 3 * j
        return pred[:, off : off + 4]
    if key == "yunet":
        point, depth = [g.node[58 + 2 * i + j] for j in (0, 1)]
        w = get(point.input[1])[:, :, 0, 0]
        mid = np.einsum("ncp,kc->nkp", h.reshape(len(x), w.shape[1], 9), w)
        mid += get(point.input[2])[None, :, None]
        return (mid * get(depth.input[1]).reshape(1, 4, 9)).sum(2) + get(depth.input[2])
    if key == "retina50":
        node = g.node[196 + 10 * i]
        coef = get(node.input[1])[:, :, 0, 0]
        pred = h @ coef.T + get(node.input[2])
        return pred[:, 4 * j : 4 * j + 4]
    if key.startswith("ys"):
        node = next(
            n
            for n in g.node
            if n.op_type == "Conv" and n.input[1] == f"bbox_head.bbox_head.{i}.weight"
        )
    else:
        by_output = {v: n for n in g.node for v in n.output}
        node = by_output[g.output[3 + i].name]
        while node.op_type != "Conv":
            node = by_output[node.input[0]]
    pred = h @ get(node.input[1]).reshape(8, -1).T + get(node.input[2])
    for post in g.node:
        if post.op_type == "Mul" and post.input[0] == node.output[0]:
            pred *= get(post.input[1]).item()
    return pred[:, 4 * j : 4 * j + 4]


def _reference_motion(key, i, m, changed, kind, anchors):
    if kind == "dfl" or key.startswith("m6"):
        _, unit, r, meta = anchors[0]
        b, s = _bridge_chains(m, i, key, meta)
        norm = np.sqrt(b[0][2] + s[0][2])
        x = np.stack([u for p in c.POWERS for u, _ in c._directions(s, norm, p)])
        old, score = _spatial(m, i, key, meta["cut"], x, np.float32)
        new, post = _spatial(changed, i, key, meta["cut"], x, np.float32)
        assert np.array_equal(score, post)
        if kind == "distance":
            old, new = old[:, :4], new[:, :4]
        yield unit, r, old, new
    else:
        g = m.graph
        params = {v.name: v for v in g.initializer}
        read, conv, named = c.prior._linear(params)
        sources = list(c._affines(key, g, i, params, read, conv, named))
        for j, unit, r, meta in anchors:
            if r is not None:
                x = _ray_samples(sources[j])
                old = _physical(key, i, j, m, x, np.float32)
                new = _physical(key, i, j, changed, x, np.float32)
                yield unit, r, old, new


def folding():
    from .frontier import six, yakhyo

    files = {**FILES, **six.models(), **yakhyo.models()}
    proofs = json.loads((OUT / "certificates.json").read_text())
    records = []
    for key, path in files.items():
        m = onnx.load(path)
        proof = proofs[key]
        t = np.asarray(proof["theta"])
        if not c.verify(key, m, t, proof):
            raise ValueError("Certificate changed")
        if not np.any(t):
            continue
        changed = onnx.ModelProto()
        changed.CopyFrom(m)
        if key in FILES:
            transform(changed, project.make_ops(changed, layout(key), t))
        else:
            fold_heldout(key, changed, t)
        for i, (kind, anchors) in enumerate(c._levels(key, m)):
            if not np.any(t[i]):
                continue
            (group,) = [q for q in proof["groups"] if i in q["indices"]]
            probes = list(_reference_motion(key, i, m, changed, kind, anchors))
            for j, a in enumerate(group["axes"]):
                gains = []
                misses = []
                disp = []
                ns = 0
                if not a["accepted"]:
                    for unit, r, old, new in probes:
                        if kind == "dfl":
                            np.testing.assert_array_equal(
                                old.reshape(-1, 4, 16)[:, j::2],
                                new.reshape(-1, 4, 16)[:, j::2],
                            )
                        else:
                            np.testing.assert_array_equal(old[:, j::2], new[:, j::2])
                    continue
                trial = next(row for row in a["trials"] if row["step"] == a["step"])
                target = next(
                    row for row in trial["levels"] if row["stride"] == (8 << i)
                )
                for (unit, r, old, new), interval in zip(
                    probes, target["intervals"], strict=True
                ):
                    p, w = c._coords(kind, old, unit)
                    q, y = c._coords(kind, new, unit)
                    e = p[:, j] / w[:, j]
                    d = (q[:, j] - p[:, j]) / w[:, j]
                    s = 0.5 * (y[:, j] / w[:, j] - 1.0)
                    gains.append(float(np.min(-2 * e * d - d * d - s * s)))
                    ns += len(p)
                    delta = np.zeros(2)
                    delta[j] = t[i, j]
                    raw = r[:, 0] if r.ndim == 3 else r
                    # Use the actual anchor index when an earlier anchor was
                    # excluded by score feasibility.
                    index = next(u for u, _, rows, _ in anchors if rows is r)
                    z = c._after(key, kind, i, index, raw, delta)
                    u0, v0 = c._coords(kind, raw, unit)
                    u1, v1 = c._coords(kind, z, unit)
                    disp.append(
                        float(
                            np.abs(
                                np.array(
                                    [
                                        d - (u1[:, j] - u0[:, j]) / v0[:, j],
                                        s - 0.5 * (v1[:, j] / v0[:, j] - 1.0),
                                    ]
                                )
                            ).max()
                        )
                    )
                    for pair, motion in zip(interval, [e, d, s], strict=True):
                        misses.append(
                            float(
                                max(pair[0] - motion.min(), motion.max() - pair[1], 0.0)
                            )
                        )
                after, _ = c._bound(gains)
                row = {
                    "key": key,
                    "level": i,
                    "axis": j,
                    "count": ns,
                    "bound": float(target["bound"]),
                    "fp32_minimum": after,
                    "max_normalized_motion_error": max(disp),
                    "interval_excess": max(misses),
                }
                records.append(row)
        print(key, len(records), flush=True)
    summary = {
        "axes_expanded": len(records),
        "reference_axis_checks": sum(v["count"] for v in records),
        "largest_interval_violation": max(v["interval_excess"] for v in records),
        "largest_motion_error": max(v["max_normalized_motion_error"] for v in records),
        "smallest_fp32_minus_bound": min(
            v["fp32_minimum"] - v["bound"] for v in records
        ),
    }
    print(summary)
    (OUT / "folding.json").write_text(
        json.dumps({"summary": summary, "rows": records}, allow_nan=False, indent=2)
        + "\n"
    )


def _jet(mid, tangent, error, chain):
    """x is mid + t*tangent + r for |t|<=1, |r|<=error. Preserve t across channels."""
    for j, (w, b, _) in enumerate(chain):
        mid = mid @ w.T + b
        tangent = tangent @ w.T
        error = error @ np.abs(w).T
        if j + 1 < len(chain):
            p = expit(mid)
            g = p + mid * p * (1 - p)
            error = np.abs(g) * error + 0.25 * (np.abs(tangent) + error) ** 2
            tangent *= g
            mid *= p
    return mid, np.abs(tangent) + error


def _jet_gain(m, r, axis, step):
    """Row-wise projected center-and-width interval bound."""
    t = np.zeros(5)
    t[axis] = step
    A, b = c.project._dfl_transform(t)
    new = m @ A.T + b
    span = r @ np.abs(A).T
    valid = (np.max(abs(m) + r, axis=1) < 235.0) & (
        np.max(abs(new) + span, axis=1) < 235.0
    )
    out = np.full(len(m), -np.inf)
    if not valid.any():
        return out

    def bounds(center, radius):
        low, high = c._expectation_range(center[valid], radius[valid])
        i, j = axis, axis + 2
        return (
            (low[:, j] - high[:, i]) * 0.5,
            (high[:, j] - low[:, i]) * 0.5,
            low[:, i] + low[:, j],
            high[:, i] + high[:, j],
        )

    cl, ch, wl, wh = bounds(m, r)
    dl, dh, sl, sh = bounds(new, span)

    def ratio(lo, hi, tol):
        xx = np.stack([lo / wl, lo / wh, hi / wl, hi / wh])
        return (xx.min(0) - tol, xx.max(0) + tol)

    e = ratio(cl, ch, c.ORIGIN_TOL)
    d = ratio(dl - ch, dh - cl, 3.0e-6)
    q = (0.5 * (sl / wh - 1.0) - 3.0e-6, 0.5 * (sh / wl - 1.0) + 3.0e-6)
    lower = np.minimum.reduce([-2 * x * r - r * r for x in e for r in d])
    scale = np.maximum.reduce([s * s + 2 * c.HALF_SIZE_TOL * abs(s) for s in q])
    out[valid] = np.where((wl > 1.0e-6) & (sl > 1.0e-6), lower - scale, -np.inf)
    return out


def _point_gain(raw, axis, step):
    center, width = c._coords("dfl", raw, None)
    t = np.zeros(5)
    t[axis] = step
    A, b = c.project._dfl_transform(t)
    moved, post = c._coords("dfl", raw @ A.T + b, None)
    e = center[:, axis] / width[:, axis]
    d = (moved[:, axis] - center[:, axis]) / width[:, axis]
    size = 0.5 * (post[:, axis] / width[:, axis] - 1.0)
    return -2 * e * d - d * d - size * size


def _line_audit(m, key, i, meta, axis, step):
    box, score = _bridge_chains(m, i, key, meta)
    norm = np.sqrt(box[0][2] + score[0][2])
    x = np.stack(
        [v for power in c.POWERS for v, _ in c._directions(score, norm, power)]
    )
    assert (
        hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
        == meta["hidden_sha256"]
    )
    inv = np.divide(1.0, norm, out=np.zeros_like(norm), where=norm > 0)
    error = meta["feature_radius"] * inv

    def center(x):
        mat = x.reshape(4, 16, -1)
        a = mat - mat[:, :1]
        return (a - a.mean(1, keepdims=True)).reshape(x.shape)

    W, b, _ = box[-1]
    box = box[:-1] + [(center(W), center(b), None)]
    pairs = np.array(list(combinations(range(len(x)), 2)))
    starts = x[pairs[:, 0]]
    slopes = x[pairs[:, 1]] - starts
    queue = [(int(q), 0.0, 1.0) for q in range(len(pairs))]
    pending = [
        {
            "pair": p.tolist(),
            "leaves": 0,
            "score_dip": False,
            "explicit_loss_increase": False,
            "depth": 0,
        }
        for p in pairs
    ]
    cuts = [[] for _ in pending]
    while queue:
        todo, queue = queue, []
        for begin in range(0, len(todo), 128):
            chunk = todo[begin : begin + 128]
            ids = np.array([z[0] for z in chunk])
            mid = np.array([0.5 * (z[1] + z[2]) for z in chunk])
            rad = np.array([0.5 * (z[2] - z[1]) for z in chunk])
            v = starts[ids] + slopes[ids] * mid[:, None]
            dv = slopes[ids] * rad[:, None]
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                sm, sr = _jet(v, dv, np.broadcast_to(error, v.shape), score)
                score0 = expit(sm[:, 0])
                score_lo = expit(sm[:, 0] - sr[:, 0])
                expit(sm[:, 0] + sr[:, 0])
                reg, err = _jet(v, dv, np.broadcast_to(error, v.shape), box)
                gain = _jet_gain(reg, err, axis, step)
                observed = _point_gain(reg, axis, step)
            for j, (q, l, r) in enumerate(chunk):
                row = pending[q]
                if row["explicit_loss_increase"]:
                    continue
                row["depth"] = max(row["depth"], round(-np.log2(r - l)))
                if score0[j] < 0.55 and not row["score_dip"]:
                    row["score_dip"] = True
                    row["dip_at"] = float(mid[j])
                    row["dip_score"] = float(score0[j])
                if observed[j] < -1.0e-8:
                    row.update(
                        explicit_loss_increase=True,
                        alpha=float(mid[j]),
                        score=float(score0[j]),
                        decrease=float(observed[j]),
                    )
                    continue
                if gain[j] > c.EPS and (
                    score_lo[j] > 0.55 or row["score_dip"] or row["depth"] >= 12
                ):
                    row["leaves"] += 1
                    cuts[q].append([l, r, float(gain[j]), float(score_lo[j])])
                    continue
                if row["depth"] >= 12:
                    row["unresolved"] = True
                    continue
                queue.extend([(q, l, mid[j]), (q, mid[j], r)])
    for row, partition in zip(pending, cuts, strict=True):
        row["certified"] = (
            not row.get("unresolved", False) and not row["explicit_loss_increase"]
        )
        if row["certified"]:
            cells = sorted(partition)
            assert cells[0][0] == 0.0 and cells[-1][1] == 1.0
            assert all(a[1] == b[0] for a, b in pairwise(cells))
            row["dyadic_depth_hex"] = "".join(
                format(round(-np.log2(b - a)), "x") for a, b, *_ in cells
            )
            assert sum(2.0 ** (-int(v, 16)) for v in row["dyadic_depth_hex"]) == 1.0
            row["min_score_lower_bound"] = min(v[3] for v in cells)
            row["minimum"] = min(v[2] for v in partition if v[2] is not None)
            row["all_scores_high"] = all(
                v[2] is not None and v[3] > 0.55 for v in partition
            )
    return pending


def segments():
    proofs = json.loads((OUT / "certificates.json").read_text())
    result = []
    for k, p in FILES.items():
        if not k.startswith(("yolo8", "yolo11", "yolo12")):
            continue
        m = onnx.load(p)
        proof = proofs[k]
        assert c.verify(k, m, proof["theta"], proof)
        for i, theta in enumerate(proof["theta"]):
            for j, step in enumerate(theta[:2]):
                if step == 0:
                    continue
                meta = proof["levels"][i]["anchors"][0]
                tests = _line_audit(m, k, i, meta, j, step)
                high = sum(r["certified"] for r in tests)
                own = sum(
                    r["certified"]
                    for r in tests
                    if r["pair"][0] // 2 == r["pair"][1] // 2
                )
                loss = sum(r["explicit_loss_increase"] for r in tests)
                print(
                    k,
                    i,
                    j,
                    high,
                    own,
                    loss,
                    max(t["depth"] for t in tests),
                    sum(t["leaves"] for t in tests),
                    flush=True,
                )
                result.append(
                    {
                        "model": k,
                        "i": i,
                        "axis": j,
                        "step": step,
                        "certified": high,
                        "same_power": own,
                        "regressed": loss,
                        "tests": tests,
                    }
                )
    all_rows = [r for x in result for r in x["tests"]]
    summary = {
        "segments": len(all_rows),
        "certified": sum(r["certified"] for r in all_rows),
        "fully_positive": sum(r.get("all_scores_high", False) for r in all_rows),
        "midpoint_dips": sum(r["score_dip"] for r in all_rows),
        "explicit_loss_increase": sum(r["explicit_loss_increase"] for r in all_rows),
        "leaves": sum(r["leaves"] for r in all_rows),
        "max_depth": max(r["depth"] for r in all_rows),
        "min_decrease": min(r["minimum"] for r in all_rows if r["certified"]),
        "all_pairs_per_axis": sum(x["certified"] == len(x["tests"]) for x in result),
        "three_matching_pairs_per_axis": sum(x["same_power"] == 3 for x in result),
    }
    print(summary)
    (OUT / "segments.json").write_text(
        json.dumps({"summary": summary, "rows": result}, allow_nan=False, indent=2)
        + "\n"
    )


class LineAudit(unittest.TestCase):
    def test_jet_support(self):
        rng = np.random.default_rng(353659)
        z = rng.normal(size=(1, 7))
        dz = 0.16 * rng.normal(size=z.shape)
        err = 0.002 * rng.random(size=z.shape)
        layers = [
            (rng.normal(size=(h, w)), rng.normal(size=h), None)
            for h, w in [(8, 7), (9, 8), (3, 9)]
        ]
        center, radius = _jet(z, dz, err, layers)
        points = (
            z
            + rng.uniform(-1.0, 1.0, (4000, 1)) * dz
            + rng.uniform(-err, err, (4000, 7))
        )
        self.assertTrue(
            (np.abs(c._dc(points, layers) - center) <= radius + 1.0e-12).all()
        )
        self.assertTrue(np.allclose(center, c._dc(z, layers)))

    def test_jet_gain(self):
        rng = np.random.default_rng(531)
        m = rng.normal(size=(11, 64))
        r = 0.003 * rng.uniform(size=m.shape)
        for j in range(2):
            rule = 0.013
            envelope = _jet_gain(m, r, j, rule)
            ref = [
                c._gain(c._dfl_interval(np.stack([a, b])[None], j, rule))
                for a, b in zip(m, r, strict=True)
            ]
            np.testing.assert_allclose(envelope, ref, atol=2.0e-14, rtol=0.0)
            y = m[None, :, :] + r[None, :, :] * rng.uniform(-1, 1, (64, len(m), 64))
            real = _point_gain(y.reshape(-1, 64), j, rule).reshape(-1, len(m))
            self.assertTrue(np.all(real >= envelope[None, :] - 1.0e-12))


def _hull_setup(m, key, i, meta):
    box, score = _bridge_chains(m, i, key, meta)
    norm = np.sqrt(box[0][2] + score[0][2])
    x = np.stack(
        [v for power in c.POWERS for v, _ in c._directions(score, norm, power)]
    )
    if (
        hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
        != meta["hidden_sha256"]
    ):
        raise ValueError("Reference change")
    inv = np.divide(1.0, norm, out=np.zeros_like(norm), where=norm > 0)
    error = meta["feature_radius"] * inv

    def center(x):
        mat = x.reshape(4, 16, -1)
        a = mat - mat[:, :1]
        return (a - a.mean(1, keepdims=True)).reshape(x.shape)

    W, b, _ = box[-1]
    box = box[:-1] + [(center(W), center(b), None)]
    return box, score, x, error


def _silu_envelope(X, E):
    center = 0.5 * (X.min(1) + X.max(1))
    half = 0.5 * np.ptp(X, axis=1) + E
    max_abs = abs(center) + half
    min_abs = np.maximum(0.0, abs(center) - half)
    prior = expit(center)
    slope = prior + center * prior * (1 - prior)
    lo = 2 - max_abs * np.tanh(0.5 * max_abs)
    hi = 2 - min_abs * np.tanh(0.5 * min_abs)
    a = expit(max_abs) * expit(-max_abs)
    b = expit(min_abs) * expit(-min_abs)
    lower = np.minimum(lo * a, lo * b).clip(max=0)
    upper = np.maximum(hi * a, hi * b).clip(min=0)
    offset = center * prior + ((upper + lower) * 0.25 * half**2)
    radius = (upper - lower) * 0.25 * half**2
    return (
        (X - center[:, None, :]) * slope[:, None, :] + offset[:, None, :],
        slope,
        radius,
    )


def _readout_simplex(P, E, chain):
    # Carry first-layer interval remainders through the *combined*
    # final linear readout, preserving cancellation before taking abs().
    (w1, b1, _), (w2, b2, _), (w3, b3, _) = chain
    e = E @ abs(w1).T
    p, g, r = _silu_envelope(P @ w1.T + b1, e)
    r += np.abs(g) * e
    q, h, s = _silu_envelope(p @ w2.T + b2, r @ abs(w2).T)
    combined = (w3[None, :, :] * h[:, None, :]) @ w2
    new_r = s @ abs(w3).T + np.einsum("bnc,bc->bn", np.abs(combined), r)
    return q @ w3.T + b3, new_r


def _log_bounds(x, r, offset=0):
    """Enclose logsumexp over vertex mixture with coordinatewise radius r."""
    x = x + offset
    center = x.mean(1, keepdims=True)
    upper = logsumexp(x + r[:, None], axis=-1)
    p = softmax(center, axis=-1)
    lower = logsumexp(center, axis=-1) + (p * (x - r[:, None] - center)).sum(-1)
    return lower, upper


def _dfl_delta_bound(Z, r, ax, step):
    N = len(Z)
    t = np.zeros(5)
    t[ax] = step
    A, b = c.project._dfl_transform(t)
    B = A - np.eye(64)
    Z = Z.reshape(N, 6, 64)
    ids = np.r_[
        np.arange(16 * ax, 16 * (ax + 1)), np.arange(16 * (ax + 2), 16 * (ax + 3))
    ]
    valid = np.max(abs(Z), axis=(1, 2)) + r.max(1) < 150
    out = np.full(N, -np.inf)
    if not valid.any():
        return out
    V = Z[valid]
    r = r[valid]
    q = len(r)
    Y = (V @ A[ids].T + b[ids]).reshape(q, 6, 2, 16)
    X = V[:, :, ids].reshape(q, 6, 2, 16)
    er = r[:, ids].reshape(q, 2, 16)
    ey = (r @ np.abs(A[ids].T)).reshape(q, 2, 16)
    xl, xu = _log_bounds(X, er)
    yl, yu = _log_bounds(Y, ey)
    ml, mu = _log_bounds(X[:, :, :, 1:], er[:, :, 1:], np.log(np.arange(1, 16)))
    dl = np.exp((ml - xu).min(1)).clip(max=15)
    du = np.exp((mu - xl).max(1)).clip(max=15)
    # Delta mean via pairwise old/new log-odds. If p=softmax(X),
    # q=softmax(Y), D=Y-X, then p_i q_j - p_j q_i equals
    # 2 sqrt(p_i q_i p_j q_j) sinh((D_j-D_i)/2). Preserve this correlation.
    # g_i = log sqrt(p_i*q_i)
    e = 0.5 * (er + ey)
    v = 0.5 * (X + Y)
    gl = v - 0.5 * (xu + yu)[:, :, :, None] - e[:, None]
    gh = v - 0.5 * (xl + yl)[:, :, :, None] + e[:, None]
    i, j = np.triu_indices(16, 1)
    vl = (gl[:, :, :, i] + gl[:, :, :, j]).min(1)
    vh = (gh[:, :, :, i] + gh[:, :, :, j]).max(1)
    p_lo = np.exp(vl) * (j - i)
    p_hi = np.exp(np.minimum(vh, 0.0)) * (j - i)
    D = Y - X
    # Exact affine interval for each correction log-odds difference
    T = B[ids].reshape(2, 16, 64)
    E = (r @ np.abs(T[:, j] - T[:, i]).reshape(-1, 64).T).reshape(q, 2, len(i))
    direction = D[:, :, :, j] - D[:, :, :, i]
    al = 2 * np.sinh(0.5 * (direction.min(1) - E))
    au = 2 * np.sinh(0.5 * (direction.max(1) + E))
    low = np.minimum(al * p_lo, al * p_hi).sum(2)
    high = np.maximum(au * p_lo, au * p_hi).sum(2)
    e0 = (dl[:, 1] - du[:, 0]) / (dl[:, 1] + du[:, 0]) * 0.5 - c.ORIGIN_TOL
    e1 = (du[:, 1] - dl[:, 0]) / (du[:, 1] + dl[:, 0]) * 0.5 + c.ORIGIN_TOL
    wl = dl.sum(1) * 2
    wh = du.sum(1) * 2

    def ratio(l, h):
        vals = np.stack((l / wl, l / wh, h / wl, h / wh))
        return vals.min(0) - 3.0e-6, vals.max(0) + 3.0e-6

    ds = ratio(low[:, 1] - high[:, 0], high[:, 1] - low[:, 0])
    es = ratio(low.sum(1), high.sum(1))
    gain = np.minimum.reduce(
        [-2 * x * delta - delta**2 for x in (e0, e1) for delta in ds]
    )
    penalty = np.maximum.reduce([h * h + 2 * c.HALF_SIZE_TOL * abs(h) for h in es])
    out[valid] = np.where((wl > 1.0e-6), gain - penalty, -np.inf)
    return out


def _bisect(w, latent):
    """Bisect a longest edge, measured before the first regression SiLU."""
    z = w @ latent
    i, j = np.triu_indices(6, 1)
    lengths = np.linalg.norm(z[:, i, :] - z[:, j, :], axis=-1)
    edge = lengths.argmax(1)
    rows = np.arange(len(w))
    left, right = w.copy(), w.copy()
    mid = (w[rows, i[edge]] + w[rows, j[edge]]) * 0.5
    left[rows, i[edge]] = mid
    right[rows, j[edge]] = mid
    return np.vstack([left, right]), edge


def _simplex(model, k, i, meta, col, step, max_depth=44, max_queue=95000):
    """Cover all six-point convex combinations, retaining the certified feature radius."""
    box, _, x, error = _hull_setup(model, k, i, meta)
    first = x @ box[0][0].T + box[0][1]
    w = np.eye(6)[None, :, :]
    counts = []
    tree = hashlib.sha256()
    for depth in range(max_depth + 1):
        if not len(w):
            break
        if len(w) > max_queue:
            break
        bounds = []
        for start in range(0, len(w), 32):
            P = w[start : start + 32] @ x
            E = np.broadcast_to(error, (len(P), len(error)))
            z, r = _readout_simplex(P, E, box)
            with np.errstate(
                over="ignore", under="ignore", invalid="ignore", divide="ignore"
            ):
                values = _dfl_delta_bound(z, r, col, step)
            bounds.append(values)
        candidates = np.concatenate(bounds)
        accepted = np.isfinite(candidates) & (candidates > c.EPS + 1.0e-8)
        tree.update(np.packbits(accepted).tobytes())
        counts.append(
            {
                "depth": depth,
                "visited": len(w),
                "leaves": int(accepted.sum()),
                "min_bound": float(np.min(candidates[accepted]))
                if accepted.any()
                else None,
            }
        )
        unresolved = w[~accepted]
        if not len(unresolved):
            w = unresolved
            break
        children = []
        for start in range(0, len(unresolved), 64):
            chunk, edges = _bisect(unresolved[start : start + 64], first)
            tree.update(np.asarray(edges, np.uint8).tobytes())
            children.append(chunk)
        w = np.concatenate(children)
    assert counts
    d = counts[-1]["depth"]
    units = sum(r["leaves"] * (1 << (d - r["depth"])) for r in counts)
    assert 2 * ((1 << d) - units) == len(w)
    return {
        "key": k,
        "level": i,
        "axis": col,
        "step": step,
        "complete": units == (1 << d),
        "remaining_fraction": 1 - units / (1 << d),
        "depth": d,
        "visited": sum(item["visited"] for item in counts),
        "leaves": sum(item["leaves"] for item in counts),
        "minimum": min(
            (r["min_bound"] for r in counts if r["min_bound"] is not None), default=None
        ),
        "tree_sha256": tree.hexdigest(),
        "bins": counts,
    }


def simplex():
    import time

    start = time.monotonic()
    proofs = json.loads((OUT / "certificates.json").read_text())
    result = []
    for k, p in FILES.items():
        if not k.startswith(("yolo8", "yolo11", "yolo12")):
            continue
        m = onnx.load(p)
        proof = proofs[k]
        if not c.verify(k, m, proof["theta"], proof):
            raise RuntimeError("Model drift")
        for i, theta in enumerate(proof["theta"]):
            for axis, step in enumerate(theta[:2]):
                if step == 0:
                    continue
                meta = proof["levels"][i]["anchors"][0]
                rec = _simplex(m, k, i, meta, axis, step)
                print(
                    k,
                    i,
                    axis,
                    rec["complete"],
                    rec["visited"],
                    rec["depth"],
                    rec["remaining_fraction"],
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
                result.append(rec)
    summary = {
        "axes": len(result),
        "complete": sum(r["complete"] for r in result),
        "max_depth": max(r["depth"] for r in result),
        "visited": sum(r["visited"] for r in result),
        "leaves": sum(r["leaves"] for r in result),
        "min_bound": min(r["minimum"] for r in result if r["minimum"] is not None),
        "numerical_buffer": 1.0e-8,
    }
    print(summary, flush=True)
    (OUT / "simplex.json").write_text(
        json.dumps({"summary": summary, "rows": result}, indent=2, allow_nan=False)
        + "\n"
    )


class Simplex(unittest.TestCase):
    def test_shared_vertex_affine_enclosure(self):
        rng = np.random.default_rng(7260)
        for _ in range(10):
            P = rng.normal(size=(4, 6, 11)) * 0.3
            E = rng.random(size=(4, 11)) * 0.02
            layers = [
                (rng.normal(size=(n, k)) * 0.35, rng.normal(size=n), None)
                for n, k in [(17, 11), (15, 17), (13, 15)]
            ]
            mixing = rng.dirichlet(np.ones(6), size=(4, 128))
            points = mixing @ P + rng.uniform(
                -E[:, None, :], E[:, None, :], size=(4, 128, 11)
            )
            output = c._dc(points, layers)
            vertices, radius = _readout_simplex(P, E, layers)
            self.assertTrue(
                np.all(abs(mixing @ vertices - output) <= radius[:, None, :] + 1.0e-13)
            )

    def test_coupled_displacement(self):
        rng = np.random.default_rng(92843)
        for axis in (0, 1):
            for shift in [0.018, -0.013, 0.000005]:
                for scale in [0.001, 0.02, 0.7]:
                    v = (
                        rng.normal(size=(8, 1, 64))
                        + rng.normal(size=(8, 6, 64)) * scale
                    )
                    radius = rng.uniform(0, 0.2 * scale, (8, 64))
                    estimate = _dfl_delta_bound(v, radius, axis, shift)
                    xi = rng.dirichlet(np.ones(6), size=(8, 256))
                    points = xi @ v + rng.uniform(
                        -radius[:, None], radius[:, None], size=(8, 256, 64)
                    )
                    actual = _point_gain(points.reshape(-1, 64), axis, shift).reshape(
                        8, 256
                    )
                    self.assertTrue(np.all(actual >= estimate[:, None] - 1.0e-11))

    def test_partition(self):
        rng = np.random.default_rng(41984)
        vertices = np.eye(6)[None]
        geometry = rng.normal(size=(6, 16))
        for depth in range(1, 8):
            vertices, _ = _bisect(vertices, geometry)
            np.testing.assert_allclose(
                np.abs(np.linalg.det(vertices)), 2.0**-depth, rtol=1.0e-10
            )
            np.testing.assert_allclose(vertices.sum(2), 1.0)
            self.assertGreaterEqual(vertices.min(), 0.0)


def _folded_anchor_interval(z, log_size, z_after, unit):
    """Bound a shared mixture using the two actual affine center readouts.

    Inputs are real-valued vertex evaluations of the stored convolution
    coefficients. The same barycentric weights apply before/after folding.
    """
    change = z_after - z
    x = 2 * expit([z.min(), z.max()]) - 1
    size = unit * (2 * expit([log_size.min(), log_size.max()])) ** 2
    if not np.all(np.isfinite(size)) or size.min() <= 1.0e-6:
        raise ValueError("Degenerate size")
    lo, hi = min(z.min(), z_after.min()), max(z.max(), z_after.max())
    mag = np.array([max(abs(lo), abs(hi)), max(lo, -hi, 0.0)])
    slope = 2 * expit(mag) * expit(-mag)
    e = [xx / w for xx, w in product(x, size)]
    d = [a * b / w for a, b, w in product([change.min(), change.max()], slope, size)]
    return [
        [float(min(e) - c.ORIGIN_TOL), float(max(e) + c.ORIGIN_TOL)],
        [float(min(d) - 3e-6), float(max(d) + 3e-6)],
        [-3e-6, 3e-6],
    ]


def yv2_hull():
    import tempfile

    from . import cert_yv2 as v
    from .frontier import yv2

    m = onnx.load(yv2.source("yv2"))
    proof = json.loads((OUT / "yv2.json").read_text())["certificate"]
    theta = np.asarray(proof["theta"], dtype="d")
    if not v.verify("yv2", m, theta, proof):
        raise ValueError("Source mismatch")
    work = ROOT / "data/selective/cert"
    work.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        path = Path(tmp) / "fold.onnx"
        yv2.compile_model("yv2", theta, path)
        post = onnx.load(path)
        folded = hashlib.sha256(path.read_bytes()).hexdigest()
    assert m.graph.node == post.graph.node
    rows = []
    for i, axis in zip(*np.nonzero(theta[:, :2]), strict=True):
        sources = zip(v._readouts(m, i), v._readouts(post, i), strict=True)
        intervals, probs = [], []
        for before, after in sources:
            for a in (3, 4, 5):
                np.testing.assert_array_equal(before[a], after[a])
            for a in (1, 2):
                np.testing.assert_array_equal(before[a][2:], after[a][2:])
            x = _ray_samples(before)
            y = x @ before[2].reshape(4, -1).T + before[1]
            changed = x @ after[2].reshape(4, -1).T + after[1]
            r, status = c._affine_profiles(*before)
            assert status["status"] == "ok"
            np.testing.assert_allclose(r, y, atol=1e-12, rtol=1e-12)
            scores = expit(x @ before[4].reshape(2, -1).T + before[3]).prod(1)
            # log(sigmoid(a)) + log(sigmoid(b)) is concave for affine logits.
            # Its minimum over this particular hull is attained at a vertex.
            probs.append(float(scores.min()))
            intervals.append(
                _folded_anchor_interval(
                    y[:, axis], y[:, axis + 2], changed[:, axis], before[5][axis]
                )
            )
        minima = [c._gain(a) for a in intervals]
        gain, weights = c._bound(minima)
        assert abs(gain - c._corner_minimum(intervals)) < 1e-13
        rows.append(
            {
                "level": int(i),
                "axis": int(axis),
                "stride": proof["strides"][i],
                "step": float(theta[i, axis]),
                "score_lower": probs,
                "intervals": intervals,
                "gain_lower": minima,
                "weights": weights,
                "bound": float(gain),
                "verified": bool(gain > c.EPS and min(probs) >= min(c.TARGETS)),
                "arbitrary_anchor": bool(min(minima) > c.EPS),
            }
        )
    record = {
        "input_sha256": proof["model_sha256"],
        "folded_sha256": folded,
        "scope": "Convex mixtures of reference vectors per anchor. FP32 coefficients treated as real constants.",
        "rows": rows,
    }
    (OUT / "yv2_hull.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )
    for r in rows:
        print(r["stride"], r["axis"], r["bound"], min(r["score_lower"]), r["verified"])


class FoldedAnchors(unittest.TestCase):
    def test_shared_affine_hull(self):
        rng = np.random.default_rng(7733)
        for _ in range(40):
            x, w, y = rng.normal(size=(3, 6))
            unit = float(rng.uniform(0.3, 7.0))
            e, d, _ = _folded_anchor_interval(x, w, y, unit)
            points = rng.dirichlet(np.ones(6), size=256)
            size = unit * (2 * expit(points @ w)) ** 2
            z = 2 * expit(points @ x) - 1
            motion = 2 * expit(points @ y) - 1 - z
            self.assertTrue(np.all((z / size >= e[0]) & (z / size <= e[1])))
            self.assertTrue(np.all((motion / size >= d[0]) & (motion / size <= d[1])))
            score = expit(x) * expit(y)
            p = expit(points @ x) * expit(points @ y)
            self.assertTrue(np.all(p >= score.min() - 1e-14))


if __name__ == "__main__":
    if "--yv2-hull" in sys.argv:
        yv2_hull()
    elif "--simplex" in sys.argv:
        simplex()
    elif "--segments" in sys.argv:
        segments()
    elif "--folding" in sys.argv:
        folding()
    elif "--bridge" in sys.argv:
        bridge()
    elif "--mirror" in sys.argv:
        mirror()
    elif "--stress" in sys.argv:
        robustness()
    elif "--audit" in sys.argv:
        audit()
    else:
        unittest.main()
