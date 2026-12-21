"""Synthetic controls on identifiability, not human face annotations."""

import unittest

import numpy as np

from . import observe, solve


def cases(n=120):
    rng = np.random.default_rng(8201)
    angles = np.array([observe.schedule("field", i)[0] for i in range(n)])
    matrices = np.array(
        [np.concatenate([np.eye(2)[None], observe.rotations(a)]) for a in angles]
    )
    truth = rng.uniform(-170, 170, (n, 2))
    wh = rng.uniform(10, 136, size=(n, 4, 2))
    shift = rng.normal(0, 0.05, (n, 2))
    corrected = 320 + np.einsum("nvij,nj->nvi", matrices, truth)
    p = corrected - (shift[:, None, :] + 0.5) * wh
    b = np.concatenate([p, wh, np.ones_like(p)], axis=2)
    return b, angles, shift, matrices, corrected


class Orientation(unittest.TestCase):
    def test_inverse(self):
        b, angles, shift, *_ = cases()
        out = solve.identify(b, angles, 320.0)
        np.testing.assert_allclose(shift, out, atol=1e-13)
        np.testing.assert_allclose(
            solve.inconsistent(b, angles, 320.0, out), 0, atol=1.0e-12
        )

    def test_origin_corners(self):
        b, angles, *_ = cases()
        endpoints = solve.fractions({"boxes": b, "angle": angles})
        for o in np.linspace(319.5, 320, 19):
            v = solve.identify(b, angles, o)
            self.assertTrue(
                (v >= endpoints[0] - 1.0e-12).all()
                and (v <= endpoints[1] + 1.0e-12).all()
            )

    def test_known_intervention(self):
        b, angles, shift, *_ = cases()
        for offset in ([-0.043, 0.02], [0.015, -0.032], [0.01, 0.02]):
            y = b.copy()
            y[:, :, :2] += np.asarray(offset) * b[:, :, 2:4]
            np.testing.assert_allclose(
                shift - solve.identify(y, angles, 320),
                np.broadcast_to(offset, shift.shape),
                atol=1e-13,
            )

    def test_nonidentifiability(self):
        # A displacement that co-rotates/reflects with the subject can be
        # freely exchanged with the unknown true point. Two different
        # truths produce identical measurements and consistency equations.
        b, angles, shift, m, true = cases()
        v = np.einsum("nvij,j->nvi", m, [3.0, -6.0])
        for sign in (-1, 1):
            latent = true + sign * v
            same = latent - sign * v - (0.5 + shift[:, None, :]) * b[:, :, 2:4]
            np.testing.assert_allclose(same, b[:, :, :2], atol=1e-12)
        np.testing.assert_allclose(solve.identify(b, angles, 320.0), shift, atol=1e-12)
        self.assertTrue((np.linalg.norm(v[:, 0], axis=1) > 6).all())

    def test_singular_and_nonfinite(self):
        b, a, *_ = cases()
        with self.assertRaises(ValueError):
            solve.identify(b, a * 0, 320)
        b[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            solve.identify(b, a, 320)

    def test_schedule(self):
        for src, count in (("field", 384), ("real", 320)):
            schedule = [observe.schedule(src, i) for i in range(count)]
            self.assertEqual(len(set(schedule)), 6)
            if src == "field":
                for i in range(0, count, 6):
                    self.assertEqual(len(set(schedule[i : i + 6])), 1)


if __name__ == "__main__":
    unittest.main()
