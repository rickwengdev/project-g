"""Numerical example for a tiny affine operator, with no image or ML dependencies."""

import numpy as np

if __package__:
    from .. import solver
else:
    import solver


def main():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(60, 4))
    layer = rng.normal(size=(4, 2))
    desired = layer + np.array([[0.1, 0.0], [-0.3, -0.1], [0.1, 0.07], [0.0, 0.5]])
    signals = [x, x * 0.8 + 0.15, x + rng.normal(0.0, 0.1, x.shape)]
    targets = [sample @ desired - sample @ layer for sample in signals]
    h, g = solver.moments(signals, targets, damping=0.001)
    r = solver.solve(h, g)
    corrected = layer + r.delta
    test = rng.normal(size=(31, 4))
    before = np.mean((test @ layer - test @ desired) ** 2)
    after = np.mean((test @ corrected - test @ desired) ** 2)
    assert layer.shape == corrected.shape and after < before
    print(
        {"before": float(before), "after": float(after), "bound": r.lower, "gap": r.gap}
    )
    # A contradictory unanchored pair must not force a change.
    u = solver.solve(np.eye(2), [[1.0, 0.0], [-1.0, 0.0]])
    assert np.array_equal(u.delta, np.zeros(2))


if __name__ == "__main__":
    main()
