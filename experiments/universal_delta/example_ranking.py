"""Exercise the scalar robust optimizer, preserving point ties in the AP curve."""

from fractions import Fraction as Q

import numpy as np

if __package__:
    from .ranking import events, optimize
else:
    import rank_events as events
    import rank_solver as optimize


def main():
    p = [np.array([[1.0, 0.0, 9.0, 9.0, 0.98], [31.0, 0.0, 9.0, 9.0, 0.80]])]
    gt = [
        (np.array([[0.0, 0.0, 9.0, 9.0], [30.0, 0.0, 9.0, 9.0]]), np.ones((2, 3), bool))
    ]
    f, _ = events.sweep(p, gt, axis=0, iou=75)
    case = f.scalar(2)
    # A box whose width exactly determines the threshold creates a vertex.
    assert case.at(Q(0)) == 100.0
    assert optimize.maximize(case)["deploy"] == 0.0
    p[0][:, 0] += 1.0
    alt, _ = events.sweep(p, gt, axis=0, iou=75)
    result = optimize.maximize(alt.scalar(2), uncertainty=Q(1, 4))
    assert result["tight"] and result["deploy_min"] > 0
    print(
        "Deployed shift",
        result["deploy"],
        "worst observed AP change",
        result["deploy_min"],
    )


if __name__ == "__main__":
    main()
