"""Closed-form repairs of one cut. Every repair is (kept weights, intercept) in float32.

The intercept is added to the layer output next to the old bias. The feedforward projection
already has a bias, so there it only changes values; the mixer projection has none, so there
an intercept adds 24 numbers to the network.
"""

from dataclasses import dataclass

import numpy as np
import torch

from experiments.universal_delta import bench, projection as proj, recover, robust, solver, subsets

RCOND = 1.0e-8


@dataclass
class Cut:
    """Calibration data of one removed set of channels; arrays are (view, input, token, channel)."""

    net: torch.nn.Module
    layer: str
    seed: int
    weight: np.ndarray
    keep: np.ndarray
    skip: list
    feats: list
    thin: np.ndarray
    lost: np.ndarray

    @property
    def kept(self):
        return self.weight[self.keep]

    def rows(self):
        return self.thin.reshape(-1, len(self.keep)), self.lost.reshape(-1, self.weight.shape[1])


@torch.no_grad()
def cut(net, layer, inputs, seed, keep):
    weight = bench.matrix(bench.projection(net, layer)).astype("d")
    skip, feats = map(list, zip(*(proj.prefix(net, layer, x) for x in inputs), strict=True))
    gone = np.setdiff1d(np.arange(len(weight)), keep)
    data = [f.double().numpy() for f in feats]
    return Cut(net, layer, seed, weight, keep, skip, feats, np.stack([d[:, :, keep] for d in data]),
               np.stack([d[:, :, gone] @ weight[gone] for d in data]))


def single(weight, shift):
    return torch.from_numpy(weight.astype("f")), torch.from_numpy(np.asarray(shift).astype("f"))


def least_squares(design, target, intercept, token_weight=None):
    """(coefficients, intercept) of an optionally weighted regression."""
    if intercept:
        design = np.concatenate([design, np.ones((len(design), 1))], 1)
    if token_weight is not None:
        root = np.sqrt(token_weight)[:, None]
        design, target = design * root, target * root
    solution = np.linalg.lstsq(design, target, rcond=RCOND)[0]
    return (solution[:-1], solution[-1]) if intercept else (solution, np.zeros(target.shape[1]))


def bias_only(c):
    return c.kept, c.rows()[1].mean(0)


def ols(c, intercept=True, token_weight=None):
    delta, shift = least_squares(*c.rows(), intercept, token_weight)
    return c.kept + delta, shift


def ridge(c, strengths, folds=4):
    """Ridge on the change of the kept weights, free intercept, folds over calibration inputs.

    A strength is relative to the mean variance of the kept features.
    """
    inputs = c.thin.shape[1]
    fold = np.random.default_rng(c.seed + 4441).permutation(inputs) % folds
    joint = np.concatenate([c.thin, c.lost, np.ones((*c.thin.shape[:3], 1))], 3)
    grams = []
    for k in range(folds):
        part = joint[:, fold == k].reshape(-1, joint.shape[3])
        grams.append(part.T @ part)
    p = len(c.keep)

    def solve(gram):
        """Solutions for all strengths from the moments of features, targets and the constant."""
        count = gram[-1, -1]
        mean = gram[-1, :-1] / count
        cov = gram[:-1, :-1] / count - np.outer(mean, mean)
        value, vector = np.linalg.eigh(cov[:p, :p])
        value = value.clip(0)
        for s in strengths:
            scale = 1 / (value + s * value.mean())
            delta = (vector * scale) @ (vector.T @ cov[:p, p:])
            yield delta, mean[p:] - mean[:p] @ delta

    error = np.zeros(len(strengths))
    whole = sum(grams)
    for held in grams:
        for i, (delta, shift) in enumerate(solve(whole - held)):
            residual = np.concatenate([-delta, np.eye(len(shift)), -shift[None]])
            error[i] += np.trace(residual.T @ held @ residual)
    best = int(error.argmin())
    delta, shift = list(solve(whole))[best]
    return (c.kept + delta, shift), {"strength": strengths[best], "cv_error": (error / error.min()).tolist()}


def sensitivity(c):
    """Squared norm of d(centred logits)/d(layer output) per token at the uncut network, mean 1."""
    full = torch.from_numpy(c.weight.astype("f"))
    result = []
    for skip, feats in zip(c.skip, c.feats, strict=True):
        with torch.enable_grad():
            z = proj.middle(c.net, c.layer, skip, feats, full).detach().requires_grad_()
            logits = proj.center(proj.suffix(c.net, c.layer, z))
            norm = torch.zeros(z.shape[:2], dtype=torch.float64)
            for i in range(logits.shape[1]):
                grad = torch.autograd.grad(logits[:, i].sum(), z, retain_graph=True)[0]
                norm += grad.double().square().sum(2)
        result.append(norm.numpy())
    s = np.stack(result).ravel()
    return s / s.mean()


def shuffled(c, values):
    return np.random.default_rng(c.seed + 8819).permutation(values)


@torch.no_grad()
def guarded(c, start, shift):
    """robust.weights (unrestricted mean and subset-guarded joint arm) from any starting repair.

    The rank-four basis, damping, budget, witness split, norm cap and step choice are the recorded
    ones. Residuals, budget and logit targets see the start and its intercept, which stays fixed.
    """
    basis = np.linalg.eigh(c.rows()[0].T @ c.rows()[0])[1][:, -4:].copy()
    cast = start.astype("f").astype("d")
    offset = shift.astype("f").astype("d")
    residuals = [r - x @ (cast - c.kept) - offset for x, r in zip(c.thin, c.lost, strict=True)]
    fit, check = np.split(np.random.default_rng(c.seed + 1926).permutation(c.thin.shape[1]),
                          [c.thin.shape[1] * 2 // 3])
    small = torch.from_numpy(basis.astype("f"))
    full = torch.from_numpy(c.weight.astype("f"))
    slopes, targets, witness = [], [], []
    for skip, feats in zip(c.skip, c.feats, strict=True):
        gold = proj.center(proj.suffix(c.net, c.layer, proj.middle(c.net, c.layer, skip, feats, full)))
        thin, moved = feats[:, :, c.keep], skip + torch.from_numpy(shift.astype("f"))
        point = proj.middle(c.net, c.layer, moved, thin, torch.from_numpy(start.astype("f")))
        slopes.append(proj.jacobian(c.net, c.layer, point[fit], thin[fit] @ small))
        gap = gold - proj.center(proj.suffix(c.net, c.layer, point))
        targets.append(gap[fit].flatten().double().numpy())
        witness.append((moved[check], thin[check], gold[check]))
    h, g = solver.moments(slopes, targets, damping=0.01, relative=True)

    def domains(designs):
        return [subsets.Domain.data(x, r, keep=robust.KEEP, budget=robust.BUDGET)
                for x, r in zip(designs, residuals, strict=True)]

    exact = domains(c.thin)

    def feasible(weight):
        change = weight.astype("f").astype("d") - cast
        return max(d.surplus(change) for d in exact) <= 1.0e-12

    steps = {"mean": (solver.reference(h, g), None),
             "subset_joint": (subsets.solve(h, g, domains(c.thin @ basis))[0], feasible)}
    result, log = {}, {}
    for arm, (d, cap) in steps.items():
        direction = proj.clip(basis @ d.reshape(4, -1), start) * 0.9999
        value, log[arm] = recover.gate(c.net, c.layer, witness, start, direction, cap)
        if cap and not cap(value):
            raise ArithmeticError("Deployed update breaks the subset budget")
        result[arm] = (value, shift)
    return result, log


def test_regression(kept, gone, view, chunk=65536):
    """OLS with intercept on test features; QR in chunks keeps memory small. No labels are used."""
    keep, kept_weight = kept
    drop, drop_weight = gone
    feats = view[1].flatten(0, 1)
    p = len(keep)
    factor = np.zeros((0, p + 1 + kept_weight.shape[1]))
    for part in feats.split(chunk):
        x = part.double().numpy()
        block = np.concatenate([x[:, keep], np.ones((len(x), 1)), x[:, drop] @ drop_weight], 1)
        factor = np.linalg.qr(np.concatenate([factor, block]), mode="r")
    solution = np.linalg.lstsq(factor[:, : p + 1], factor[:, p + 1 :], rcond=RCOND)[0]
    return kept_weight + solution[:-1], solution[-1]
