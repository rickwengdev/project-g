"""Teacher matching: minimise KL to the uncut network over the kept weights and the intercept."""

from dataclasses import dataclass

import numpy as np
import torch

from experiments.universal_delta import projection as proj

from .score import kl


@dataclass(frozen=True)
class Options:
    method: str = "lbfgs"  # lbfgs or adam
    rate: float = 1.0
    whiten: bool = True
    rounds: int = 60
    inner: int = 5  # optimiser iterations between two looks at the held-out third
    patience: int = 8


def thirds(count, seed):
    """Two thirds for fitting, one third for early stopping, split over inputs."""
    return np.split(np.random.default_rng(seed).permutation(count), [count * 2 // 3])


def match(net, layer, skip, thin, gold, start, fit, stop, options):
    """Best held-out iterate; iterate 0 is the start itself. proj.middle adds the old bias."""
    weight, shift = start
    with torch.no_grad():
        point = proj.middle(net, layer, skip, thin, weight) + shift
    rows = thin[fit].flatten(0, 1).double()
    centre = rows.mean(0)
    scale = torch.eye(thin.shape[2], dtype=torch.float64)
    if options.whiten:
        value, vector = torch.linalg.eigh((rows - centre).T @ (rows - centre) / len(rows))
        scale = vector * value.clip(min=1.0e-6 * float(value.max())).rsqrt()
    design = torch.cat([((thin.double() - centre) @ scale).float(), torch.ones(*thin.shape[:2], 1)], 2)
    theta = torch.zeros(design.shape[2], point.shape[2], requires_grad=True)

    fit, stop = ((design[i], point[i], gold[i]) for i in (fit, stop))

    def loss(part):
        rows, base, target = part
        return kl(target, proj.suffix(net, layer, base + rows @ theta)).mean()

    if options.method == "lbfgs":
        optimiser = torch.optim.LBFGS([theta], lr=options.rate, max_iter=options.inner,
                                      history_size=20, line_search_fn="strong_wolfe")
    else:
        optimiser = torch.optim.Adam([theta], lr=options.rate)

    def closure():
        optimiser.zero_grad()
        value = loss(fit)
        value.backward()
        return value

    with torch.no_grad():
        begin = {"fit": float(loss(fit)), "stop": float(loss(stop))}
    best, kept, since, used = begin["stop"], theta.detach().clone(), 0, 0
    for used in range(1, options.rounds + 1):
        for _ in range(1 if options.method == "lbfgs" else options.inner):
            optimiser.step(closure)
        with torch.no_grad():
            held = float(loss(stop))
        if not np.isfinite(held):
            break
        since += 1
        if held < best:
            best, kept, since = held, theta.detach().clone(), 0
        if since >= options.patience:
            break
    with torch.no_grad():
        last = float(loss(fit))
        theta.copy_(kept)
        chosen = float(loss(fit))
    delta = scale @ kept[:-1].double()
    repair = ((weight.double() + delta).float(),
              (shift.double() + kept[-1].double() - centre @ delta).float())
    log = {"fit_start": begin["fit"], "fit_end": chosen, "fit_last": last if np.isfinite(last) else None,
           "stop_start": begin["stop"], "stop_end": best, "rounds": used}
    return repair, log
