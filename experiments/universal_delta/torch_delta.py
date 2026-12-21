"""Low-rank corrections of existing parameters in deterministic PyTorch modules.

No full output-by-parameter Jacobian is formed. A short block Krylov basis
uses vector-Jacobian and Jacobian-vector products, followed by a small
finite-scenario quadratic solve. The optional witness is evaluated after the
step is fixed. It may veto an update but cannot select a replacement.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch.func import functional_call, jvp, vjp
from torch.nn.attention import SDPBackend, sdpa_kernel

if __package__:
    from . import solver
else:
    import solver


@dataclass(frozen=True)
class Scenario:
    args: tuple
    target: torch.Tensor


@dataclass(frozen=True)
class Repair:
    model: torch.nn.Module
    audit: dict

    @property
    def accepted(self):
        return self.audit["status"] == "accepted"


def _identity(t):
    return t


def _checked(x, what):
    if not isinstance(x, torch.Tensor) or not x.is_floating_point() or not x.numel():
        raise ValueError(f"Need a nonempty real tensor for {what}")
    if not torch.isfinite(x).all():
        raise ValueError(f"Nonfinite {what}")
    return x


class Linearization:
    """One shared linearization and search space for every matched control.

    The module must be pure in evaluation mode, including the output selector.
    The fixed input tuples must be on the module's device. Select ordinary
    FP32/FP64 parameters sharing a dtype. The default basis starts with the
    scenario gradients and extends them with the pooled Gauss-Newton map.
    """

    def __init__(
        self,
        module,
        scenarios,
        parameters,
        *,
        rank=8,
        select=_identity,
        relative=True,
        damping=0.01,
        initial=(),
    ):
        if torch.is_inference_mode_enabled():
            raise ValueError(
                "Build outside torch.inference_mode() so derivatives exist"
            )
        if (
            not isinstance(rank, int)
            or rank < 1
            or not np.isfinite(damping)
            or damping <= 0
        ):
            raise ValueError("Need positive rank and damping")
        self._net = deepcopy(module).eval()
        self._select = select
        self._names = (
            (parameters,) if isinstance(parameters, str) else tuple(parameters)
        )
        options = dict(self._net.named_parameters())
        if (
            not self._names
            or not set(self._names) <= options.keys()
            or len(set(self._names)) != len(self._names)
        ):
            raise ValueError("Choose distinct, named parameters from this module")
        chosen = [_checked(options[k], "parameter").detach() for k in self._names]
        self._sizes = [x.numel() for x in chosen]
        self._shapes = [x.shape for x in chosen]
        if len({(x.device, x.dtype) for x in chosen}) != 1 or chosen[0].dtype not in (
            torch.float32,
            torch.float64,
        ):
            raise ValueError(
                "Selected weights must share a device and FP32 or FP64 dtype"
            )
        self._x = torch.cat([v.flatten() for v in chosen])
        self._fit = tuple(scenarios)
        if not self._fit:
            raise ValueError("Need calibration scenarios")
        self.before = self._errors(self._net, self._fit)
        again = self._errors(self._net, self._fit)
        if not np.array_equal(self.before, again):
            raise ValueError("Source is not deterministic in eval mode")
        self._relative = relative
        self._rank = min(rank, self._x.numel())
        with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
            self._linearize(initial, damping)

    def _parameters(self, w):
        return {
            k: x.view(s)
            for k, x, s in zip(
                self._names, w.split(self._sizes), self._shapes, strict=True
            )
        }

    @torch.no_grad()
    def _errors(self, module, cases):
        values = []
        for s in cases:
            if not isinstance(s.args, tuple):
                raise TypeError("Expected positional arguments in a tuple")
            target = _checked(s.target, "target").detach()
            output = _checked(self._select(module(*s.args)), "selected result")
            if target.device != output.device or target.shape != output.shape:
                raise ValueError(
                    "Output and target must have identical device and shape"
                )
            values.append(float((target.double() - output.double()).square().sum()))
        if not np.isfinite(values).all():
            raise ArithmeticError("Nonfinite scenario cost")
        return np.asarray(values)

    def _linearize(self, initial, damping):
        def f(row):
            def run(w):
                return self._select(
                    functional_call(self._net, self._parameters(w), row.args)
                ).reshape(-1)

            return run

        functions = [f(s) for s in self._fit]
        tape = []
        residuals = []
        basis = []
        scale = []

        def extend(v):
            if len(basis) >= self._rank:
                return
            v = _checked(v.detach(), "direction")
            if (
                v.shape != self._x.shape
                or v.device != self._x.device
                or v.dtype != self._x.dtype
            ):
                raise ValueError(
                    "Initial directions must match the flat selected parameters"
                )
            base = float(v.norm())
            if base == 0:
                return
            v = v / base
            for _ in range(2):
                for p in basis:
                    v = v - p * (p @ v)
            n = v.norm()
            if n > 100 * torch.finfo(v.dtype).eps:
                basis.append(v / n)

        for v in initial:
            extend(v)
        for case, run in zip(self._fit, functions, strict=True):
            y, back = vjp(run, self._x)
            res = case.target.flatten().detach().to(y) - y.detach()
            norm = float(res.double().square().sum()) if self._relative else res.numel()
            scale.append(1 / max(1.0e-15, norm))
            residuals.append(res.double().cpu().numpy())
            tape.append(back)
            extend(back(res)[0])
        products = [[] for _ in self._fit]
        step = 0
        while step < len(basis):
            v = basis[step]
            expand = len(basis) < self._rank
            hv = torch.zeros_like(v)
            for j, (run, back) in enumerate(zip(functions, tape, strict=True)):
                value = jvp(run, (self._x,), (v,))[1].detach()
                products[j].append(value.double().cpu().numpy())
                if expand:
                    hv += back(value)[0].detach() * scale[j]
            if expand:
                extend(hv)
            step += 1
        if not basis:
            self.basis = self._x.new_zeros((self._x.numel(), 0))
            self.h = self.g = None
            return
        self.basis = torch.stack(basis, dim=1).detach()
        self.h, self.g = solver.moments(
            (np.stack(q, axis=1) for q in products),
            residuals,
            damping=damping,
            relative=self._relative,
        )

    @torch.no_grad()
    def _materialize(self, w):
        m = deepcopy(self._net)
        params = dict(m.named_parameters())
        for k, v in self._parameters(w).items():
            params[k].copy_(v)
        return m

    @torch.no_grad()
    def solve(
        self,
        method="joint",
        *,
        witness=(),
        max_relative=None,
        min_fraction=1.0e-7,
        halvings=5,
    ):
        """Fix a direction on calibration only; then apply a one-shot veto.

        The numerical primal-dual bound describes the *unscaled local*
        surrogate. All costs in fit/witness describe actual module calls.
        A rejected model is a fresh unmodified evaluation copy.
        """
        witness = tuple(witness)
        if method not in ("mean", "joint", "ball"):
            raise ValueError("Choose mean, joint or ball")
        if (
            not 0 <= min_fraction < 1
            or not isinstance(halvings, int)
            or halvings < 0
            or (max_relative is not None and not 0 < max_relative < np.inf)
        ):
            raise ValueError("Invalid step policy")
        audit = {
            "method": method,
            "names": list(self._names),
            "parameters": self._x.numel(),
            "rank": self.basis.size(1),
            "fit_before": self.before.tolist(),
            "step": 0.0,
            "relative_objective": self._relative,
            "applied_l2": 0.0,
            "trials": [],
        }

        def reject(reason):
            audit.update(status=reason)
            return Repair(deepcopy(self._net), audit)

        if self.h is None:
            return reject("no_gradient")
        if method == "joint":
            sol = solver.solve(self.h, self.g)
            audit["local"] = sol.audit()
            if sol.status != "accepted":
                return reject(sol.status)
            z = sol.delta
        else:
            z = solver.reference(self.h, self.g, method)
        change = self.basis @ torch.as_tensor(
            z, device=self._x.device, dtype=self._x.dtype
        )
        if not torch.isfinite(change).all():
            return reject("nonfinite_direction")
        size = float(change.double().norm())
        if not size:
            return reject("no_direction")
        cap = (
            1.0
            if max_relative is None
            else min(1.0, max_relative * float(self._x.double().norm()) / size)
        )
        if cap == 0.0:
            return reject("zero_radius")
        record = None
        limit = 1.0 - min_fraction
        for i in range(halvings + 1):
            step = cap * 2.0 ** (-i)
            moved = self._x + change * step
            if not torch.isfinite(moved).all():
                continue
            candidate = self._materialize(moved)
            try:
                loss = self._errors(candidate, self._fit)
            except (ValueError, ArithmeticError):
                continue
            ratios = (loss + 1.0e-30) / (self.before + 1.0e-30)
            score = float(ratios.max())
            audit["trials"].append(
                {"rate": step, "cost": loss.tolist(), "worst_ratio": score}
            )
            if score < limit:
                record = candidate, moved, step, loss
                limit = score
        if record is None:
            return reject("nonlinear_veto")
        model, moved, step, loss = record
        audit.update(candidate_step=step, fit_candidate=loss.tolist())
        if witness:
            ref = self._errors(self._net, witness)
            try:
                alt = self._errors(model, witness)
            except (ValueError, ArithmeticError):
                return reject("witness_veto")
            audit.update(witness_before=ref.tolist(), witness_candidate=alt.tolist())
            if np.any(alt >= ref * (1.0 - min_fraction)):
                return reject("witness_veto")
        audit.update(
            status="accepted",
            step=step,
            applied_l2=float((moved - self._x).double().norm()),
        )
        return Repair(model, audit)


def repair(
    module,
    scenarios,
    parameters,
    *,
    witness=(),
    method="joint",
    max_relative=None,
    min_fraction=1.0e-7,
    halvings=5,
    **options,
):
    space = Linearization(module, scenarios, parameters, **options)
    return space.solve(
        method,
        witness=witness,
        max_relative=max_relative,
        min_fraction=min_fraction,
        halvings=halvings,
    )
