"""Pinned model set. A model never serves as its own or its siblings' reference."""

from pathlib import Path

import numpy as np
import onnx

from experiments.adapt import core, project
from experiments.budget.study import inspect as count
from experiments.l4.common import ZERO
from experiments.l4.convert import transform
from experiments.l4.registry import family as legacy_family

from .frontier import six, yakhyo

NEW = {k: m for m in (six, yakhyo) for k in m.KEYS}
FILES = {**core.FILES, **six.models(), **yakhyo.models()}
ORIGINAL = tuple(core.ORIGINAL)
EXTERNAL = tuple(NEW) + ("yolo12l",)
FAMILIES = tuple(sorted({legacy_family(k) for k in ORIGINAL}))
SEED = 24122027


def family(k):
    if k in six.KEYS:
        return "YOLOv6"
    if k in yakhyo.KEYS:
        return "SCRFD"
    return legacy_family(k)


def inspect(k, p):
    if k in six.KEYS:
        return six.inspect(p)
    return count(p)


def capture(k, path=None, coreml=True):
    if k in NEW:
        return NEW[k].capture(k, coreml, path)
    return core.capture(k, coreml, path)


def replay(k, raw, t=ZERO):
    if k in NEW:
        return NEW[k].replay(k, raw, t)
    return core.replay(k, raw, t)


def compiled(k, t, dest):
    if Path(dest).resolve() in [p.resolve() for p in FILES.values()]:
        raise ValueError("Cannot overwrite original")
    if not np.any(t):
        # Return original bytes exactly; no identity writeback or rounding.
        return FILES[k]
    if k in NEW:
        return NEW[k].compile_model(k, np.asarray(t), dest)
    m = onnx.load(FILES[k], load_external_data=False)
    transform(m, project.make_ops(m, core.layout(k), np.asarray(t, "d")))
    onnx.checker.check_model(m)
    onnx.save(m, dest)
    return dest
