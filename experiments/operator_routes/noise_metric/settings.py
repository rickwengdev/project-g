"""Paths, thread limits and the constants that the plan fixes. Import before numpy."""

import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "data/operator_routes/noise_metric"
REPORT = ROOT / "reports/operator_routes/noise_metric"
os.environ["NUMBA_CACHE_DIR"] = str(CACHE / "numba")

LENGTH = 256
SHOTS = (1, 3, 5, 10)
FULL = 0  # shot code of the full training split
DRAWS = 20
MAX_TEST = 2000
PENALTIES = (1e-5, 1e-4, 1e-3, 1e-2, 0.03, 0.1, 0.3, 1.0, 3.0)
BETAS = (30, 100, 300, 1000, 3000)
FLOOR = 0.02
SEED = 20261222
