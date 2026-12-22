"""Import this first: two BLAS threads at most, unless the caller asked for fewer."""

import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(name, "2")
COUNT = int(os.environ["VECLIB_MAXIMUM_THREADS"])
