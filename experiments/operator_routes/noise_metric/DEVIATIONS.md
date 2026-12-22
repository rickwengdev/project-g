# noise_metric: deviations and repairs

Everything in this section was written on 2026-12-22 before any confirmation number existed.

1. **Single precision in the inherited code (repaired).** The first development run computed the whitened
   kernels as x x' - (projection) in 32-bit floats. The two terms are up to 10^3 times larger than their
   difference, so arms B2 to B6, B12, B13 and B14 were corrupted at small penalties and in the leave-one-out
   selection (example: Trace, full split, B14 at penalty 0.01: 17 percent instead of 100). All kernels are now
   computed in 64 bits on features centred on the training pool, Ledoit-Wolf whitening is applied to the
   features instead of the kernel, and `checks.check_precision` tests an exact identity. All 35 development
   tasks were run again. The old files are in data/operator_routes/noise_metric/superseded_float32 and are not used.
   Kernels with more than 10^7 entries (speech and activity only) are stored in 32 bits after the subtraction.
2. **Open choices the plan does not name, fixed on development tasks with the rule used for beta.** One option
   per arm, the best mean over 1, 3, 5, 10 shots when each shot count has its own best penalty. Options are the
   feature scale: B7 and B11 noise-corpus sd or none; B8 support sd, support sd with floor 0.02, or none;
   B9 the same with the training pool; B10 none, noise-corpus sd, support sd, support sd with floor.
   Every arm with a beta (B2, B3, B4, B5, B6, B12) gets its own best beta from the same grid.
3. **B12 on development tasks** leaves the evaluated task out of the covariance; the confirmation uses all 35.
4. **Input of the baselines.** MiniRocket and ROCKET get the same series as the operator (resampled to 256,
   z-scored). B15 and B16 use the z-scored series at stored length, at most 256 points. B17 uses the stored
   input as it is. With several channels every ridge arm averages per-channel kernels, MiniRocket and ROCKET
   included; B15 and B16 sum squared differences over channels.
5. **B5** uses amplitude f^-2 as the plan writes (u = 2). A random walk in the usual sense has amplitude f^-1.
