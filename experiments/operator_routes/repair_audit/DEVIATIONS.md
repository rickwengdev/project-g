# Readings of the plan and deviations

Written before any audit arm was computed on the 24 confirmation tasks.

No instruction of the plan was found impossible. Points the plan leaves open, and how they were read:

1. The gate (recorded arms D0, D1, D3, D6, D7 on the clean view) was run on the 24 tasks before the freeze, because the plan makes it the first step. It only recomputes numbers that were already stored. No audit arm was computed there.
2. Development used 12 of the 20 tasks in data/universal_delta/new_series, seed 137, both networks. The plan names no development tasks.
3. "Over the budget" follows the recorded code: the largest mid-layer error ratio over the clean, affine and noise test views is above 1.05. The same rule is used relative to D4.
4. D8 and D9 keep the intercept of D4 fixed and change only the kept weights, in the same rank-four basis as D6 and D7. The recorded procedure changes weights only.
5. D5 penalises the change of the kept weights, not the intercept. A fold holds whole inputs with all three views. The strength is relative to the mean variance of the kept features.
6. The sensitivity weights of D10 to D12 are computed on the three calibration views and scaled to mean 1 over all their tokens.
7. E1 and E3 are fitted on the clean test inputs only, because the headline metric is the clean view.
8. E2 and E3 share one optimiser setting. It is chosen on development by the KL of the held-out third, never by labels. E3 takes the held-out third for early stopping from inside the half it is trained on, so the other half is untouched by it. The split into halves is random and does not use labels.
9. Addition: E3swap trains on the second half and is scored on the first. The decision rule uses the single direction E3 as written in the plan. The average of both directions is reported next to it.
10. Addition: the stress view of the recorded study is also saved for every arm. It enters no decision.

Added by the second agent, who took over the interrupted route, still before any audit arm was computed on the 24 confirmation tasks:

11. Every module was read against the plan and the recorded code. The 44 gate cells already on disk were written by code that needed no change and matched the record exactly, so the gate was resumed, not restarted.
12. The optimiser of E2 and E3 is the one with the lowest mean log ratio of held-out KL to its start, over all development cuts and over E2, E3 and E3swap with equal weight. This rule was written before the development run.
13. "Stop all work" uses the point estimate of E3 minus D4 on the held-out half (at most +0.3), "room left" uses its lower bound (above +1.0), as the plan words them.
14. The D4 start of E2 was fitted on all calibration inputs, so its held-out third is not independent of the start. This favours stopping early. It does not affect E3, whose start never saw test inputs.
15. Repairs of the inherited code: network files are now written atomically, the freeze also hashes common.py and the two cvrm files, two docstrings about the old bias were corrected, and the development report prints the optimiser rule of point 12.
16. Last change before the freeze: a KL summed in float32 can round to just below zero, so the log ratio clips it at zero (report only). The confirmation report was dry-run on relabelled development records in the scratchpad. Development chose lbfgs_white by the rule of point 12.
