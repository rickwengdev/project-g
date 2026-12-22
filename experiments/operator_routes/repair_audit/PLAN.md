# repair_audit: does the recorded pruning result survive a baseline with an intercept, and how much is left to gain?

Written 2026-12-22 before any of the audit arms was computed on the 24 tasks at three seeds.

## Why
The main positive operator result of this project is on 24 series tasks: subset-guarded repair minus OLS, +0.238 accuracy points [0.065, 0.424] (reports/universal_delta/subset.json, experiments/universal_delta/robust.py). That OLS has no intercept and leaves the old bias in place. Published repairs refit the intercept. A probe on other tasks attributed about half of the logit-error gain of the logit-aware mean to the missing intercept.

## Procedure
Retrain the same 144 networks with bench.train (24 tasks, conv and attention, seeds 137, 281, 523). Reproduce the recorded arms first: accuracy of naive, ols, mean and subset_joint must equal the values stored in data/universal_delta/subset_recovery/<task>_<net>_<seed>.json (clean view, both layers) up to one test case. If they do not, stop and report the mismatch. Use the same calibration inputs (at most 128, three views), the same kept channels and the same test views.

## Arms
D0 uncut. D1 cut. D2 cut, bias refitted to the calibration mean. D3 OLS as recorded. D4 OLS with intercept. D5 ridge with intercept, strength by 4-fold cross-validation over calibration inputs. D6 recorded unrestricted logit-aware mean. D7 recorded subset-guarded joint solution. D8 and D9: the procedures of D6 and D7 started from D4 (residuals, budget and logit targets taken with the intercept in place). D10 half-sensitivity weights with intercept: token weight 1/2 + s/2, s = squared norm of the derivative of the class-centred logits with respect to that token's layer output at the uncut network, mean 1. D11 the same without intercept. D12 the same weights shuffled over tokens, with intercept. The mixer projection has no bias, so an intercept there adds 24 numbers; say so.
Ceilings for a fixed mask: E1 OLS with intercept fitted on the unlabelled test inputs. E2 teacher matching on the calibration inputs (minimise KL to the uncut network over the kept weights and bias, started from D4, with a held-out third for early stopping). E3 the same on the test inputs, trained on one half and scored on both halves. Report training loss so that optimisation failure is visible.

## Metrics
Clean-view accuracy, centred logit error and KL against the uncut network, mid-layer error, share of cuts above the 5 percent mid-layer budget (budget relative to D3, as recorded, and relative to D4).
Task means over networks, seeds and layers. 95 percent interval from 10,000 task resamples stratified by UCR and UEA, seed 414821, as in the original analysis.

## Decision
Primary: D7 minus D4 in accuracy, next to the recorded D7 minus D3.
- If the lower bound is at or below 0, the recorded advantage does not survive a standard baseline and the notebook must say so.
- Also report D6 minus D4, D8 minus D4, D9 minus D4 and D10 minus D4, and the share of the log logit-error gain of D6 that D4 already has.
- If E3 on the held-out half is at most +0.3 points above D4, stop all work on linear repair of these layers. If its lower bound is above +1.0, there is room left.
- The run is uninformative if D1 costs less than 2 points against D0.
Prior work to credit: Pruning with Compensation 2108.13728, CORP 2602.05243, GRAIL 2602.23795, GuidedQuant 2505.07004.
