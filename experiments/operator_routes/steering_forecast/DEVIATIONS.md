# Deviations and readings of the plan

Written before the freeze and before any confirmation pass.

1. **Development uses layers 3, 6 and 9.** The plan puts development at layer 6 but asks S10 and S11 for one coefficient per layer and dose fitted on development directions. That needs development passes at layers 3 and 9. The 8 development directions per layer and the development sequences were used there only to fit coefficients; no error table was made for those two layers.
2. **Development sequences.** They come from the same train text as the probes, cut by `common/gpt2.py` (first 64 tokens of a passage), not the probes' own block file.
3. **Confirmation blocks.** `blocks.json` came from the interrupted agent without its script. The list was reproduced exactly by this rule: go through the blocks in file order (train from 256, test from 0) and keep a block if it shares no run of 8 whitespace-separated words with any probe sequence, development block or earlier kept block. With punctuation removed and lower case, one population block shares a prompt line with a development population block, and one population and one test block share a run with a probe sequence. They were kept.
4. **Extra arms X1 and X2.** S6 and S7 with one coefficient per layer and dose, fitted exactly like S10. They keep the tuning effort equal. They enter no planned decision.
5. **Truth of S2.** S2 steers 2k prompts, so its truth leaves out all 2k. The other arms leave out k.
6. **k in the decision.** The plan names k = 1 and 4 for S3/S1 but no k for S3 against S6 and S7 or for the stop rules. Both are judged at k = 1 and at k = 4, a prediction needs both, and a stop at either one counts. k = 8 is shown and not judged. "At least 5 percent" means a ratio of at most .95 with an upper bound below 1. "Not at .3" is met if S3 fails that margin.
7. **KL** is averaged over 64 fixed test positions drawn before the freeze by seed, not over all 8,064.
8. **Per-head report** covers the steered block only, at doses .05 and .6 of the dose unit.

Repairs to the inherited code: a unit check compared a float32 number at 1e-9; an undecided contrast at dose .3 was counted as met; the coefficient file was half old; k = 8 was missing from the shown decision rows; there was no freeze step. Development caches were recomputed and are identical to the inherited ones. The estimator and forecast code was not changed.

## After the confirmation: change made on 2026-12-22 09:59 +0800

**All confirmation numbers of the first run had already been seen, by the author and by an independent referee, when this change was made. Nothing below is a blind result.**

Reason: the referee found that S6 and S7 take their finite differences at .05 of the dose unit and extrapolate 12 times to dose .6. The arms follow the plan and are computed correctly, but they are weak comparators. The referee had already tried a step of .3 on the confirmation data, so the step was chosen with those data in view.

Change:
1. New module `wide.py` with five arms. N1 is the unfitted one-sided correction raw + (dose/.3) (shift_P(.3) - shift_Q(.3)). N2 and N3 are S6 and S7 with a central step of .3. N4 and N5 are plain means of 43 and 87 steered population prompts per dose, the budgets of N1 and of S6/S7 per vector at k = 1.
2. `report.py` adds these arms to the tables and applies the wording of stop rule A to X2, N1, N2 and N3 as a sensitivity check. The planned decision still uses S6 and S7 as the plan defines them.
3. `freeze.py` can record amendments. `freeze.json` is unchanged; `amendments.json` holds the new hashes. `checks.py` tests the new arms.

At dose .3 N1 and N3 are the plain mean of all 128 steered population prompts, so they are not surrogates there. `arms.py`, `forecast.py`, `measure.py`, `heads.py`, the coefficients and the planned cells were not changed or rerun. Old reports: `result_before_fix.json`, `dev_result_before_fix.json`.
