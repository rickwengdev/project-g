# prior_damping: open choices and deviations

Written before freeze.json and before any confirmation number.

## Impossible as written
1. Unit test "Frobenius error below 3 percent against 200,000 Gaussian inputs". One such run already has a sampling error of 3.8 percent (pooled layer of the large network) and 4.3 percent (hidden layer), so an exact T cannot pass. checks.py prints the plain error and asserts 3 percent on the error with the sampling noise removed: for independent runs A and B, <T-A, T-B> is an unbiased estimate of |T-truth|^2.
2. A4 (ten views) does not exist for series and tokens, which have no crops. A12 is run only on the MobileNet hidden layers. The series readout input is four segment means and a maximum, so single positions cannot be pushed through it. The simple arms there are those that remain.

## Choices the plan leaves to development
3. A4 also refits the bias from the mean of the ten views. On the 12 development draws this was equal or slightly better in KL (sum over six settings 2.0410 against 2.0426), so the choice favours the baseline.
4. The kept set comes from all calibration inputs of the draw and is shared by the cross-validation folds. A fold-wise mask was tried on one development draw: level of the held-out KL closer to the evaluation, nearly the same chosen knobs.
5. Series: 5 draws per network. Task KL is the mean over test inputs. The ratio is mean KL over tasks, networks and draws, and the interval resamples tasks and draws together. If a task has fewer than n training cases, all of them are used.
6. Series severity: A1 costs 2.95 points at 48 to 24 and 11.48 points at 48 to 12, averaged over n, draws and the 35 development tasks. The rule gives 48 to 12.
7. GPT-2: passages of 64 tokens, 256 tokens = 4 and 1,024 = 16 passages, folds split passages, the cut layer acts at every position, held-out KL at every position, test KL at every fourth position of 128 test passages, 3 draws from 256 training passages. Confirmation passages share no 8-token run with development or probe passages (blocks.json).
8. The primary interval keeps the best simple arm fixed at the point estimate, as the plan defines it. An interval that chooses it again in every resample is reported next to it.
9. The stop rules are evaluated at n = 64 on the two layers of the small network. The A13 rule fires if the share exceeds one third on either layer, or if A14 does not beat A3 there. The A6/A7 rule fires if one of the two arms has KL at most 1.02 times that of A14 on both layers, which includes being better.
