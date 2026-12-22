# noise_metric: one feature map and one metric computed from synthetic noise, for every signal task

Written 2026-12-22 before any confirmation data were used.

## Question
Fixed random-convolution features with ridge are the strongest operator in this project. With few labels their redundancy hurts. Can one metric, computed once from synthetic noise and never from real data, remove that redundancy for all tasks?

## Operator, all constants computed once from noise
1. Corpus: 28 groups of 60 series, length 256. Group g draws u ~ U(0, 2.5), amplitudes f^(-u), one shared random template plus independent draws, then each series is z-scored.
2. Map: the 84 MiniRocket kernels, dilations {1,2,4,8,16,28}, zero padding 4d, 8 thresholds per kernel and dilation = quantiles (sorted fractional parts of 0.618 j) of the convolution outputs pooled over the corpus. Feature = share of time points above threshold. 4,032 features.
3. s0 = root mean within-group variance per feature, floor 0.02. x = features / s0.
4. U stacks the 28 group matrices (F - group mean)/s0, each scaled to Frobenius norm 1, divided by sqrt(28). Metric M = (I + beta U'U)^-1.
5. Task: resample to 256, z-score each series, kernel x'Mz, centred ridge on the labelled support set. Nothing else is fitted.
Several channels: K = mean over channels of the per-channel kernel, same constants.

## Arms
B1 fixed map, no whitening. B2 this operator. B3 only the diagonal of the noise metric. B4 noise covariance from white noise only (u = 0) and B5 from random walks only (u = 2). B6 feature indices of U permuted (control). B7 differences between adjacent thresholds. B8 MiniRocket (9,996 features) fitted on the support set only. B9 MiniRocket fitted on the unlabelled training pool. B10 original ROCKET, 10,000 kernels, bias U(-1,1), PPV and max, no data used. B11 fixed map with U(-1,1) thresholds. B12 covariance from the 35 real development tasks instead of noise (reference). B13 whitening with the Ledoit-Wolf covariance of the support set (within class), and B14 of the unlabelled training pool. B15 1-NN Euclidean, B16 1-NN DTW with a 10 percent window. B17 (multichannel stage) RBF kernel ridge on the flattened input, bandwidth and penalty by leave-one-out.
Ridge penalty: per arm and shot count, the value from {1e-5 ... 3} times the mean diagonal that is best on the 35 development tasks, then frozen. Also report every ridge arm with leave-one-out selection inside the task.

## Data
Development: the 35 tasks series.DEV. beta in {30,100,300,1000,3000} and the penalties are frozen there.
Confirmation, once: stage 1, the 32 univariate tasks of series.CONFIRM (20 in new_series, 12 in unseen). Shots 1, 3, 5, 10 per class (all available cases if a class has fewer), 20 support draws from the training split, and the full training split. Official test split, at most 2,000 cases chosen by a fixed seed. Stage 2, universality: the 12 multichannel tasks plus speech (13 channels) and activity (9 channels) from data/cross, same constants, same shots.

## Decision
Metric: accuracy, tasks weighted equally, 95 percent interval from 20,000 task resamples.
Primary: B2 minus B1, averaged over 1, 3, 5, 10 shots, stage 1.
- Success: mean at least +0.5 and lower bound above 0.
- Stop if the interval includes 0, or if B2 beats B7 by less than 0.1 on average.
- Practical value needs B2 minus B8 (support-only MiniRocket) at least +0.5 with a lower bound above 0. If the primary passes but this fails, report "real but not useful".
- Prediction: no gain on full training splits (within 0.5 of zero). Stage 2 gain at least +0.3; if absent, restrict the claim to univariate series.
Prior work to credit: whitened HOG (Hariharan 2012), WCCN (Hatch 2006), SINBAD (2311.14773), MiniRocket section 4.3.2 (U(-1,1) thresholds are worse), RocketPFN 2606.21786 and MASHT 2607.19234 (in-context readouts gain more than ridge; not available locally, state as a limitation).
