# prior_damping: a layer's own weights as the damping matrix of a closed-form repair

Written 2026-12-22 before any confirmation data were used.

## Question
Closed-form repairs of a cut layer damp the calibration covariance with a multiple of the identity. That encodes the belief that removed units are uncorrelated with kept units. Can a covariance predicted from the layer's own weights replace the identity and lower the damage when only 16 to 256 unlabelled inputs are available?

## Operator
One hidden layer with p units h, kept set K, dropped set D, outgoing weights W (p x d), bias b. n calibration inputs.
1. x_i = unit values of input i (mean over positions if the layer feeds average pooling). m = mean x_i, S = (1/n) sum (x_i-m)(x_i-m)', t = tr S, tm(G) = G t / tr G.
2. Sw = tm of the within-input position scatter (1/(nP)) sum (h_is-x_i)(h_is-x_i)'. Only for layers that have positions.
3. Weight prior. Preactivation a_j = mean, v_j = standard deviation, R = correlation of preactivations. c_l = E[phi(a+vZ) he_l(Z)] from experiments/universal_delta/prior.py. T = sum_{l=1..8} (c_l c_l') o R^{o l}.
   - Pooled conv layer after batch norm: T0 = prior.moment(filters, bn.bias, bn.weight, act, order=8, centered=True) (white input).
   - Fully connected hidden layer with input covariance Sig and mean mu: a = A mu + b, V = A Sig A'. In the MobileNets Sig = .5 S_prev + .25 tm(Sw_prev) + .25 tm(T0_prev). In the series networks Sig = Ledoit-Wolf shrinkage of S_prev.
4. C = S + a Sw + lam tm(T). Delta = (C_KK + 1e-4 tr(C_KK)/|K| I)^-1 C_KD W_D. W_K' = W_K + Delta. bias' = bias + m'W - m_K'W_K'.
5. (a, lam) from a in {0,1,3} (a = 0 only, if there are no positions) and lam in {0,.01,.03,.1,.3,1,3,10,30,100}, by 4-fold cross-validation over calibration inputs on KL(uncut || cut).

Every damping target A below uses the same family C = S + a Sw + lam tm(A), the same grid and the same cross-validation, so tuning effort is equal.

Mask: identical K for every arm, prior.eliminate(S + Sw + I t/p, W, |K|, ridge=1e-4, block=64), computed from the calibration inputs of that draw. Never from T.

## Arms
A1 mean-only: keep W_K, refit the bias. A2 identity, a = 0. A3 identity with positions. A4 as A3 but S and Sw from 10 views of each photo (centre and four corner crops, each flipped); folds split photos, not views. A5 diagonal of S + Sw as target. A6 linear weight Gram (preactivation covariance under white input, no activation function; the ReForge-style target). A7 first Hermite order only. A8 weights only: C = T, data used for the mean only. A9 fixed 50/50 trace-matched blend of S and T. A10 CORP setting (centred, intercept, ridge 1e-3 of the mean diagonal). A11 GRAIL setting (uncentred, no intercept, ridge 1e-3 of the mean diagonal). A12 (hidden layers behind a pooled layer only) positions rescaled to the pooled variance and pushed through the layer as pseudo-samples, used as target. A13 permuted T (one fixed permutation), control. A14 this operator. A15 this operator without tuning: a = 1, lam = 256/n.
Simple arms for the primary comparison: A1, A2, A3, A4, A5, A9, A10, A11, A12.
Unit test: T against a Monte Carlo covariance with 200,000 Gaussian inputs, relative Frobenius error below 3 percent.

## Data
Development: the 3,000 COCO photos already used by the probes, that is np.random.default_rng(0).permutation(len(names))[:3000] of the sorted jpg names in data/paired_coco/images.zip, with MobileNetV3-Large. Series networks: the 35 tasks series.DEV.
Confirmation, run once:
- the other 2,000 photos, in the order of that same permutation: 1,000 pool, 1,000 evaluation. (A few hundred of them passed once through the uncut networks in a sanity check of the re-implemented models. No repair was ever computed on them.)
- MobileNetV3-Small, last conv 576 to 288 and hidden layer 1024 to 512 (resize 256, crop 224). MobileNetV3-Large, 960 to 480 and 1280 to 640 (resize 232, crop 224), as replication on new photos.
- n in {16, 64, 256} with 20 draws from the pool for Small and 10 for Large, and n = 1000 once.
- Third family with true labels: the readout hidden layer (120 to 48 to classes) of the conv and attention series backbones from bench.train, seeds 137, 281, 523, on the 44 tasks series.CONFIRM. n in {8, 16, 32} training inputs, used without labels. Severity (48 to 24 or 48 to 12) is fixed on development tasks: the milder one for which A1 costs at least 3 accuracy points on average.
- Known failure, reported as a boundary: GPT-2 small MLP, layers 2, 5, 8, 3072 to 1024, 256 and 1,024 calibration tokens, Sig from the calibration tokens with Ledoit-Wolf shrinkage, KL of the next-token distribution on test text.

## Metrics
Primary KL(uncut || cut), mean over evaluation inputs. Secondary top-1 agreement with the uncut network, centred logit error, and accuracy where labels exist.

## Decision
Primary: ratio of mean KL, A14 over the best simple arm, at n = 64, on each of the two layers of MobileNetV3-Small. "Best simple arm" is the one with the lowest mean KL on the evaluation photos themselves, which favours the baselines. 95 percent interval from 5,000 resamples of evaluation photos and draws together.
- Success on a layer: upper bound below 1. Prediction: ratio at most .93 on the pooled layer and .90 on the hidden layer.
- Stop the route if both layers fail. Narrow the claim if one fails.
- Stop also if A13 recovers more than one third of the KL gain of A14 over A3, or if A6 or A7 is within 2 percent of A14 on both layers (then the nonlinear propagation is not needed and the credit goes to the published linear weight Gram).
- The series family counts as a second model family only if A14 beats the best simple arm in KL at n = 16 with an interval below 1.
Prior work to credit: ReForge 2605.12843 (weight-derived plus few-shot Gram for merging), 2006.16971 (pseudo sample size), UDFC 2308.07209, CORP 2602.05243, GRAIL 2602.23795, 2403.16163 (covariance propagation).
