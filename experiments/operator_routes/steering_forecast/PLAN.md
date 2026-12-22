# steering_forecast: closed-form response of a language model to a constant push, used as a correction term

Written 2026-12-22 before any confirmation data were used.

## Question
Screening many steering vectors needs the mean effect of each vector and dose over a text population. Can a closed-form forecast from weights and one-dimensional statistics of unsteered text cut the number of steered prompts, at doses where the linear response fails?

## Operator (GPT-2 small)
Add a constant vector d to the residual stream entering block S at every position. Target: mean over sequences and positions >= 1 of the change of the final residual (before ln_f), centred over the 768 coordinates.
prop(st, d) pushes d through blocks S..11 using only unsteered statistics st:
- head h contributes kappa_h (C(d) o g) W_V^h W_O^h, C = centring, g = LayerNorm gain, kappa_h = mean over sequences and queries of sum_j A_ij / rms(C(x_j)), attention pattern frozen;
- LayerNorm scale updated by rho = sqrt(s^2 + 2 m'C(d)/768 + |C(d)|^2/768)/s;
- each MLP neuron contributes E gelu(N(new mean, new sd)) - E gelu(N(old mean, old sd)), 24-node quadrature.
Estimator with k steered prompts Q and population P: CV = measured_Q(d) + prop(st(P), d) - prop(st(Q), d), coefficient 1.
Reference implementation of the probe: <scratchpad>/interp/prop.py and judge/s1.py. Rewrite it cleanly on experiments/operator_routes/common/gpt2.py and check that both agree.

## Arms
S1 raw k. S2 raw 2k. S3 CV. S4 forecast alone. S5 plain average of raw and forecast. S6 linear-response control variate: measured_Q(d) + (J_P - J_Q) d, both Jacobian actions by central difference at .05 of the dose unit, J_P on the population sequences (this is the published Guided-AP correction carried over to steering). S7 second-order control variate: S6 plus the central-difference curvature term for P and Q. S8 population first order alone and S9 population first plus second order alone. S10 CV with one coefficient per layer and dose fitted on development directions. S11 population forecast times one scalar gain per layer and dose fitted on development directions. S12 CV with the forecast of a different direction (negative control).

## Data
Development: layer 6, 8 directions, sequences from the train text used by the probes. Freeze everything there.
Confirmation, once: population statistics from 128 new train sequences of 64 tokens; 128 test sequences; layers 3, 6, 9; 24 new directions per layer (8 isotropic, 8 differences of token states, 8 unembedding rows); doses .3, .6, 1.0 times the median centred residual norm at that layer; k = 1, 4, 8 with 8 disjoint prompt groups. Truth for a group = mean over the test sequences outside it.

## Metrics
Primary: relative error |estimate - truth| / |truth|, geometric mean over directions and groups. Secondary: KL between next-token distributions when the estimated and the true mean shift are added to the unsteered final residual. Cost: steered plus unsteered passes for screens of 40, 200 and 1,000 vectors, counting the small-dose runs.

## Decision
95 percent intervals from 5,000 resamples of directions and prompt groups.
- Prediction: S3/S1 at most .85 at dose .6, k = 1, and at most .90 at k = 4, upper bound below 1, in each of the three layers. S3 beats S6 and S7 by at least 5 percent at doses .6 and 1.0, not at .3.
- Stop if S6 or S7 is as good or better at dose .6 (interval of S3 over the better one includes or exceeds 1 in at least two layers), or if S3/S1 includes 1 at dose .6 in two of three layers.
- Report per head how much of the response kappa_h explains against one constant per layer and against 1 minus attention to position 0. This is descriptive.
Prior work to credit: Guided-AP 2610.27393 (same arithmetic with a first-order surrogate), prediction-powered inference, 2605.05179 (Hermite propagation in random MLPs), 2604.08524 (OV analysis of steering).
