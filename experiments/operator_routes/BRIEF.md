# Operator routes: shared briefing for every agent

Date 2026-12-22. Repository root is the current directory. Read this file first. Everything below was checked against the repository unless marked (inference).

## The question

The owner asked to "try other routes on the universal operator line". "Operator" is read broadly:
(a) a token/feature mixing layer reusable across signal types, or
(b) one closed-form computation (update, repair, feature map, statistic) reusable across layers, tasks and models.
A route is worth keeping if a cheap local experiment could show something that simple baselines cannot already do.

## What is already known here (do not re-propose these as they stand)

1. CVRM mixer (block-wise near/far ridge regression, cross-fitted gate). Round 1: 5 tasks, 6 mixers, 3 seeds. Round 2: 15 UCR tasks, 11 neural mixers, 5 seeds, mean accuracy:
   MiniRocket+Ridge 94.31 | cross 86.18 | fixed-half 85.56 | learnable offset 85.50 | mean-only 85.43 | near 85.39 | far 85.27 | attention 85.04 | mamba 85.01 | depthwise conv 84.45 | no mixer 84.14 | linear attention 83.75.
   Two-way analysis of those 825 saved runs (computed 2026-12-22): dataset explains 91.9% of variance, seed 5.0%, dataset x mixer 2.9%, mixer main effect 0.2%; F(10,140)=0.975, p=0.47. With 15 tasks the 80%-power detectable mean difference is about 1.3 points. (inference) In this small-network testbed the choice of token mixer is not measurable, and the backbone is 8 points behind random convolution features plus ridge.
   Using mixing residuals as a second MiniRocket bank was worse than two raw banks (-1.29 fixed, -0.74 cross).
2. Shared delta solver: max_d min_s g_s'd - d'H_s d/2, solved through its simplex dual, with a rejection certificate rho* = min norm point of the gradient hull. In every accuracy comparison so far the worst-case solution equals the plain mean solution within noise (pruning +0.012 [-0.035, 0.055]; low-label heads 80.371 vs 80.419; detectors +0.013).
3. Structured pruning repair, 24 unseen series tasks x 2 backbones x 3 seeds x 2 layers, accuracy: full 67.330, plain cut 62.868, OLS repair 65.631, unrestricted logit-aware mean 66.071 (breaks the 5% mid-layer budget in 97.9% of cases), subset-guarded 65.870. OLS there has no intercept and keeps the old bias. The kept channels are chosen by activation energy times outgoing weight norm.
4. MobileNetV3-L, penultimate 960 channels cut to 480, top-1 on images already looked at: OLS on calibration images 42.44, weight-only 8th-order Hermite covariance prior 49.30; with a better channel mask 52.09 (8th order) / 52.78 (1st order) / 53.09 (UDFC linear) / 53.56 (class-direction blend, exploratory); uncut 63.06. The pooled layer gives one sample per image, so OLS is underdetermined. A fixed 50/50 trace-matched blend of prior and data exists in code (`analytic_op.baseline`, arm "blend").
5. ImageNet-V2 1000 classes, one internal cut: full 68.26, cut 61.215, OLS 62.3925, constrained 62.3900.
6. Detector coordinate correction: gain on WIDER equals a fixed four-parameter constant; fails on external data. Annotation-convention ranking flips on COCO vs Sama-COCO: 0 replicated material flips, stop rule fired. Do not propose detector box correction or label-convention ranking.
7. Recurring pattern: constants, means, fixed-half and OLS match or beat the adaptive or worst-case versions.

## Prior art the project already concedes

Guided filter, test-time regression, local linear attention, stacked regressions, FocalNet, MGDA duality, OBS/OBC, UDFC (data-free linear compensation), dual activations via Hermite expansion, REPAIR, MiniRocket/Hydra/MultiRocket.

## Local resources (no downloads, no pip installs, no network data)

- Apple M1 Pro, 6 performance + 2 efficiency cores, 16 GB RAM, about 20 GB free disk. Use at most 2 torch threads per process and never more than 2 heavy processes per agent.
- `.venv/bin/python` 3.12: numpy 2.2, scipy 1.18, torch 2.16 (CPU, MPS), sklearn 1.8, onnx, onnxruntime, cv2, PIL, sympy, mambapy. Missing: torchvision, timm, transformers, tokenizers, safetensors, pandas, matplotlib, pyarrow.
- `data/phase2/aeon/bin/python` is a separate environment with aeon 1.7 (MiniRocket, Hydra, MultiRocket), numba, numpy 2.5, sklearn. It has no torch.
- Time series, all with fixed train/test splits, arrays x,y,xt,yt channel-last, already normalised on train: 35 UCR in `data/phase2/*.npz` (also raw, raw_test), 20 UCR in `data/universal_delta/new_series/*.npz`, 12 UCR + 12 multivariate UEA in `data/universal_delta/unseen/*.npz`. Others: `data/cross/input_{digits,speech,activity,age,ford}.npz` with train,y,test,labels (digits and age are 8x8 maps).
- One 40-epoch training of the small backbone (`experiments/cvrm/train.py:Backbone`, dim 24; trainer `experiments/universal_delta/bench.py:train`) takes 0.5 to 3 s for the small sets.
- Saved predictions of 995 round-2 runs: `data/phase2/trials/<Task>_<seed>_<mode>_<width>.npy|json`, modes equal cross anchored near far mean attention linear conv mamba none, and `<Task>_<seed>_minirocket`.
- Images: 5,000 COCO val2017 photos in `data/paired_coco/images.zip` (read only; usable as unlabelled natural images). MobileNetV3 large (V2 weights) and small (V1) checkpoints: `data/universal_delta/mobilenet_v3_{large-5c1a4163,small-047dcff4}.pth` (the architecture must be rewritten in plain torch). Ten public COCO detectors as ONNX in `data/paired_coco/*.onnx`.
- GPT-2 small: `~/.cache/huggingface/hub/models--openai-community--gpt2/snapshots/*/` (model.safetensors, vocab.json, merges.txt; the loader and BPE must be written by hand, both are short). English text: `~/.cache/huggingface/datasets/HuggingFaceH4___no_robots/**/no_robots-{train,test}.arrow` (Arrow IPC, string columns can be pulled out by hand).
- Reusable code: `experiments/universal_delta/{solver,bench,projection,robust,subsets,prior,compress}.py`, `experiments/phase2/{model,study,rocket}.py`, `experiments/cvrm/operator.py`, `experiments/universal_delta/vision/analytic/analytic_op.py`. Notes with all formulas: `research_notes/notebook/01-app-engineering.md` sections 4-5 and `05-universal-delta.md` sections E.1, E.2, E.7, E.9.

## Data status

Every local test split has been opened by some earlier experiment, so nothing here is a blind test. Still separate development from confirmation: choose everything on development tasks, freeze, then run confirmation tasks once. COCO photos were never used with the MobileNets or GPT-2 text with anything.

## Rules

- Do not touch git (no add, commit, checkout, stash). Do not modify or delete existing files. Leave `experiments/paired_coco`, `reports/paired_coco`, `tmp` and every `*_lock.json` alone. Stop only processes you started.
- New code goes to `experiments/operator_routes/<route>/`, results to `reports/operator_routes/<route>/`, caches to `data/operator_routes/<route>/`. Quick probes go to the session scratchpad.
- Web searches are for literature only. Never put the project name, the owner's name, file paths or unpublished numbers in a query.
- Report numbers exactly as produced. Say what was not run. A negative result is a valid result.
