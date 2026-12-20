# 026 pose limit — what sets the roughly 80 mm floor of pose-only training

Verdicts (rules R0, S1, S2, fixed 2026-12-20 before any result):

- **R0: REPRODUCED, exact.** Reference arm R reads 79.0611 mm on test, identical to recorded
  D seed 0 (R - D0 = 0.00 mm), and its `history.csv` matches the record in every column except
  `epoch_s`. The reference is therefore the recorded D mean, 78.96 mm, with no provisional label.
- **S1: POSES_MATTER.** Halving the training poses (Q50) raises the test head error to 88.83 mm:
  delta50 = +9.86 mm against the 4.2 mm threshold. This measures the cost of halving. That more
  poses would help is an inference (see D1), not something measured here.
- **S2: HEAD_DOES_NOT.** A larger pose head (H, 1024 x 3) reads 88.24 mm: deltaH = +9.28 mm. It
  is worse, not better, and it also trains worse (train fit 74.90 mm vs 68.88 mm for R; final
  train_pose 0.1417 vs 0.1097). It under-fits in 8,000 steps. So this is not evidence that a
  bigger head could never help with a longer schedule.

Spec: `specs/026-pose-limit/spec.md` (rules fixed 2026-12-20, before any result). All runs:
arm D recipe from slice 025 (plain AE, 128-d latent, pose weight 10,000, pose head on mu),
`smpl_proc_v3`, batch 64, lr 1e-3 cosine, AdamW weight decay 0, training seed 0, 8,000 optimizer
steps in every arm (so fewer-pose arms run more epochs). Subset seed 0 (nested subsets).

## Main table (test head error, mm; lower is better)

| Arm | Train poses | Epochs | Steps | Test head | Val head | Train fit | Gap g (test - train fit) | Final train_pose | Delta vs ref |
|---|---|---|---|---|---|---|---|---|---|
| D seed 0 (025 record) | 6,400 | 10 | 8,000 | 79.06 | 81.55 | n/a | n/a | 0.1097 | n/a |
| D seed 1 (025 record) | 6,400 | 10 | 8,000 | 79.55 | 81.67 | n/a | n/a | 0.1101 | n/a |
| D seed 2 (025 record) | 6,400 | 10 | 8,000 | 78.28 | 80.37 | n/a | n/a | 0.1078 | n/a |
| **D mean (ref)** | 6,400 | 10 | 8,000 | **78.96** | 81.20 | n/a | n/a | 0.1092 | 0.00 |
| R (reference rerun, seed 0) | 6,400 | 10 | 8,000 | 79.06 | 81.55 | 68.88 | 10.18 | 0.1097 | +0.10 |
| Q50 (half the poses) | 3,200 | 20 | 8,000 | 88.83 | 91.68 | 61.27 | 27.56 | 0.0757 | +9.86 |
| H (head 1024 x 3) | 6,400 | 10 | 8,000 | 88.24 | 90.21 | 74.90 | 13.34 | 0.1417 | +9.28 |
| Q25 (quarter of the poses) | 1,600 | 40 | 8,000 | 127.75 | 132.38 | 42.11 | 85.64 | 0.0314 | +48.79 |

Train fit = head error on the arm's own training images (51,200 / 25,600 / 51,200 / 12,800
samples for R / Q50 / H / Q25). The 025 runs did not record it. Delta vs ref is the arm's test
head minus the D mean, 78.9645 mm. D seeds 0 / 1 / 2 are the recorded 025 runs
(`docs/results/025-direct-regression/`); R, Q50, H and Q25 are in this folder.

## D1: shape of the learning curve (descriptive, no rule)

- delta25 = +48.79 mm (Q25 minus ref); delta50 = +9.86 mm. Decrement ratio
  rho = delta50 / (delta25 - delta50) = 0.253.
- Predicted gain from doubling to 12,800 poses = delta50 x rho = about 2.5 mm (geometric
  decrements: an assumption, not a measurement). For comparison, slice 015's probe decrements
  were 25 then 19 mm (rho about 0.76).
- Caveat for readers. The curve is steep going down in pose count, but the rule's extrapolation
  predicts a gain from doubling that is below the 4.2 mm meaningful bar. The fired next slice
  (16,000 poses, 2.5x the current set) may therefore yield only a few mm. The curve assumes
  smoothness, one seed and one subset draw.

## D2: generalisation gap (descriptive)

- g = test head minus train fit: R 10.18 mm, Q50 27.56 mm, H 13.34 mm, Q25 85.64 mm.
- g(R) = 10.18 mm is above M = 4.2 mm, so the rule does not flag R as under-fitting. S1 is
  POSES_MATTER with g(R) >= M, so the README rule's disagreement flag (POSES_MATTER with
  g(R) < M) does not fire.
- But R's train fit is itself 68.88 mm. Most of its roughly 79 mm test error is already present
  on images it trained on: it is mostly fit error, not a generalisation gap. That points at the
  schedule and at what the latent holds (suspects 3 to 5) as well as at data.
- Fewer poses at equal steps means each pose is seen 2x (Q50) and 4x (Q25) as often. Train fit
  improves (68.88, 61.27, 42.11 mm for R, Q50, Q25) while test worsens. That is the expected
  signature of a data limit, not a defect.

## Decision-table row that fired

Copied from the spec:

| S1 | S2 | Next slice |
|---|---|---|
| POSES_MATTER | HEAD_DOES_NOT or UNCLEAR | **More poses**: generate `smpl_proc_v4` with 16,000 poses (≈ 60 min, new split, anchor) and train arm D (seed 0) and the VAE control on it at 8,000 steps. |

## What the outcome implies for suspects 3 to 5 (copied from the spec)

- S1 POSES_MATTER: the 128-d bottleneck and the encoder are not the binding limit at this step
  count (fewer poses hurt, so the model uses the data it gets); ambiguity cannot be the main
  floor, because irreducible ambiguity would not depend on the pose count.
- S2 HEAD_DOES_NOT: the latent's pose content, not its reader, sets the error: suspects 3, 4
  or 5 (or 1).

## Expectation vs outcome

Expected before the run (not a rule): R reproduces exactly; delta50 +3 to +6 mm; delta25 +8 to
+14 mm; deltaH -2 to +2 mm; g(R) 5 to 15 mm.

- R: reproduced exactly, as expected.
- delta50 = +9.86 mm: larger than expected.
- delta25 = +48.79 mm: far larger than expected.
- deltaH = +9.28 mm: outside the expected band, on the worse side.
- g(R) = 10.18 mm: inside the expected band.

## Checks

- Every `metrics.json`: `selection.weights` final at the last epoch (R 10, Q50 20, H 10,
  Q25 40); `training.steps` 8,000; `training.train_poses` 6,400 / 3,200 / 6,400 / 1,600 and
  `training.train_samples` 51,200 / 25,600 / 51,200 / 12,800 (R / Q50 / H / Q25);
  `training.train_pose_fraction` present only for Q50 (0.5) and Q25 (0.25).
- `pose_head.hidden` is [256, 256] for R, Q50 and Q25 (117,320 parameters) and
  [1024, 1024, 1024] for H (2,305,096 parameters).
- `train_fit` is present in every new arm, and its `samples` equals the run's train samples.
- Every `run_info.json`: git commit `d16a744`, dirty false.
- R's `history.csv` equals D seed 0's in every column except `epoch_s`; test and val head are
  equal.
- Tests at head (block-B run): 728 passed.

## Run log

| Run | Mean epoch_s | Train wall | Run wall | Peak RSS |
|---|---|---|---|---|
| R | 462.9 s | 4,630 s | 5,175 s | 6,168 MB |
| Q50 | 175.6 s | 3,514 s | 3,683 s | 6,113 MB |
| H | 374.7 s | 3,748 s | 3,975 s | 6,053 MB |
| Q25 | 101.8 s | 4,077 s | 4,219 s | 6,169 MB |

- Three tracked tasks of 2 hours each. Pass 1 trained R, then Q50 to epoch 11, and hit the cap;
  pass 2 resumed Q50 from epoch 11, trained H, then Q25 to epoch 13 and hit the cap; pass 3
  resumed Q25 from epoch 13 and reached `QUEUE_DONE`. Both resumes worked.
- No `STALE`, no `QUEUE_INCOMPLETE` and no `MEMORY_STOP` line in `data/limit026_queue.log`.
- R's epoch 1 took 1,915 s (about 313 s in the other epochs) because slice 027's run and test
  suites shared the 4 cores. This slowed R and does not change its numbers: its history is
  identical to the record apart from `epoch_s`.
- All arms ran from git `d16a744`, not dirty. Peak RSS stayed between 6.05 and 6.17 GB.

## Limits (spec)

- One seed per new arm (0). A single-seed difference near M can be seed noise (U = 2.09 mm).
- 8,000 optimizer steps (the 10-epoch budget), not 60 epochs; the limit at 60 epochs (about
  65 mm) may differ. Equal steps means the 25 % arm sees each pose 4x as often as R.
- One nested subset draw (subset seed 0); the noise of which poses are kept is unmeasured.
- Fewer-poses arms also fit the pose standardisation on fewer poses (part of "less data").
- The head arm tests one larger MLP (width and depth together), not other heads, learning
  rates or regularisation.
- Near pose-only arm D (lambda 10,000), not the VAE the project keeps; transfer rests on 025's
  TIE.
- Synthetic silhouettes only (`smpl_proc_v3`, mean body shape, 8 ring cameras).
- Extrapolating to more poses (D1) assumes a smooth learning curve.

## ELI5

We asked two questions about why the model reads poses with about 79 mm of error. First: is it
short of different poses to learn from? We trained copies on half and on a quarter of the poses.
Half the poses was clearly worse, and a quarter was much worse, so the model is hungry for
variety of poses. Second: is the part that reads the pose too small? We gave it a much bigger
pose reader. It did not help, and in the same training time it did worse. But even on the
pictures it trained on, the model is still about 69 mm off, so more poses alone will not fix
everything. Our forecast for doubling the poses is only about 2 to 3 mm of gain.
