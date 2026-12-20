# 028 schedule and ambiguity: does a longer schedule lower the roughly 79 mm, and how much of it is ambiguity?

Verdicts (rules A0, S, A1 to A3, D3, AMB, fixed 2026-12-20 before any result):

- **A0: REPRODUCED, exact.** The analysis harness reproduces the recorded numbers on every run
  and split it touched. R (026, 10 epochs): test 79.0611 = recorded 79.0611, train 68.8784 =
  recorded 68.8784. S30: test 65.6568 = recorded 65.6568, train 43.8194 = recorded 43.8194. All
  four are exact at 6 significant digits, so R-based and S30-based labels carry no
  "not applied: harness" note and no "provisional" label (R was not retrained).
- **S: HORIZON_HELPS.** S30 (arm D recipe, 30 epochs, 24,000 steps) reads 65.6568 mm on test.
  dS against the 3-seed D mean (78.9645 mm) is -13.31 mm, against the 4.2 mm margin. Against R
  alone (same seed, 79.0611 mm) it is -13.40 mm. This is a horizon comparison on purpose, not an
  equal-budget comparison: S30 never enters the 10-epoch ledger table.
- **A1: MIRROR_MINOR.** On R's test analysis the mirror gain is 0.102 mm (cut points: material
  at 4.2 mm or more, minor at 2.09 mm or less). Flip fraction 0.61 % of samples.
- **A2: VIEW_DEPENDENT** on R's test analysis: view spread 8.456 mm against the 8.4 mm cut
  (2M). It clears the cut by 0.056 mm. The noise check does not flag it: the within-noise bound
  is 4.03 mm, below M = 4.2 mm, so the label is not called "within noise". Descriptive only: on
  S30's test analysis the spread is 6.906 mm, which is **UNCLEAR** (between 4.2 and 8.4 mm).
- **A3: DEPTH_MATERIAL** on R's test analysis: depth excess 10.685 mm (material at 4.2 mm or
  more). **A3 is a new, uncalibrated metric** (designed for this slice, no earlier record to
  compare it with); read every DEPTH verdict in this file with that in mind.
- **AMB: YES (depth metric only).** AMB is YES because A3 is DEPTH_MATERIAL. A1 is MINOR, so the
  verdict rests on A3 alone.
- **D3 (descriptive):** train fit 68.8784 to 43.8194 mm (-25.06 mm). Gap g (test minus train
  fit) 10.18 to 21.84 mm, so dg = +11.65 mm (at or above M): **gap widened**.

Spec: `specs/028-schedule-ambiguity/spec.md`. Plan and tasks in the same folder. Records in this
folder: the S30 training run and two analysis runs (R and S30). No `.pt` files.

## Why this slice, and not the row that fired in 026

The 026 decision table fired "More poses" (S1 POSES_MATTER, S2 HEAD_DOES_NOT): generate
`smpl_proc_v4` with 16,000 poses and retrain. The operator chose "Longer training" instead
(question card, 2026-12-20). This is a deliberate departure from a pre-registered table. The
reasons recorded in the spec:

1. The forecast gain from more poses is small. With 026's measured decrements (+9.86 mm when
   halving, +48.79 mm when quartering; ratio 0.253) the predicted gain from doubling to 12,800
   poses is about 2.5 mm, below the 4.2 mm margin.
2. Most of the error is fit error. R's train fit is 68.88 mm against 79.06 mm on test (gap
   10.18 mm). More poses can at best close the gap. 68.88 mm of the 79 mm is present on images
   the model trained on.
3. The schedule has direct evidence on other models: the VAE reads 79.40 mm after 10 epochs and
   64.8 mm after 60 epochs; the plain AE with head L2 reads 64.7 mm at 60 epochs.

The "More poses" row is not cancelled. It comes back in the decision table below (see the lead
note under the row that fired).

## What ran

- **S30**: `configs/smpl_proc_v3/ae_l128_direct_e30.yaml`. Arm D recipe exactly as 026's R (plain
  AE, 128-d latent, pose weight 10,000, final weights, seed 0, all 6,400 train poses, head
  256 x 256). Only `run_name` and `epochs` differ: 30 epochs, 24,000 steps, cosine learning rate
  from 1e-3 to 0 over the 30 epochs.
- **Analysis** (no training): `strike-a-pose-eval pose-errors` on R's checkpoint (026, 10
  epochs) and on S30's checkpoint, test and train splits. It breaks the head error down by view,
  by joint, with a left-right mirror-tolerant error, a label-swap-tolerant error, and a
  camera-frame axis decomposition (how much error lies along the line of sight).

## Main table (head error, mm; lower is better)

| Arm | Train poses | Epochs | Steps | Test head | Val head | Train fit | Gap g (test - train fit) | Final train_pose | Delta vs D mean |
|---|---|---|---|---|---|---|---|---|---|
| D seed 0 (025 record) | 6,400 | 10 | 8,000 | 79.06 | 81.55 | n/a | n/a | 0.1097 | n/a |
| D seed 1 (025 record) | 6,400 | 10 | 8,000 | 79.55 | 81.67 | n/a | n/a | 0.1101 | n/a |
| D seed 2 (025 record) | 6,400 | 10 | 8,000 | 78.28 | 80.37 | n/a | n/a | 0.1078 | n/a |
| **D mean (ref)** | 6,400 | 10 | 8,000 | **78.96** | 81.20 | n/a | n/a | 0.1092 | 0.00 |
| R (026 rerun, seed 0) | 6,400 | 10 | 8,000 | 79.06 | 81.55 | 68.88 | 10.18 | 0.1097 | +0.10 |
| **S30 (this slice, seed 0)** | 6,400 | 30 | 24,000 | **65.66** | 67.89 | 43.82 | 21.84 | 0.0415 | **-13.31** |

Delta vs D mean is the arm's test head minus 78.9645 mm. Against R alone S30 is -13.40 mm.
Train fit is the head error on the arm's own 51,200 training images (the 025 runs did not record
it). This table compares a 30-epoch run with 10-epoch runs on purpose (rule S, horizon
comparison). S30 is not a row of the 10-epoch ledger table and no other model is compared with
it.

## Ambiguity table (mm unless marked)

Plain is the usual root-relative MPJPE. Mirror-tolerant takes, per sample, the smaller of the
error against the true pose and against its left-right mirrored twin. Mirror gain = plain minus
mirror-tolerant. Swap gain is the same for a pure label swap (descriptive; not expected for this
target). Depth excess X is the error's gain from fixing the camera depth axis minus the mean
gain from fixing either image axis.

| Quantity | R test | R train | S30 test | S30 train |
|---|---|---|---|---|
| Samples | 6,400 | 51,200 | 6,400 | 51,200 |
| Plain | 79.0611 | 68.8784 | 65.6568 | 43.8194 |
| Mirror-tolerant | 78.959 | 68.8617 | 65.6189 | 43.8167 |
| Mirror gain | 0.102 | 0.017 | 0.038 | 0.003 |
| Flip fraction | 0.61 % | 0.33 % | 0.30 % | 0.09 % |
| Swap gain | 0.0009 | 0.000 | 0.000 | 0.000 |
| View spread (max - min over 8 views) | 8.456 | 5.809 | 6.906 | 3.402 |
| Worst view (plain) | Left_270 (83.22) | Right_90 (72.38) | Left_270 (68.91) | Right_90 (45.54) |
| Best view (plain) | Back_180 (74.77) | BackLeft_225 (66.57) | Back_180 (62.00) | BackLeft_225 (42.14) |
| Axis views minus diagonal views | 1.82 | 2.28 | 1.90 | 1.70 |
| Mirror gain, axis views / diagonal views | 0.115 / 0.089 | 0.029 / 0.004 | 0.037 / 0.038 | 0.005 / 0.0005 |
| Depth excess X | 10.685 | 9.402 | 9.662 | 4.769 |
| Oracle gain, depth axis | 24.52 | 21.43 | 20.96 | 12.78 |
| Oracle gain, image x | 13.81 | 12.15 | 11.55 | 8.28 |
| Oracle gain, image y | 13.86 | 11.91 | 11.05 | 7.74 |
| RMS error, depth axis | 85.18 | 74.28 | 74.90 | 45.90 |
| RMS error, image x | 63.00 | 53.54 | 53.82 | 34.47 |
| RMS error, image y | 65.54 | 54.24 | 55.76 | 33.72 |
| A2 noise bound (2.85 x largest view sd / sqrt of view samples) | 4.03 | 1.02 | 3.79 | 0.59 |

Model-free reference numbers (depend on the data only): mirror distance 319.86 mm on test and
330.27 mm on train (how far a pose is from its own mirror twin); mirror midpoint error 159.93 mm
on test and 165.13 mm on train (the error of a head that averages a pose and its twin). The
heads' plain errors sit far below the midpoint error, so they do not behave like that average.

Verdict labels from the module: R test A0 REPRODUCED, A1 MIRROR_MINOR, A2 VIEW_DEPENDENT,
A3 DEPTH_MATERIAL. S30 test A0 REPRODUCED, A1 MIRROR_MINOR, A2 UNCLEAR, A3 DEPTH_MATERIAL
(descriptive; the rules apply to R's test analysis). The results script recomputed A1 to A3
from the stored values and printed no disagreement.

## Per-view table (R test, 800 samples per view)

| View (yaw) | Plain | Sample sd | Mirror gain | Flip fraction | Depth excess | RMS depth axis |
|---|---|---|---|---|---|---|
| Front_0 (0) | 79.43 | 39.95 | 0.070 | 0.38 % | 19.61 | 96.47 |
| FrontRight_45 (45) | 79.27 | 38.10 | 0.089 | 0.63 % | 10.95 | 85.62 |
| Right_90 (90) | 82.45 | 36.07 | 0.184 | 1.25 % | 4.45 | 79.52 |
| BackRight_135 (135) | 77.41 | 35.79 | 0.018 | 0.50 % | 9.42 | 82.97 |
| Back_180 (180) | 74.77 | 36.93 | 0.016 | 0.13 % | 16.97 | 89.55 |
| BackLeft_225 (225) | 76.16 | 37.49 | 0.161 | 0.13 % | 10.21 | 81.77 |
| Left_270 (270) | 83.22 | 34.83 | 0.191 | 1.50 % | 3.61 | 78.15 |
| FrontLeft_315 (315) | 79.76 | 38.23 | 0.087 | 0.38 % | 10.26 | 85.93 |

Reading (descriptive). The two worst views are Left_270 and Right_90 (yaw 270 and 90), the best
is Back_180. Axis views (yaw a multiple of 90) average 1.82 mm worse than diagonal views. The
mirror account predicts worse axis views and a bigger mirror gain there; the worst two views do
fit that, but Back_180 is the best view, and the mirror gain is only 0.07 to 0.19 mm at every
view. The depth excess is largest at Front_0 and Back_180 (19.6 and 17.0 mm) and smallest at the
side views (4.5 and 3.6 mm). The mirror flip rate is highest at the side views (1.25 % and
1.50 %), still very low.

## Per-joint line (largest five joints, mm)

- R test: right_hand 199.99, left_hand 199.74, left_wrist 166.65, right_wrist 166.59,
  left_foot 148.06.
- R train: left_hand 178.41, right_hand 177.15, left_wrist 146.62, right_wrist 145.99,
  right_foot 129.05.
- S30 test: left_hand 171.89, right_hand 171.50, left_wrist 142.86, right_wrist 142.61,
  left_foot 115.92.
- S30 train: right_hand 114.53, left_hand 113.53, right_wrist 91.50, left_wrist 90.22,
  left_foot 77.66.

The hands and wrists carry the most error in every analysis, then a foot. The pelvis and the
other joints that sit at or near it carry little (pelvis, hips and spine1 are 0.0; spine2 17.2 mm
and spine3 22.7 mm in R test).

## D3: fit or generalisation (descriptive)

- Delta fit = S30 train fit minus R train fit = 43.8194 - 68.8784 = -25.06 mm.
- g(R) = 79.0611 - 68.8784 = 10.18 mm. g(S30) = 65.6568 - 43.8194 = 21.84 mm.
  dg = +11.65 mm, at or above M = 4.2 mm.
- Reading fixed in the spec for dg at or above M: "gain is fit; the gap widened: S30 fits its
  own images better than new ones, so data (026's lever) matters more at the longer horizon".
  Of the 13.40 mm test gain over R, the fit gained 25.06 mm, so the longer schedule fits its own
  images about twice as fast as it improves on new images. Single-seed pair (train fit exists
  only for R).

## D4: ambiguity on R's train analysis and on S30 (descriptive)

- R train (68.88 mm train fit): mirror gain 0.017 mm, flip fraction 0.33 %, view spread
  5.81 mm, depth excess 9.40 mm. The train fit is not mirror error. The depth excess is about
  as large as on test (9.40 against 10.69 mm).
- S30 test: mirror gain 0.038 mm (R test 0.102), view spread 6.91 mm (R 8.46, label UNCLEAR),
  depth excess 9.66 mm (R 10.69). With 13.4 mm less total error, the depth excess barely moved
  on test. The depth oracle gain fell from 24.52 to 20.96 mm.
- S30 train: mirror gain 0.003 mm, spread 3.40 mm, depth excess 4.77 mm (R train 9.40). On the
  training images the depth excess halved with the longer schedule; on test it did not.
- Mirror gain at the axis views against the diagonal views: R test 0.115 / 0.089, S30 test
  0.037 / 0.038. No axis-view excess in the gain at all.
- Label-swap gain is 0.0009 mm or less in every analysis, as the spec expected for a
  body-frame target.
- Model-free: the mirror twin of a pose is 320 to 330 mm away; the heads never come near that
  scale of confusion (0.1 to 0.6 % of samples flip to the twin).

## Decision-table row that fires

Copied from the spec (`specs/028-schedule-ambiguity/spec.md`):

| S | AMB | D3 | Next slice |
|---|---|---|---|
| HORIZON_HELPS | YES | any | **Long schedule plus an honest metric**: carry the 30-epoch horizon to the VAE control (seed 0, ≈ 2.8 h) and report the mirror-tolerant error and depth excess next to plain MPJPE in every pose result from then on; the ambiguous share is a floor no schedule removes. |

Here: S = HORIZON_HELPS, AMB = YES (depth metric only), D3 = gap widened.

**Lead note.** Three points bear on how to read this row:

1. The row fires only through the uncalibrated depth metric (A3). A1, the mirror test, is MINOR.
2. The mirror gain is about 0.1 mm, so a mirror-tolerant metric would change reported numbers by
   about 0.1 mm.
3. The gap widened by 11.65 mm, which is the trigger of the neighbouring row (HORIZON_HELPS with
   AMB NO or UNCLEAR and the gap widened: more poses at the long horizon).

The lead puts the choice between these to the operator. Nothing is decided here.

## What the outcome implies for suspects 3 to 5 (copied from the spec)

- HORIZON_HELPS: part of the 79 mm is the short schedule (suspect 4), for arm D itself, not only
  for the 60-epoch models of other slices. Whether the gain is fit or generalisation is D3.
- AMB YES: a measurable share of the error is the image's own ambiguity (mirror twin or depth);
  no model change at this input removes it. The A1 / A3 numbers bound that share for this
  checkpoint.
- A2 VIEW_DEPENDENT with the worst views at yaw 0 / 90 / 180 / 270: fits the mirror account;
  with the worst views on the diagonals: does not. (Here the two worst views are yaw 90 and 270;
  see the per-view reading above for why the mirror account is weakly supported.)

Plain reading for this slice: the schedule (suspect 4) explains a large part of the error. The
ambiguity (suspect 5) part is measured only along the camera depth axis, by a new metric, and
not as a mirror confusion. Suspect 3 (bottleneck, capacity) is not tested here.

## Expectation vs outcome

Expected before the run (designer, not a rule): S30 test about 69 to 73 mm, train fit about 52
to 60 mm, gap about 12 to 18 mm, mirror gain small (0.5 to 3 mm), flip fraction 3 % or less,
view spread 5 to 12 mm, depth excess 8 to 20 mm and DEPTH_MATERIAL, likely row HELPS with
AMB YES.

- S30 test 65.66 mm: better than expected.
- Train fit 43.82 mm: lower than expected.
- Gap 21.84 mm: above the expected 12 to 18 mm (dg +11.65 mm, well above M).
- Mirror gain small, as expected; at 0.10 mm (R test) it is below the expected 0.5 to 3 mm
  band. Flip fraction 0.61 %: inside the band.
- View spread 8.46 mm (R test): inside the band.
- Depth excess 10.69 mm and DEPTH_MATERIAL: as expected.
- Row: HELPS with AMB YES, as expected.

## Checks

- S30 `metrics.json`: `selection.weights` final at epoch 30; `training.steps` 24,000;
  `training.train_poses` 6,400 and `train_samples` 51,200; `pose_head.hidden` [256, 256]
  (117,320 parameters); `train_fit.samples` 51,200. Best validation epoch was 26 (information
  only; the config selects final weights).
- S30 `history.csv`: last `lr` 4.3e-12; first 10 rows' `lr` differ from R's (different cosine
  horizon: expected, for example epoch 1 is 9.97e-4 against 9.76e-4).
- S30 `run_info.json`: git 8dc891e, not dirty. R's analysis source run: git d16a744.
- Both `pose_errors.json`: `complete` true; source epoch = the run's last epoch (R 10, S30 30);
  `by_view` has 8 views with 800 test samples and 6,400 train samples each;
  `definitions.mirror_perm` equals the spec's permutation.
- Both analysis runs: git 8dc891e, not dirty; dataset manifest hash matches the training run.
- A0 exact on all four (run, split) pairs; no disagreement line from the results script.
- No `STALE`, `QUEUE_INCOMPLETE` or `MEMORY_STOP` line in `data/sched028_queue.log`.
- Tests at head (run once, nothing else running): 775 passed.

## Run log

| Run | Mean epoch_s | Train wall | Run wall | Peak RSS |
|---|---|---|---|---|
| S30 (30 epochs) | 375.7 s | 11,273.5 s | 11,652.2 s | 6,054.8 MB |
| Analysis on R (test + train) | n/a | n/a | 190.6 s | about 3.47 GB (3,467.7 MB) |
| Analysis on S30 (test + train) | n/a | n/a | 138.6 s | about 3.47 GB (3,474.9 MB) |

- Two tracked tasks. Task 1 analysed R (11:21 UTC), started S30 (11:24 UTC) and hit its 2 hour
  cap at epoch 18 of 30. Task 2 resumed S30 from epoch 18 (13:21 UTC), finished training,
  analysed S30 and reached `QUEUE_DONE` at 14:46 UTC. The resume worked as the spec expected.
- R was not retrained: its checkpoint was present, so the R identity rule did not apply and
  R-based verdicts carry no "provisional" label.
- Each launch logged the loader's `SplitCommitWarning` (the split file was made from a dataset
  generated by a different code commit; the manifest content is identical, so the split is
  used, as the warning says). The numbers reproduce the record exactly.
- S30 epoch times ranged from about 320 s to 440 s. Nothing else ran during the queue.

## Limits (spec)

- One seed (0) for S30; a single-seed difference near M can be seed noise (U = 2.09 mm).
- S against the 10-epoch record is a horizon comparison: the learning-rate horizon, the number
  of steps and the number of passes over the data change together; the slice cannot say which
  of them matters.
- dS uses the 3-seed 10-epoch mean; train fit and gap exist only for R (seed 0), so D3 is a
  single-seed pair.
- The ambiguity rules rest on one 10-epoch checkpoint (R, seed 0) of arm D (pose-only), not the
  VAE the project keeps; S30's analysis is descriptive.
- The images are flat-shaded grey bodies, not binary silhouettes: occlusion and shading break the
  exact symmetries, so the mirror and depth twins are near-ambiguities.
- The mirror map uses world x as the lateral axis, valid only because procedural poses keep the
  root orientation at zero; the neutral joint template is asymmetric by 5.4 mm on average at
  rest (13.6 mm at most) and the procedural angle ranges are not exactly mirror-symmetric, so the
  mirror twin is a near-twin.
- The tolerant minimum credits committed flips only. A head trained with a squared loss tends to
  average two near-twins; that shows as higher error in the views where twins exist (A2), not as
  a tolerant gain. The midpoint error (model-free) gives the size of that case.
- Axis-oracle errors are counterfactual ("this axis perfect, nothing else changed"), not errors
  any model achieves.
- A2's cut points rest on an assumed per-sample sd; the noise bound above checks it (the largest
  view sd in R test is 39.95 mm, above the assumed 30 mm, and the bound 4.03 mm is still below
  M).
- A3 is a new metric with no record to calibrate it.
- Synthetic data only (`smpl_proc_v3`, mean body shape, 8 ring cameras at height 0, no jitter).

## ELI5

We asked two questions about why the model reads body poses with about 79 mm of error. First:
is it just trained for too short a time? We trained the same model three times longer, and its
error on new pictures fell to about 66 mm, so yes, a lot of the error was simply too little
training. Second: are some pictures truly ambiguous, so that no model could tell the pose
apart? We checked whether the model confuses a body with its left-right mirror image, and it
almost never does, so that is not the problem. We also checked which direction the mistakes
point, and they lean toward the camera's line of sight (how near or far a limb is), which is
hard to see in a flat picture. That last test is brand new and untested against anything, so we
treat it with care. Finally, the longer training fit the pictures it practised on much better
than it improved on new pictures, so the gap between the two grew. That points toward giving
the model more different poses as the next step, and the choice between that and the planned
next step is left to the operator.
