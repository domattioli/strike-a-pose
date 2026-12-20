# 029 more poses: does doubling the distinct training poses lower the 24,000-step error and close the gap?

Verdicts (rules C0, X0, V, G, D1 to D4, fixed 2026-12-20 before any result):

- **C0: COMMON.** The superset check found no manifest problem and no split problem. v4's val and
  test pose lists are v3's, v4's train poses are v3's 6,400 plus the 6,400 new poses 8000 to
  14399. All 12,800 test and val samples of v3 are in v4 with the same id, the same
  `labels_sha256` and image and mask files with equal SHA-256 (recomputed from the files).
  **SUPERSET: yes**: v3's 51,200 train samples are also all present and equal (compared by
  `labels_sha256` and the `checksums.json` entries, not by rehashing the files).
- **X0: REPRODUCED, exact, on every run.** Own runs: P24 test 58.1753 and train 48.9917 equal the
  recorded values. Cross runs: S30 on v4 test 65.6568 and val 67.8919 equal S30's record;
  P24 on v3 test 58.1753 and val 59.9739 equal P24's own record on the same poses. No label
  "provisional" applies. Regression check (lead ruling 9): the changed `pose-errors` rerun on S30
  with v3 gives test 65.6568 and train 43.8194, exact.
- **V: POSES_HELP.** P24 (arm D recipe, 12,800 train poses, 15 epochs, 24,000 steps) reads
  **58.1753 mm** on test. dV = 58.1753 - 65.6568 = **-7.48 mm**, against the 4.2 mm margin.
  Equal steps, equal learning rate at every step, equal initialisation; only the training images
  differ.
- **G: GAP_NARROWS.** g(P24) = 58.1753 - 48.9917 = **9.18 mm** against g(S30) = 21.84 mm.
  dg = **-12.65 mm** (at or below -4.2 mm).
- **D1 (descriptive):** P24 on the 51,200 images S30 trained on reads 49.0159 mm against S30's
  43.8194 mm: +5.20 mm, so "P24 fits S30's poses worse (it saw them half as often)". Its fit on
  the 51,200 new-pose images is 48.9675 mm.

Decision row: **POSES_HELP + GAP_NARROWS: long run on more poses (P48).** The lead puts it to the
operator; nothing is decided here.

Spec: `specs/029-more-poses/spec.md`. Plan and tasks in the same folder. Records in this folder:
the superset check (`superset_check.json`), the P24 training run, and four analysis runs. No `.pt`
files. The split file is `splits/smpl_proc_v4.json` (committed with these results).

## Why this slice, and not the row that fired in 028

The 028 decision table fired "Long schedule plus an honest metric": carry the 30-epoch horizon to
the VAE control and report the mirror-tolerant error and depth excess beside plain MPJPE. The
operator chose "More poses, long run" instead (question card, 2026-12-20). This is a deliberate
departure from a pre-registered table. The reasons recorded in the spec:

1. The "ambiguity yes" verdict of 028 rests on the uncalibrated depth metric (A3) alone. The
   mirror test (A1) was MIRROR_MINOR: mirror gain 0.102 mm on R test (0.038 mm on S30 test). A
   mirror-tolerant metric would change reported numbers by about 0.1 mm.
2. The trigger of the neighbouring row had fired: the gap widened by +11.65 mm in 028.
3. At 24,000 steps 21.84 mm of S30's 65.66 mm was the difference between its own images and new
   ones. Data is the lever slice 026 measured, and the 2.5 mm forecast for doubling (026 D1) was
   made at 8,000 steps, where the gap was half as large.
4. The VAE control at 30 epochs is postponed, not cancelled; it returns in the decision table.

**The operator's card said "30 epochs"; lead ruling 1 changed the arm to equal steps.** On v4 one
epoch is 1,600 steps, so 30 epochs would be 48,000 steps, twice S30's budget. 028 showed the
horizon alone is worth about 13.4 mm, so a 30-epoch run on v4 would change two levers at once.
P24 therefore runs 15 epochs, which is 24,000 steps, the same step count and learning-rate
schedule as S30. The 48,000-step run stays in the decision table (it is the row that fired). The
operator is told of this change with the verdict.

## What ran

- **Dataset `smpl_proc_v4`**: `smpl_proc_v3`'s generator config with 14,400 poses and seed 0.
  Poses 0 to 7999 are v3's poses (C0 confirmed byte equality of every test and val sample);
  poses 8000 to 14399 are new.
- **Split `splits/smpl_proc_v4.json`** (algorithm `superset-v1`): v3's 800 val and 800 test poses
  unchanged; train is v3's 6,400 train poses plus all 6,400 new poses: 12,800 train poses, 102,400
  images (val 800 poses / 6,400 images, test 800 / 6,400). P24's test set is exactly the one every
  earlier number used.
- **P24**: `configs/smpl_proc_v4/ae_l128_direct_p24.yaml`. Arm D recipe exactly as S30 (plain AE,
  128-d latent, pose weight 10,000, final weights, seed 0, head 256 x 256) on `smpl_proc_v4`. Only
  `run_name`, `dataset_dir`, `split_file` and `epochs` differ. 15 epochs of 1,600 steps =
  24,000 steps, cosine learning rate 1e-3 to 0.
- **Analyses** (no training, `strike-a-pose-eval pose-errors`): S30's checkpoint on v4 test and
  val; S30's checkpoint on v3 test and train (regression check); P24 on its own test and train;
  P24 on v3 test, val and train (cross-dataset scoring with identical rendering).
- No change under `src/strike_a_pose/train/`, `uv.lock` or `pyproject.toml` (identical to
  `d16a744`; `git diff --quiet d16a744 HEAD -- ...` exit 0 at the time of writing).

## Main table (head error, mm; lower is better)

| Arm | Dataset | Train poses | Epochs | Steps | Test head | Val head | Train fit | Gap g (test - train fit) | Final train_pose | dV vs S30 |
|---|---|---|---|---|---|---|---|---|---|---|
| S30 (028, seed 0) | v3 | 6,400 | 30 | 24,000 | 65.66 | 67.89 | 43.82 | 21.84 | 0.0415 | 0.00 |
| **P24 (this slice, seed 0)** | v4 | 12,800 | 15 | 24,000 | **58.18** | 59.97 | 48.99 | 9.18 | 0.0582 | **-7.48** |

Train fit is the head error on the arm's own training images (S30: 51,200; P24: 102,400). dV is
P24's test head minus 65.6568 mm. Both are 24,000-step runs, so P24 enters the ledger's 24,000-step
group beside S30 and never the 10-epoch table. Val head: P24 59.9739 mm, S30 67.8919 mm (-7.92 mm).

## D1: fit on the shared images (descriptive)

- P24 on v3's 51,200 train images (the images S30 trained on): 49.0159 mm. S30 on the same images:
  43.8194 mm. Delta = +5.20 mm, at or above M = 4.2 mm: **P24 fits S30's poses worse, because it
  saw them half as often** (15 passes against 30).
- P24 on the new poses' 51,200 images: 48.9675 mm, computed from `n_all * e_all - n_v3 * e_v3`.
  P24 fits old and new poses about equally (49.02 and 48.97 mm).
- So P24's train fit (48.99 mm) is worse than S30's (43.82 mm) while its test error is better by
  7.48 mm: the model traded fit for generalisation, and the trade paid.

## D2: against the 026 forecast (descriptive)

026 D1 forecast about -2.5 mm for doubling the poses at 8,000 steps. dV is -7.48 mm: **better than
the forecast** (about three times the gain). The forecast came from the 8,000-step regime where
the gap was only 10.18 mm; at 24,000 steps the gap was 21.84 mm, so more data has more to close.

## D3: where the error moved (descriptive)

Test (P24 against S30, 6,400 samples each) and train (each against its own training images).

| Quantity | P24 test | S30 test | P24 train | S30 train |
|---|---|---|---|---|
| Samples | 6,400 | 6,400 | 102,400 | 51,200 |
| Plain | 58.1753 | 65.6568 | 48.9917 | 43.8194 |
| Mirror gain | 0.0131 | 0.0379 | 0.0035 | 0.0027 |
| Flip fraction | 0.16 % | 0.30 % | 0.10 % | 0.09 % |
| View spread (max - min over 8 views) | 5.934 | 6.906 | 4.021 | 3.402 |
| Worst view | Right_90 | Left_270 | Right_90 | Right_90 |
| Best view | Back_180 | Back_180 | BackLeft_225 | BackLeft_225 |
| Axis views minus diagonal views | 1.714 | 1.903 | 1.873 | 1.702 |
| Depth excess X (A3 is a new, uncalibrated metric) | 8.989 | 9.662 | 7.242 | 4.769 |
| Oracle gain, depth axis | 18.850 | 20.964 | 15.640 | 12.779 |
| Oracle gain, image x | 9.857 | 11.553 | 8.611 | 8.278 |
| Oracle gain, image y | 9.866 | 11.051 | 8.185 | 7.741 |
| RMS error, depth axis | 67.50 | 74.90 | 55.40 | 45.90 |
| RMS error, image x | 46.22 | 53.82 | 38.08 | 34.47 |
| RMS error, image y | 49.37 | 55.76 | 38.23 | 33.72 |

Five largest joints (mm):

- P24 test: left_hand 153.46, right_hand 152.95, left_wrist 126.16, right_wrist 125.33,
  right_foot 104.97. S30 test (028): left_hand 171.89, right_hand 171.50, left_wrist 142.86,
  right_wrist 142.61, left_foot 115.92.
- P24 train: right_hand 131.19, left_hand 130.96, right_wrist 106.34, left_wrist 105.98,
  right_foot 87.29. S30 train (028): right_hand 114.53, left_hand 113.53, right_wrist 91.50,
  left_wrist 90.22, left_foot 77.66.

Per-joint change, P24 minus S30 on test: hands -18.43 (left) and -18.55 (right), wrists -16.70 and
-17.28, ankles -13.25 (left) and -9.89 (right), feet -13.51 and -9.59, elbows -11.90 and -11.08,
head -6.16, knees -3.46 and -1.84. Pelvis, hips and spine1 stay 0.0. On train the change has the
other sign: hands +17.43 and +16.66, wrists +15.76 and +14.84 (P24 fits its own images worse).

Reading (descriptive):

- Hands and wrists are still the largest joints in every analysis, and they carry the whole gain:
  the biggest test improvements are the hands (about 18.5 mm) and wrists (about 17 mm).
- The mirror gain is 0.013 mm on test (S30 0.038 mm): mirror confusion is not part of the
  problem, before or after more poses. Flip fraction 0.16 % (S30 0.30 %).
- The depth excess on test barely moved (8.99 against 9.66 mm), as it did between R and S30 on
  test. The depth RMS fell from 74.9 to 67.5 mm, and the image-axis RMS fell by 7.6 mm (x) and 6.4 mm (y). On
  train the depth excess is larger for P24 (7.24 against 4.77 mm) because P24 fits its images
  less tightly. A3 is a new, uncalibrated metric.
- View spread on test fell from 6.91 to 5.93 mm. The worst test view is Right_90 for P24 and
  Left_270 for S30; the best is Back_180 for both.
- Module labels for P24 (descriptive only): A0 REPRODUCED, A1 MIRROR_MINOR, A2 UNCLEAR, A3
  DEPTH_MATERIAL (A3 is a new, uncalibrated metric).

## D4 (descriptive)

- Val head: P24 59.9739 mm, S30 67.8919 mm (-7.92 mm).
- Final `train_pose`: P24 0.0582, S30 0.0415. P24 ends higher: it fits its training set less
  tightly, as the train-fit rows say.
- `train_pose` at equal steps (P24 epoch k against S30 epoch 2k): P24 is higher at every one of
  the 15 points, for example 0.5603 against 0.4748 (epoch 1 against 2), 0.1196 against 0.0993
  (epoch 6 against 12), 0.0582 against 0.0415 (epoch 15 against 30). The learning rate is equal
  at every matching step (the script's check printed true).

## Decision-table row that fires

Copied from the spec (`specs/029-more-poses/spec.md`):

| V | G | Next slice |
|---|---|---|
| POSES_HELP | GAP_NARROWS or GAP_SIMILAR | **Long run on more poses**: P48, arm D on v4 at 30 epochs = 48,000 steps (≈ 6.5 h, four chained tasks), against P24: does the horizon still pay once the data is doubled (the operator's original arm, now with the variety effect measured on its own)? |

Here: V = POSES_HELP, G = GAP_NARROWS, no label (C0 COMMON, X0 REPRODUCED). The lead puts the
choice to the operator. Nothing is decided here.

## What the outcome implies (copied from the spec)

- POSES_HELP: at the 24,000-step horizon, distinct training poses are a lever for the pose-only
  model beyond the 026 forecast; the gap S30 opened was partly lack of variety.
- GAP_NARROWS with POSES_HELP: the textbook data effect, more variety trades fit for
  generalisation and wins.
- D1 says whether P24 lost fit on S30's own poses (seen half as often) or kept it. It lost 5.20 mm.

## Expectation vs outcome

Expected before the run (designer, not a rule): P24 test about 59 to 63 mm (dV about -3 to -7
mm), train fit about 47 to 53 mm, gap about 9 to 14 mm, D1 about +2 to +6 mm, hands and wrists
still the largest joints, depth excess about as on S30, C0 COMMON, SUPERSET yes, X0 REPRODUCED
exact, likely row POSES_HELP with GAP_NARROWS.

- P24 test 58.18 mm: slightly better than the band (below 59 mm). dV -7.48 mm is just past the
  expected -3 to -7 mm.
- Train fit 48.99 mm: inside the band. Gap 9.18 mm: inside the band, near its low end.
- D1 +5.20 mm: inside the band.
- Hands and wrists largest, depth excess about as on S30 (8.99 against 9.66 mm): as expected.
- C0 COMMON, SUPERSET yes, X0 REPRODUCED exact: as expected.
- Row: POSES_HELP with GAP_NARROWS, as expected.

## Checks

- P24 `metrics.json`: `selection.weights` final at epoch 15; `training.steps` 24,000;
  `train_poses` 12,800 and `train_samples` 102,400; `pose_head.hidden` [256, 256] (117,320
  parameters); `train_fit.samples` 102,400; `dataset.name` smpl_proc_v4. Best validation epoch
  was 15.
- The SHA-256 of `splits/smpl_proc_v4.json` equals `dataset.split_file_sha256` in P24's
  `metrics.json` (script check printed true): f5a7ab6d...3253.
- P24 `history.csv`: 15 rows, last `lr` 4.28e-12. The learning rate at each epoch k equals S30's at
  epoch 2k (script check true), the same per-step schedule.
- P24 `run_info.json`: two sessions, both with git not dirty (first session at 0a81c83, the
  resume at adca4e0, which adds only the superset split file).
- All four `pose_errors.json`: `complete` true; source epoch equals the run's last epoch (S30
  30, P24 15); `by_view` has 8 views in every split. Cross runs' `same_poses`: true for test and
  val, false for train (P24 on v3 train is a different set from P24's own train).
- `superset_check.json`: `new_poses` 6,400, `new_first` 8000, `new_last` 14399.
- Each cross run logged the loader's `SplitCommitWarning` for the v3 split file (the manifest
  content is identical, so the split is used, as the warning says).
- No `QUEUE_INCOMPLETE` or `MEMORY_STOP` line in `data/poses029_queue.log`; one `STALE` line
  (see the run log).
- Tests at head (run once, nothing else running): 797 passed.

## Run log

| Run | Mean epoch_s | Train wall | Run wall | Peak RSS |
|---|---|---|---|---|
| Generation of v4 (14,400 poses) | n/a | n/a | 1,999 s (33.3 min) | not recorded |
| P24 (15 epochs) | 722.1 s | 10,833.1 s | 11,319.5 s | 7,436.6 MB |
| S30 on v4 (test, val) | n/a | n/a | 40.3 s | 1,262.7 MB |
| S30 on v3 regression (test, train) | n/a | n/a | 176.9 s | 3,470.8 MB |
| P24 own analysis (test, train) | n/a | n/a | 260.0 s | 6,170.1 MB |
| P24 on v3 (test, val, train) | n/a | n/a | 172.1 s | 3,600.7 MB |

- P24's peak RSS of 7,436.6 MB is below the spec's upper bound of 8.7 GB (8,700 MB) and well
  below the queue's 10,752 MB guard. The central estimate was about 6.6 to 7 GB; the peak came in
  a little above it. P24's own-train analysis peaked at 6,170.1 MB with 102,400 images held.
- Three tracked tasks. Task 1 (15:19 UTC) generated v4 (15:19 to 15:52), wrote the split
  (15:52), ran the superset check (C0 COMMON, 15:53), the S30 analyses (15:54 to 15:58), loaded
  P24 (157 s) and trained until its 2 h cap, after epoch 6 of 15 (the log resumes at epoch 7).
  Task 2 (17:19 UTC) resumed P24 (reload 147 s), finished epoch 15 and scoring (19:13) and ran
  the P24 own analysis; it hit its 2 h cap during the P24-on-v3 analysis. Task 3 (19:19 UTC)
  found the interrupted analysis directory without a `pose_errors.json`, logged
  `STALE runs/pose-errors-p24-on-v3-20261220T191744Z ... moved to runs/stale029/; starting
  fresh`, reran it and reached `QUEUE_DONE` at 19:22 UTC. The resume worked as the spec expected.
- P24 epoch times ranged from 656 s to 788 s; S30's
  mean epoch was 375.7 s for 800 steps. Nothing else ran during the queue.

## Limits (spec)

- One seed (0) for P24 and for S30; U = 2.09 mm is the 10-epoch control's seed range, never
  measured at 24,000 steps. The margin here (7.48 mm) is well above it, but a single-seed pair
  carries that caveat.
- One draw of new poses (the sampler's poses 8000 to 14399 of seed 0); which poses were added is
  not varied.
- Equal steps means each pose is seen half as often in P24 as in S30; the slice measures "twice
  the poses at the same compute", not "twice the poses at the same passes per pose".
- The pose standardisation is fitted on the arm's own train poses (part of "more data", as in
  026).
- The two gaps are measured on different training sets (51,200 and 102,400 images); D1 gives the
  same-images comparison.
- Arm D (pose-only, weight 10,000), not the VAE the project keeps.
- Synthetic data only (`smpl_proc_v3` / `v4`, mean body shape, 8 ring cameras at height 0, no
  jitter); test set 800 poses x 8 views, the same as every 025 to 028 number.
- The pose-errors depth excess (A3) stays uncalibrated; D3 is descriptive.

## ELI5

Last time we found that training the model three times longer made it much better on its practice
pictures but only somewhat better on new ones. So this time we gave it twice as many different
body poses to practise on, and kept the amount of training the same. The model got clearly better
on new pictures: its error fell from about 66 mm to about 58 mm. It also got slightly worse on its
old practice pictures, because it saw each of them only half as often. That is a good trade, since
the gap between practice and new pictures shrank from about 22 mm to about 9 mm. The model still
makes the biggest mistakes on the hands and wrists, and it still does not mix up left and right.
We also checked that the new set contains the old test pictures unchanged, so the two numbers can
fairly be compared. The next step on the table is to train the same model longer on the bigger
set, and the choice is left to the operator.
