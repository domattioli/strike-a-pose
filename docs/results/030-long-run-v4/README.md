# 030 long run on more poses: does the horizon still pay once the data is doubled?

Verdicts (rules C0, R0, X0, H, G, D1 to D5, fixed 2026-12-20 before any result):

- **C0 COMMON, SUPERSET yes.** Rerun on the data in hand with the 029 functions: v3's val and test
  samples are in v4 with equal labels, image and mask files (SHA-256 recomputed for val and test);
  v3's 51,200 train samples are all present and equal (by `labels_sha256` and the checksum
  entries). Split: `base_poses_kept` true, `new_contiguous` true, 6,400 new poses 8000 to 14399.
- **R0 REPRODUCED, exact.** P24's checkpoint re-scored in this environment: test 58.1753 mm and
  val 59.9739 mm equal the 029 record, A0 REPRODUCED, `a0_exact` true on both splits. No
  "provisional (environment differs)" label applies.
- **X0 REPRODUCED, exact, on every run with a recorded value.** P48 on its own test 53.1495 and
  train 38.511 equal its record; P48 on v3 test 53.1495 and val 54.646 equal its record (`same
  poses` true for both). P48 on v3 train (38.5403) has no recorded value (different set, `same
  poses` false). No "provisional (cross-scoring differs)" label applies.
- **H: HORIZON_HELPS.** P48 (arm D recipe, 12,800 train poses, 30 epochs = 48,000 steps, seed 0)
  reads **53.1495 mm** on test. dH = 53.1495 - 58.1753 = **-5.0258 mm**, at or below -M (-4.2 mm).
- **G: GAP_WIDENS.** g(P48) = 53.1495 - 38.5110 = **14.6385 mm** against g(P24) = 9.1836 mm.
  dg = **+5.4549 mm**, at or above +M (+4.2 mm): the gap reopens.

Decision row: **HORIZON_HELPS + GAP_WIDENS: more poses again, after a loader change.** The lead
puts it to the operator; nothing is decided here.

Spec: `specs/030-long-run-v4/spec.md`. Plan and tasks in the same folder. Records in this folder:
the superset check (`superset_check.json`), the P48 training run, and three analysis runs (P24
re-score R0, P48 on its own splits, P48 on v3's splits). No `.pt` files and no checkpoints.

## What ran

- **Arm P48**: `configs/smpl_proc_v4/ae_l128_direct_p48.yaml`. P24's config with `run_name` and
  `epochs: 30` only. Arm D recipe (plain AE, 128-d latent, pose weight 10,000, final weights,
  seed 0, head 256 x 256) on `smpl_proc_v4`: 12,800 train poses (102,400 images), 30 epochs of
  1,600 steps = 48,000 optimizer steps, cosine learning rate 1e-3 to 0 over the 48,000 steps.
  Same dataset, split (`splits/smpl_proc_v4.json`), model, initialisation and test images as P24.
- **Checks before training**: C0 (superset check on the data in hand) and R0 (P24's checkpoint
  re-scored on test and val).
- **Analyses** (no training, `strike-a-pose-eval pose-errors`): P48 on its own test and train
  splits; P48 on v3's test, val and train splits (cross-dataset scoring with identical
  rendering).
- No change under `src/strike_a_pose/train/`, `uv.lock` or `pyproject.toml` (identical to
  `d16a744`; `git diff --quiet d16a744 HEAD -- ...` exit 0 at the time of writing).

## Main table (head error, mm; lower is better)

| Arm | Dataset | Train poses | Epochs | Steps | Passes per pose | Test head | Val head | Train fit | Gap g (test - train fit) | Final train_pose | dH vs P24 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S30 (028, seed 0) | v3 | 6,400 | 30 | 24,000 | 30 | 65.66 | 67.89 | 43.82 | 21.84 | 0.0415 | n/a |
| P24 (029, seed 0) | v4 | 12,800 | 15 | 24,000 | 15 | 58.18 | 59.97 | 48.99 | 9.18 | 0.0582 | 0.00 |
| **P48 (this slice, seed 0)** | v4 | 12,800 | 30 | 48,000 | 30 | **53.15** | 54.65 | 38.51 | 14.64 | 0.0329 | **-5.03** |

Train fit is the head error on the arm's own training images (S30 51,200; P24 and P48 102,400).
dH is the test head minus 58.1753 mm. P48 is a 48,000-step run: it enters the ledger's long
horizon arm D group beside S30 and P24 and is never compared with a 10-epoch (8,000-step)
number. Val head: P48 54.6460 mm, P24 59.9739 mm (-5.33 mm). The H comparison changes the step
count, the cosine horizon and the passes per pose together (30 against 15); the slice cannot
say which of them matters.

## D1: against S30 (descriptive)

Label: 30 passes per pose each; twice the poses and twice the steps.

| P48 minus S30 | mm |
|---|---|
| Test | -12.51 |
| Val | -13.25 |
| Train fit | -5.31 |
| Gap | -7.20 |

Both models saw each of their training poses 30 times. P48 reads 12.51 mm lower on test and also
fits its own (larger) training set 5.31 mm tighter, at twice the compute. Two levers differ
(poses and steps), so this is descriptive only.

## D2: fit on v3's train images (descriptive)

| Model | Fit on v3's 51,200 train images (mm) | Passes per pose |
|---|---|---|
| P48 | 38.5403 | 30 |
| S30 | 43.8194 | 30 |
| P24 | 49.0159 | 15 |

P48's fit on the new poses' 51,200 images (from `n_all * e_all - n_v3 * e_v3`) is 38.4817 mm, so
it fits old and new poses about equally (38.54 and 38.48 mm). P48 fits S30's own poses 5.28 mm
tighter than S30 did with the same number of passes per pose.

## D3: where the error moved (descriptive)

P48 against P24 (the 029 analysis, `docs/results/029-more-poses/pose-errors-p24-20261220T191317Z/`).
Test: 6,400 samples each. Train: each against its own 102,400 training images.

| Quantity | P48 test | P24 test | P48 train | P24 train |
|---|---|---|---|---|
| Plain | 53.1495 | 58.1753 | 38.5110 | 48.9917 |
| Mirror gain | 0.0119 | 0.0131 | 0.0013 | 0.0035 |
| Flip fraction | 0.16 % | 0.16 % | 0.05 % | 0.10 % |
| View spread (max - min over 8 views) | 6.408 | 5.934 | 2.513 | 4.021 |
| Worst view | Right_90 | Right_90 | Right_90 | Right_90 |
| Best view | Back_180 | Back_180 | BackLeft_225 | BackLeft_225 |
| Axis views minus diagonal views | 1.682 | 1.714 | 1.418 | 1.873 |
| Depth excess X (A3 is a new, uncalibrated metric) | 8.243 | 8.989 | 4.233 | 7.242 |
| Oracle gain, depth axis | 17.259 | 18.850 | 11.263 | 15.640 |
| Oracle gain, image x | 9.047 | 9.857 | 7.156 | 8.611 |
| Oracle gain, image y | 8.987 | 9.866 | 6.905 | 8.185 |
| RMS error, depth axis | 63.48 | 67.50 | 40.91 | 55.40 |
| RMS error, image x | 43.37 | 46.22 | 30.47 | 38.08 |
| RMS error, image y | 45.92 | 49.37 | 30.60 | 38.23 |

Five largest joints (mm):

- P48 test: left_hand 141.86, right_hand 141.41, left_wrist 117.02, right_wrist 116.51,
  right_foot 94.49. P24 test (029): left_hand 153.46, right_hand 152.95, left_wrist 126.16,
  right_wrist 125.33, right_foot 104.97.
- P48 train: right_hand 100.90, left_hand 100.13, right_wrist 80.82, left_wrist 80.11,
  right_foot 69.09. P24 train (029): right_hand 131.19, left_hand 130.96, right_wrist 106.34,
  left_wrist 105.98, right_foot 87.29.

Per-joint change, P48 minus P24, on test: hands -11.60 (left) and -11.54 (right), wrists -9.15
and -8.82, ankles -8.52 and -11.94, feet -10.40 and -10.49, knees -4.56 and -8.63, elbows -6.00
and -6.75, head -1.66. Pelvis, hips and spine1 stay 0.0. On train every joint falls more: hands
-30.83 and -30.29, wrists -25.87 and -25.53, ankles -13.60 and -18.37, feet -17.07 and -18.20,
elbows -12.71 and -12.03.

Reading (descriptive):

- Hands and wrists are still the largest joints in every analysis. On test the whole gain is
  spread over the limbs; hands and feet gain most (about 10 to 12 mm each), the trunk and head
  less (about 1 to 2 mm).
- The mirror gain is 0.012 mm on test (P24 0.013 mm): mirror confusion is not part of the
  problem at 48,000 steps either. Flip fraction is 0.16 % on test, the same as P24.
- Test depth excess fell from 8.99 to 8.24 mm and the depth RMS from 67.50 to 63.48 mm; the
  image-axis RMS fell by 2.85 mm (x) and 3.45 mm (y). On train the fall is larger (depth excess
  7.24 to 4.23 mm, depth RMS 55.40 to 40.91 mm): the model fits its own images much more
  tightly, which is the reopened gap seen from the axis side. A3 is a new, uncalibrated metric.
- Test view spread rose slightly (5.93 to 6.41 mm); the worst test view is Right_90 and the best
  Back_180 for both. On train the spread fell from 4.02 to 2.51 mm.
- Module labels for P48 (descriptive only): A0 REPRODUCED, A1 MIRROR_MINOR, A2 UNCLEAR, A3
  DEPTH_MATERIAL (A3 is a new, uncalibrated metric).

## D4 (descriptive)

- Val head: P48 54.6460 mm, P24 59.9739 mm (-5.33 mm).
- Final `train_pose`: P48 0.0329, P24 0.0582. P48 ends lower: it fits its training set more
  tightly, as the train-fit rows say.
- `train_pose` at equal steps (P48 epoch 2k against P24 epoch k): P48 is lower at every one of
  the 15 points, for example 0.2732 against 0.5603 (epoch 2 against 1), 0.0751 against 0.1196
  (epoch 12 against 6), 0.0329 against 0.0582 (epoch 30 against 15). The learning rate differs
  at every step (the P48 cosine is twice as long), so the curves are not a controlled
  comparison.

## D5: 2 x 2 summary (descriptive; test head / train fit / gap, mm)

| Distinct train poses | 24,000 steps | 48,000 steps |
|---|---|---|
| 6,400 | S30: 65.66 / 43.82 / 21.84 (30 epochs) | **not run** (60 epochs on v3) |
| 12,800 | P24: 58.18 / 48.99 / 9.18 (15 epochs) | P48: 53.15 / 38.51 / 14.64 (30 epochs) |

The cell with 6,400 poses at 48,000 steps does not exist for arm D and was not run, so the
table cannot separate "more steps" from "more poses at more steps": it shows the two measured
moves (more poses at 24,000 steps; more steps at 12,800 poses) and nothing about their
interaction.

## Decision-table row that fires

Copied from the spec (`specs/030-long-run-v4/spec.md`):

| H | G | Next slice |
|---|---|---|
| HORIZON_HELPS | GAP_WIDENS | **More poses again, after a loader change**: the gap reopens at 30 passes per pose, so variety stays the binding lever. A v5 superset (25,600 train poses) needs 10.1 GB of train images held in memory, beyond this machine's safe range: first a loader slice (images read per batch from disk, P24's record reproduced exactly), then v5 at the long horizon. |

Here: H = HORIZON_HELPS, G = GAP_WIDENS, no label (C0 COMMON, R0 REPRODUCED, X0 REPRODUCED). The
row is a proposal; the lead puts it to the operator. Nothing is decided here.

## What the outcome implies (copied from the spec)

HORIZON_HELPS: on doubled data the longer schedule still pays; the 24,000-step horizon was not
enough for 12,800 poses. With GAP_WIDENS the model again fits its own images faster than it
improves on new ones (as on v3 in 028), so more data is worth more than more steps. D1 says
whether 30 passes over twice the poses beats 30 passes over v3's poses, at twice the compute
(it does: -12.51 mm on test). D2 says whether P48 fits S30's own poses as tightly as S30 did with
the same passes (it fits them 5.28 mm tighter).

## Expectation vs outcome

Expected before the run (designer, not a rule): P48 test about 51 to 55 mm (dH about -3 to -7
mm), train fit about 37 to 43 mm, gap about 12 to 17 mm (dg about +3 to +8 mm), D1 about -10 to
-14 mm on test, D2 about 38 to 44 mm, hands and wrists still the largest joints, mirror gain
about 0.01 mm, C0 COMMON, R0 and X0 REPRODUCED exact, likely row HORIZON_HELPS with GAP_WIDENS.

- P48 test 53.15 mm and dH -5.03 mm: inside the band.
- Train fit 38.51 mm: inside the band, near its low end. Gap 14.64 mm and dg +5.45 mm: inside the
  band.
- D1 test -12.51 mm: inside the band. D2 38.54 mm: inside the band; the expectation said "close
  to S30's 43.82", but P48 fits S30's poses 5.28 mm tighter than S30 did.
- Hands and wrists largest; mirror gain 0.012 mm: as expected.
- C0 COMMON, R0 REPRODUCED exact, X0 REPRODUCED exact: as expected.
- Row: HORIZON_HELPS with GAP_WIDENS, as expected.

## Checks

- P48 `metrics.json`: `selection.weights` final at epoch 30; `training.steps` 48,000,
  `train_poses` 12,800, `train_samples` 102,400, `train_fit.samples` 102,400, `dataset.name`
  smpl_proc_v4; `pose_head.hidden` [256, 256] (117,320 parameters). Best validation epoch was 27
  (not used: the config selects final weights).
- `dataset.split_file_sha256` in P48's `metrics.json` equals the SHA-256 of
  `splits/smpl_proc_v4.json` and P24's: f5a7ab6d...3253. The raw manifest SHA-256 (`ef5f74b8...c08d`)
  equals P24's.
- `history.csv`: 30 rows, last `lr` 1.07e-12.
- `run_info.json`: four sessions (start epochs 1, 10, 20, 30), every one with git commit
  `18b9eae` and dirty false.
- All three `pose_errors.json`: `complete` true; source epoch equals the run's last epoch (P24
  15, P48 30); `by_view` has 8 views in every split. The cross run's `same_poses` is true for
  test and val and false for train.
- `superset_check.json`: `new_poses` 6,400, `new_first` 8000, `new_last` 14399.
- The cross run logged the loader's `SplitCommitWarning` for the v3 split file (the manifest
  content is identical, so the split is used, as the warning says).
- No `STALE`, `QUEUE_INCOMPLETE` or `MEMORY_STOP` line in `data/longrun030_queue.log`; no `R0`
  stop.
- Tests at head (run once, nothing else running): 805 passed.

## Run log

| Run | Mean epoch_s | Train wall | Run wall | Peak RSS |
|---|---|---|---|---|
| P24 re-score R0 (test, val) | n/a | n/a | 44.3 s | 1,212.9 MB |
| P48 (30 epochs) | 697.75 s (602.2 to 800.6 s) | 20,935.3 s | 21,796.1 s (6.05 h) | 7,593.2 MB |
| P48 own analysis (test, train) | n/a | n/a | 213.8 s | 6,181.3 MB |
| P48 on v3 (test, val, train) | n/a | n/a | 176.1 s | 3,595.5 MB |

- P48's peak RSS of 7,593.2 MB (P24 7,436.6 MB) is below the queue's 9,728 MB guard (the line
  `peak_rss_mb ... 7593.2 (need 9728)` is in the log).
- Four tracked tasks, each ended at its 2 h cap except the last. Task 1 (20:00 UTC) ran C0, R0 and
  epochs 1 to 9. Task 2 (22:00) resumed at epoch 10, task 3 (00:00) at epoch 20, task 4 (02:01) at
  epoch 30; task 4 scored the final weights, ran both analyses and reached `QUEUE_DONE` at 02:22
  UTC. The log shows three `resume` lines, each after an `R0 REPRODUCED exact` line. No fifth
  task was needed. Nothing else ran during the queue.

## Limits (spec)

- One seed (0) for P48 and P24; U = 2.09 mm is the 10-epoch control's seed range, never measured
  at 24,000 or 48,000 steps. dH (-5.03 mm) exceeds M = 4.2 mm by 0.83 mm and U by 2.94 mm, but a
  single-seed pair carries that caveat.
- H is a horizon comparison: steps, cosine horizon and passes per pose change together; the
  slice cannot say which of them matters.
- D1 (against S30) changes poses and steps at once; descriptive only.
- The 2 x 2 table has one empty cell (6,400 poses at 48,000 steps), not run.
- One draw of new poses (029's poses 8000 to 14399 of seed 0).
- Arm D (pose-only, weight 10,000), not the VAE the project keeps.
- Synthetic data only (mean body shape, 8 ring cameras at height 0, no jitter); test set 800
  poses x 8 views, the same as every 025 to 029 number.
- The pose-errors depth excess (A3) stays uncalibrated: it is a new, uncalibrated metric, and D3
  is descriptive.

## ELI5

Last time, giving the model twice as many different body poses made it clearly better on new
pictures, and the gap between its practice pictures and new pictures shrank. This time we kept
that bigger set and trained twice as long. The model got better again on new pictures: its error
fell from about 58 mm to about 53 mm, a bit more than the size we count as a real change. It
also got much better on its practice pictures (from about 49 mm to about 39 mm), faster than it
improved on new ones, so the gap between the two grew back from about 9 mm to about 15 mm. In
plain words: practising longer helps, but the model starts to memorise its practice poses again,
as it did before we gave it more poses. We still see the biggest mistakes on the hands and wrists,
and it still does not mix up left and right. We checked that the test pictures are the same ones
as before and that the old model still scores exactly what it did, so the numbers can be
compared. This is one run per setting, so the size of the change is a good hint, not a proof.
The next step on the table is to get even more different poses, which first needs a change in
how the program loads pictures (the bigger set will not fit in this machine's memory), and the
choice is left to the operator.
