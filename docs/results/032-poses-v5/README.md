# 032 more poses at the long horizon: does a second doubling of distinct poses still pay at 48,000 steps?

Verdicts (rules R0, C0, X0, V, G, D1 to D7, fixed 2026-12-21 before any result):

- **R0 REPRODUCED, exact.** P48's checkpoint re-scored in this environment before the v5
  generation: test 53.1495 mm and val 54.6460 mm equal the 030 record, A0 REPRODUCED, `a0_exact`
  true on both splits. The line `R0 REPRODUCED exact` is in the queue log at the start of every one
  of the four tasks. No "provisional (environment differs)" label applies.
- **C0 COMMON, SUPERSET yes.** v5's split has exactly v4's val and test pose lists; its train poses
  are v4's 12,800 plus the 12,800 new poses 14400 to 27199 (`base_poses_kept` true,
  `new_contiguous` true); no manifest problem and no split problem. All 6,400 test and 6,400 val
  samples of v4 are in v5 with equal id, labels hash, image and mask files (SHA-256 recomputed);
  v4's 102,400 train samples are all present and equal (by `labels_sha256` and the checksum
  entries). Because v4's val and test are v3's, COMMON means the test images of every 025 to 031
  number.
- **X0 REPRODUCED, exact, on every run with a recorded value.** `pose-errors-p48v5` test 48.7870
  and val 49.9115 equal the trainer's record; `pose-errors-p48v5-on-v4` test and val equal it too
  (`same_poses` true for both). The cross run's train split (42.5349 mm, P48's 102,400 images) has
  no recorded value (different set, `same_poses` false) and is not part of X0. No "provisional
  (cross-scoring differs)" label applies.
- **V: POSES_HELP.** P48v5 (arm D recipe, 25,600 train poses, 15 epochs = 48,000 steps, seed 0)
  reads **48.7870 mm** on test. dV = 48.7870 - 53.1495 = **-4.3625 mm**, at or below -M (-4.2 mm).
  **This clears the -4.2 mm bar by only 0.16 mm, on one seed, and the seed spread at the long
  horizon has never been measured** (U = 2.09 mm is the 10-epoch control's range). A second seed
  could land on either side of the bar; the verdict is what the pre-registered rule returns, not
  a margin shown to survive a seed change. A dV 0.17 mm smaller would have read UNCLEAR.
- **G: GAP_NARROWS.** g(P48v5) = 48.7870 - 42.3713 = **6.4157 mm** against g(P48) = 14.6385 mm.
  dg = **-8.2228 mm**, at or below -M (-4.2 mm) by 4.02 mm: this one is clear of its bar. Each gap
  is a model against its own training set (P48 102,400 images; P48v5 204,800).

Decision row: **POSES_HELP + GAP_NARROWS: variety still pays at the long horizon.** The lead puts
it to the operator; nothing is decided here.

Spec: `specs/032-poses-v5/spec.md`. Plan and tasks in the same folder. Records in this folder: the
superset check (`superset_check.json`), the P48v5 training run, and three analysis runs (P48
re-score R0, P48v5 on its own test and val, P48v5 on v4's test, val and train). No `.pt` files and
no pack file.

## What ran

- **Dataset `smpl_proc_v5`**: `smpl_proc_v4`'s generator config with `num_poses: 27200`, seed 0
  (`configs/smpl_proc_v5/generate.yaml`). Poses 0 to 14399 are v4's, 14400 to 27199 are new. 27,200
  poses x 8 views = 217,600 silhouettes. Raw manifest SHA-256 `d15aa88c...12e1`. Output
  `data/generated/smpl_proc_v5/` (never committed).
- **Split `splits/smpl_proc_v5.json`** (`superset-v1`, written by `strike-a-pose-data extend-split`
  on v4's split): train 25,600 poses (204,800 images), val 800 (6,400), test 800 (6,400); v4's val
  and test poses unchanged. SHA-256 `7ab6ec6d...1d1812`, equal to the one in P48v5's
  `metrics.json`. Committed between tasks 1 and 2 after C0 read COMMON.
- **Arm P48v5**: `configs/smpl_proc_v5/ae_l128_direct_p48v5.yaml`. P48's config with `run_name`,
  `dataset_dir`, `split_file`, `epochs: 15` and the appended `train_images: disk` only. Arm D
  recipe (plain AE, 128-d latent, pose weight 10,000, final weights, seed 0, head 256 x 256,
  `score_train_pose`) on `smpl_proc_v5`: 3,200 steps per epoch, 15 epochs = 48,000 optimizer steps,
  cosine learning rate 1e-3 to 0 over the 48,000 steps. Same recipe, seed, initialisation, step
  count, learning rate at every step and test and val images as P48; only the training images
  differ (twice the distinct poses, each pose seen 15 times instead of 30, pose standardisation
  fitted on 25,600 poses) and where they wait (disk instead of memory; 031 showed that does not
  matter for this recipe).
- **Checks before training**: R0 (P48's checkpoint re-scored, before the generation) and C0 (the
  029 superset check, v4 against v5).
- **Analyses** (no training, `strike-a-pose-eval pose-errors`): P48v5 on its own test and val; P48v5
  on v4's test, val and train splits (cross-dataset scoring; v4's train split is P48's own 102,400
  training images). No `pose-errors` run on v5's own train split (spec design decision 4, lead
  ruling 3); G uses the trainer's own train fit.
- No change under `src/`, `uv.lock` or `pyproject.toml`; `git diff --quiet 5020624 HEAD --
  src/strike_a_pose/train uv.lock pyproject.toml` exits 0 at the time of writing.

## Main table (head error, mm; lower is better)

| Arm | Dataset | Train poses | Epochs | Steps | Passes per pose | Test head | Val head | Train fit | Gap g (test - train fit) | Final train_pose | dV vs P48 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S30 (028, seed 0) | v3 | 6,400 | 30 | 24,000 | 30 | 65.66 | 67.89 | 43.82 | 21.84 | 0.0415 | n/a |
| P24 (029, seed 0) | v4 | 12,800 | 15 | 24,000 | 15 | 58.18 | 59.97 | 48.99 | 9.18 | 0.0582 | n/a |
| P48 (030, seed 0) | v4 | 12,800 | 30 | 48,000 | 30 | 53.15 | 54.65 | 38.51 | 14.64 | 0.0329 | 0.00 |
| **P48v5 (this slice, seed 0)** | v5 | 25,600 | 15 | 48,000 | 15 | **48.79** | 49.91 | 42.37 | 6.42 | 0.0447 | **-4.36** |

Train fit is the head error on the arm's own training images (S30 51,200; P24 and P48 102,400;
P48v5 204,800). dV is the test head minus 53.1495 mm. P48v5 is a 48,000-step run: it enters the
ledger's long horizon arm D group beside S30, P24 and P48 and is never compared with a 10-epoch
(8,000-step) number. Val head: P48v5 49.9115 mm, P48 54.6460 mm (-4.73 mm).

The rule comparison changes the training images only (twice the distinct poses at the same
compute). It also halves the passes per pose (15 against 30) and changes the pose standardisation
(fitted on 25,600 poses); the slice cannot separate these from the poses themselves.

## D1: fit on P48's images (descriptive)

| Quantity | mm |
|---|---|
| P48v5 on P48's 102,400 training images (cross run, train split) | 42.5349 |
| P48 on the same images (its own train fit) | 38.5110 |
| dfit4 | +4.0239 |
| P48v5 on the 12,800 new poses' 102,400 images (from `(204,800 * 42.3713 - 102,400 * 42.5349) / 102,400`) | 42.2077 |

The fixed reading for dfit4 between -M and +M is "about the same". The value (+4.02 mm) is 0.18 mm
short of the +4.2 mm edge that would read "P48v5 fits P48's poses worse (it saw them half as
often)"; it sits at the top of the band and the label is "about the same" only by that margin. P48v5
fits old and new poses about equally (42.53 and 42.21 mm).

## D2: against P24 (descriptive)

Label: 15 passes per pose each; twice the poses and twice the steps.

| P48v5 minus P24 | mm |
|---|---|
| Test | -9.39 |
| Val | -10.06 |
| Train fit | -6.62 |
| Gap | -2.77 |

Both models saw each of their training poses 15 times. P48v5 reads 9.39 mm lower on test and also
fits its own (larger) training set 6.62 mm tighter, at twice the compute. Two levers differ (poses
and steps), so this is descriptive only.

## D3: the second doubling against the first (descriptive)

| Doubling | Steps | dV (test) | dg |
|---|---|---|---|
| First (029): 6,400 to 12,800 poses, S30 to P24 | 24,000 | -7.4815 | -12.6538 |
| Second (this slice): 12,800 to 25,600 poses, P48 to P48v5 | 48,000 | -4.3625 | -8.2228 |

The second doubling paid less than the first on both measures (|dV| 4.36 against 7.48 mm; |dg|
8.22 against 12.65 mm), as the designer expected, but it still crossed the bar. The two doublings
differ in step count and in the starting gap. No rule.

## D4: where the error moved (descriptive)

P48v5 against P48 (the 030 analysis, `docs/results/030-long-run-v4/pose-errors-p48-20261221T021553Z/`).
Test: 6,400 samples each, same images. Train: **P48v5 scored on P48's 102,400 training images, not
on P48v5's own 204,800**, against P48's own train analysis.

| Quantity | P48v5 test | P48 test | P48v5 on P48's train images | P48 train |
|---|---|---|---|---|
| Plain | 48.7870 | 53.1495 | 42.5349 | 38.5110 |
| Mirror gain | 0.0064 | 0.0119 | 0.0030 | 0.0013 |
| Flip fraction | 0.13 % | 0.16 % | 0.07 % | 0.05 % |
| View spread (max - min over 8 views) | 5.065 | 6.408 | 3.503 | 2.513 |
| Worst view | Right_90 | Right_90 | Right_90 | Right_90 |
| Best view | Back_180 | Back_180 | BackLeft_225 | BackLeft_225 |
| Axis views minus diagonal views | 1.410 | 1.682 | 1.609 | 1.418 |
| Depth excess X (A3 is a new, uncalibrated metric) | 7.975 | 8.243 | 6.286 | 4.233 |
| Oracle gain, depth axis | 16.151 | 17.259 | 13.590 | 11.263 |
| Oracle gain, image x | 8.151 | 9.047 | 7.349 | 7.156 |
| Oracle gain, image y | 8.201 | 8.987 | 7.259 | 6.905 |
| RMS error, depth axis | 58.49 | 63.48 | 49.14 | 40.91 |
| RMS error, image x | 38.91 | 43.37 | 33.18 | 30.47 |
| RMS error, image y | 41.07 | 45.92 | 34.15 | 30.60 |

Five largest joints (mm):

- P48v5 test: left_hand 130.65, right_hand 128.54, left_wrist 106.90, right_wrist 105.83,
  right_foot 87.36. P48 test (030): left_hand 141.86, right_hand 141.41, left_wrist 117.02,
  right_wrist 116.51, right_foot 94.49.
- P48v5 on P48's train images: left_hand 114.45, right_hand 112.32, left_wrist 92.57,
  right_wrist 91.39, right_foot 76.91. P48 train (030): right_hand 100.90, left_hand 100.13,
  right_wrist 80.82, left_wrist 80.11, right_foot 69.09.

Per-joint change, P48v5 minus P48, on test: hands -11.21 (left) and -12.87 (right), wrists -10.11
and -10.67, elbows -6.90 and -6.63, ankles -5.74 and -4.47, feet -5.29 and -7.13, head -3.37,
shoulders -3.44 and -3.47, collars -2.70 and -2.58, knees -2.63 and +0.02, spine3 -1.35, spine2
-0.96. Pelvis, hips and spine1 stay 0.0. On P48's train images every joint except the zero ones
rises: hands +14.32 and +11.42, wrists +12.46 and +10.58, feet +7.07 and +7.83, ankles +4.82 and
+7.84, knees +1.29 and +3.89, elbows +3.41 and +3.58, head +1.11.

Reading (descriptive):

- Hands and wrists are still the largest joints in every analysis, and they carry most of the test
  gain (about 10 to 13 mm each); the trunk and head gain less (about 1 to 3.5 mm).
- Mirror gain is 0.006 mm on test (P48 0.012 mm): mirror confusion is not part of the problem.
  Flip fraction 0.13 % against 0.16 %.
- Test depth excess fell from 8.24 to 7.98 mm and the depth RMS from 63.48 to 58.49 mm; the
  image-axis RMS fell by 4.46 mm (x) and 4.85 mm (y). On P48's own training images the errors
  rose (depth RMS 40.91 to 49.14 mm, depth excess 4.23 to 6.29 mm): the model that saw those poses
  half as often fits them less tightly, which is the narrowed gap seen from the axis side. A3 is a
  new, uncalibrated metric.
- Test view spread fell (6.41 to 5.06 mm); worst test view Right_90, best Back_180, for both.
- Module labels for P48v5 on its own test and val (descriptive only): A0 REPRODUCED, A1
  MIRROR_MINOR, A2 UNCLEAR, A3 DEPTH_MATERIAL (A3 is a new, uncalibrated metric). The same labels
  as P48's.
- Not computed: P48v5's own breakdown on its 204,800 training images (see Limits).

## D5 (descriptive)

- Val head: P48v5 49.9115 mm, P48 54.6460 mm (-4.73 mm); about the same size as the test change
  (-4.36 mm).
- Final `train_pose`: P48v5 0.0447, P48 0.0329. P48v5 ends higher: it fits its training set less
  tightly, as the train-fit rows say.
- `train_pose` at equal steps (P48v5 epoch k against P48 epoch 2k, both at step 3,200 k): P48v5 is
  higher at every one of the 15 points, for example 0.4091 against 0.2732 (epoch 1 against 2),
  0.0987 against 0.0874 (epoch 5 against 10), 0.0500 against
  0.0369 (epoch 12 against 24), 0.0447 against 0.0329 (epoch 15 against 30). The gap between the
  two curves shrinks from 0.136 at the first point to 0.012 at the last. The learning rate is equal
  at every one of the 15 points (checked by the results script), so this is a controlled
  comparison of the training images.

## D6: the pose x steps grid (descriptive; test head / train fit / gap, mm)

| Distinct train poses | 24,000 steps | 48,000 steps |
|---|---|---|
| 6,400 | S30: 65.66 / 43.82 / 21.84 (30 epochs) | **not run** (60 epochs on v3) |
| 12,800 | P24: 58.18 / 48.99 / 9.18 (15 epochs) | P48: 53.15 / 38.51 / 14.64 (30 epochs) |
| 25,600 | **not run** (7.5 epochs on v5, not a whole epoch count at 3,200 steps) | **P48v5: 48.79 / 42.37 / 6.42 (15 epochs)** |

Two cells are empty: 6,400 poses at 48,000 steps and 25,600 poses at 24,000 steps. The table shows
three measured moves (more poses at 24,000 steps; more steps at 12,800 poses; more poses at 48,000
steps) and nothing about their interaction with the empty cells. At 48,000 steps the gap fell from
14.64 to 6.42 mm with the second doubling, below P24's 9.18 mm at half the steps.

## D7: projections against measurement (descriptive)

| Quantity | Projected | Measured |
|---|---|---|
| P48v5 peak RSS | 6,626.9 MB (031 M5); about 7.0 GB (spec) | **6,192.0 MB** (below both) |
| Mean epoch (3,200 steps) | 1,184 to 1,198 s (031 D1) | 1,162.8 s (range 1,087.8 to 1,271.3 s) |
| Dataset load (pack) per session | about 250 s | 274, 317, 310, 350 s (above) |
| v5 generation wall | about 63 min (3,780 s) | 50.2 min (14:30:32 to 15:20:45 UTC, 3,013 s) |
| Guards | memory 9,728 MB, disk 17,408 MB | never tripped |

Train wall 17,442.8 s (4.85 h); run wall 18,918.4 s (5.26 h). Peak RSS of the analysis runs: R0
re-score 1,212.7 MB; P48v5 on its own test and val 1,323.8 MB; P48v5 on v4 (test, val and train with
102,400 images in memory) 6,407.0 MB (P48's own analysis on v4 was 6,181.3 MB). The generation
projection came from v4's 0.139 s per pose; v5 ran at 0.111 s per pose.

## Decision-table row that fires

Copied from the spec (`specs/032-poses-v5/spec.md`):

| V | G | Proposed next |
|---|---|---|
| POSES_HELP | GAP_NARROWS or GAP_SIMILAR | **Variety still pays at the long horizon.** Proposal A: **carry to the kept model**, the VAE control recipe (021 V1: 128-d, beta 0.1, head lambda 0.03) on v5 at 48,000 steps with the disk loader, seed 0 (about 6-7 h, four or five tasks), against P48v5: the 028 fired row, postponed three times, now at the best arm D setting. Proposal B: **the horizon on v5**, P48v5 at 30 epochs = 96,000 steps (about 10.5-11 h, six or seven tasks), against P48v5. |

Here: V = POSES_HELP, G = GAP_NARROWS, no label (C0 COMMON, R0 REPRODUCED, X0 REPRODUCED). The row
is a proposal with two options; the lead puts it to the operator. Nothing is decided here.

## What the outcome says (copied from the spec)

- POSES_HELP: at 48,000 steps the model still gains from new poses; the gap P48 reopened was
  partly a shortage of variety, as on v3 in 029.
- GAP_NARROWS with POSES_HELP: the textbook data effect again, variety trades fit for
  generalisation and wins.
- D1 says whether P48v5 lost fit on P48's own poses (seen half as often) or kept it; D3 whether
  the second doubling paid as much as the first.

Here: D1 says P48v5 fits P48's poses 4.02 mm worse, "about the same" by the fixed reading but 0.18
mm from "worse"; D3 says the second doubling paid less than the first (-4.36 against -7.48 mm).

## Expectation vs outcome

Expected before the run (designer, not a rule): P48v5 test about 46 to 50 mm (dV about -3 to -7
mm), train fit about 41 to 46 mm, gap about 3 to 7 mm (dg about -8 to -12 mm), D1 dfit4 about +3
to +7 mm, D3 |dV| below 7.48 mm, hands and wrists still the largest joints, mirror gain about 0.01
mm, peak RSS 6.6 to 7.3 GB, mean epoch 1,150 to 1,450 s, generation 60 to 70 min, R0 and X0
REPRODUCED exact, C0 COMMON, likely row POSES_HELP with GAP_NARROWS.

- Test 48.79 mm and dV -4.36 mm: inside the band, in the part of it nearest the bar (-3 to -4.2
  would have been UNCLEAR).
- Train fit 42.37 mm: inside the band. Gap 6.42 mm and dg -8.22 mm: inside the band, at the edge
  of the dg range (-8 is its upper end).
- D1 dfit4 +4.02 mm: inside the band. D3 |dV| 4.36 mm: below 7.48 mm, as expected.
- Hands and wrists largest; mirror gain 0.006 mm: as expected (a little below "about 0.01").
- **Outside the expected ranges:** peak RSS 6,192.0 MB is below the 6.6 to 7.3 GB band (the 031
  projection overstated it); generation 50.2 min is below the 60 to 70 min band (the per-pose
  rate was 20 % lower than v4's). Mean epoch 1,162.8 s is inside the band, but the dataset
  load per session (274 to 350 s) is above the "about 250 s" projection. None of these changed a
  rule.
- R0, X0 REPRODUCED exact; C0 COMMON: as expected.
- Row: POSES_HELP with GAP_NARROWS, as expected.

## Checks

- P48v5 `metrics.json`: `selection.weights` final at epoch 15; `training.steps` 48,000,
  `train_poses` 25,600, `train_samples` 204,800, `train_fit.samples` 204,800, `dataset.name`
  smpl_proc_v5; `pose_head.hidden` [256, 256]. Best validation epoch was 15 (the config selects
  final weights).
- `config.yaml` has `train_images: disk`. `dataset.split_file_sha256` equals the SHA-256 of
  `splits/smpl_proc_v5.json` (`7ab6ec6d...1d1812`).
- `history.csv`: 15 rows, last `lr` 1.07e-12; the learning rate equals P48's at every equal step
  (True).
- `run_info.json`: four sessions (start epochs 1, 4, 9, 14), every one with git dirty false:
  session 1 at `0a520c2` (block B), sessions 2 and 3 at `c81b04d` (the split commit), session 4 at
  `fbe1f0c` (the handoff commit). Only the first is the commit the run started on; later commits
  changed no code under `src/`, `uv.lock` or `pyproject.toml`.
- No `train_images.u8` left in the run directory (the trainer deletes the pack after the train fit).
- All three `pose_errors.json`: `complete` true; source epoch equals the run's last epoch (P48 30,
  P48v5 15); `by_view` has 8 views in every split. The cross run's `same_poses` is true for test
  and val and false for train.
- `superset_check.json`: `new_poses` 12,800, `new_first` 14400, `new_last` 27199, `new_contiguous`
  true.
- Training-code guard: `git diff --quiet 5020624 HEAD -- src/strike_a_pose/train uv.lock
  pyproject.toml` exit 0.
- Not checked: nothing in the plan's list was left unchecked.
- Tests at head (run once, nothing else running): 829 passed (820 at the 031 results commit plus
  the 9 of `tests/test_poses032_files.py`).

## Run log

| Run | Mean epoch_s | Train wall | Run wall | Peak RSS |
|---|---|---|---|---|
| P48 re-score R0 (test, val) | n/a | n/a | 33.6 s | 1,212.7 MB |
| v5 generation | n/a | n/a | 3,013 s (50.2 min) | n/a |
| P48v5 (15 epochs, disk loader) | 1,162.79 s (1,087.8 to 1,271.3 s) | 17,442.8 s | 18,918.4 s (5.26 h) | 6,192.0 MB |
| P48v5 own analysis (test, val) | n/a | n/a | 40.2 s | 1,323.8 MB |
| P48v5 on v4 (test, val, train) | n/a | n/a | 282.6 s | 6,407.0 MB |

- Four tracked tasks of the cap of six; tasks 1 to 3 each ended at the 2 h limit, task 4 reached
  `QUEUE_DONE` at 21:26:35 UTC. Task 1 (14:29:55 UTC) ran R0, the v5 generation, `extend-split`,
  C0 and epochs 1 to 3. Task 2 (16:30) resumed after epoch 3 and ran epochs 4 to 8; task 3
  (18:30) resumed after epoch 8 and ran epochs 9 to 13; task 4 (20:30) resumed after epoch 13, ran
  epochs 14 and 15, scored the final weights and both analyses. The three `resume` lines match the
  four `run_info.json` sessions (start epochs 1, 4, 9, 14). The partial epoch in progress at each
  cut (epochs 4, 9 and 14) was redone from the checkpoint.
- Each resume was preceded by `R0 REPRODUCED exact` (four lines in all). Dataset load per session:
  274, 317, 310 and 350 s.
- No `STALE`, `QUEUE_INCOMPLETE` or `MEMORY_STOP` line. The split file was committed between tasks 1
  and 2 (`c81b04d`) after C0 read COMMON. Nothing else ran during the queue.
- `peak_rss_mb ... 6192.0 (need 9728)` is in the log.

## Limits (spec)

- One seed (0) for P48v5 and P48; U = 2.09 mm is the 10-epoch control's seed range, never measured
  at 24,000 or 48,000 steps. dV (-4.36 mm) exceeds M = 4.2 mm by only 0.16 mm; a single-seed pair
  carries that caveat with full weight, and a second seed could move the verdict to UNCLEAR.
- One draw of new poses (the sampler's poses 14400 to 27199 of seed 0).
- Equal steps means each pose is seen half as often as in P48; the slice measures "twice the poses
  at the same compute", not "at the same passes per pose" (D2 shows the latter descriptively, with
  steps doubled).
- The pose standardisation is fitted on the arm's own train poses (part of "more data").
- P48 ran with the in-memory loader at `d16a744`, P48v5 with the disk loader at `5020624`; 031
  showed the two bit-identical for this recipe (P24, one seed), not for this run.
- The two gaps are measured on different training sets (102,400 and 204,800 images); D1 gives the
  same-images comparison. P48v5's own train fit is the trainer's score only; its `pose-errors`
  breakdown on the 204,800 images is not computed (design decision 4), and X0 has no cross-check of
  that one number.
- Arm D (pose-only, weight 10,000), not the VAE the project keeps.
- Synthetic data only (mean body shape, 8 ring cameras at height 0, no jitter); test set 800 poses
  x 8 views, the same as every 025 to 031 number.
- The pose-errors depth excess (A3) stays uncalibrated: it is a new, uncalibrated metric, and D4 is
  descriptive.

## ELI5

The model learns to read a body pose from a silhouette picture. Last time, practising twice as long
made it better on new pictures, but it also began to memorise its practice pictures. The loader we
built in the previous slice let the computer hold twice as many practice pictures, so this time we
made a new set with twice as many different poses (25,600 instead of 12,800), kept exactly the same
test pictures, and practised for exactly the same number of steps as the last run. Only one thing
changed: how many different poses the model saw. Its error on the test pictures fell from about
53.1 mm to about 48.8 mm. That is a drop of 4.36 mm, and the line we set in advance for "more poses
still help" was 4.2 mm, so it passed, but only by 0.16 mm, which is smaller than the wobble we
would expect from running it again with a different random start. We have run each setting once,
so this is a good hint, not a proof. The gap between its practice pictures and new pictures shrank
a lot, from about 14.6 mm to about 6.4 mm, and that shrinkage is large enough to trust more. The
model now fits its practice pictures a little less tightly (it saw each pose only 15 times
instead of 30), which is what you would expect when it memorises less. The biggest mistakes are
still on the hands and wrists, and it still does not mix up left and right. We checked that the
old model still scores exactly what it did and that the test pictures are byte for byte the same,
so the numbers can be compared. The next step is a proposal for the operator: either teach the
kept model (the one that can also make new silhouettes) on this bigger set, or practise this model
twice as long.
