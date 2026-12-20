# Feature Specification: More poses

**Feature Branch**: `029-more-poses` (stacked on `028-schedule-ambiguity` at `9c9ece1`)
**Created**: 2026-12-20
**Status**: Design by the slice designer; scope fixed by the operator 2026-12-20 ("More poses,
long run"); rulings on the designer doubts pending (lead review). Every rule below is
pre-registered before any result.
**Input**: at the 24,000-step horizon of 028 arm S30 (arm D recipe, 6,400 train poses, 30 epochs)
the pose-only model reads test pose at **65.6568 mm** and its own training images at
**43.8194 mm**: the gap g = test − train fit grew from 10.18 mm (026 R, 8,000 steps) to
**21.84 mm**. Slice 026 measured that pose count is a lever (halving the train poses +9.86 mm,
quartering +48.79 mm, both at 8,000 steps). This slice doubles the distinct training poses at
S30's step budget and asks whether test error falls and the gap closes.

## Why this slice, and not the row that fired in 028

The 028 decision table fired "Long schedule plus an honest metric" (S HORIZON_HELPS, AMB YES):
carry the 30-epoch horizon to the VAE control and report the mirror-tolerant error and depth
excess beside plain MPJPE. The operator chose "More poses, long run" instead (question card,
2026-12-20). This is a deliberate departure from a pre-registered table, so the reasons are
recorded here:

1. **AMB YES rests on the uncalibrated metric alone.** A1, the mirror test, is MIRROR_MINOR: the
   mirror gain is 0.102 mm on R test (0.038 mm on S30 test), flip fraction 0.61 %. AMB is YES
   only through A3 (depth excess 10.685 mm), a metric designed in 028 with no record to calibrate
   it; the 028 README labels it "AMB YES (depth metric only)". An "honest metric" built on the
   mirror-tolerant error would change reported numbers by about 0.1 mm.
2. **The neighbouring row's trigger fired.** D3 gap widened by +11.65 mm (≥ M), the trigger of
   the row "HORIZON_HELPS, AMB NO or UNCLEAR, gap widened: more poses at the long horizon"
   (`smpl_proc_v4`, arm D at 24,000 steps against S30). The 028 lead note flags it.
3. **The gap is now the largest addressable share.** At 24,000 steps 21.84 mm of S30's 65.66 mm
   is the difference between its own images and new ones; the longer schedule fitted its own
   images about twice as fast as it improved on new ones (train fit −25.06 mm, test −13.40 mm).
   Data is the lever 026 measured; the 2.5 mm forecast for doubling (026 D1) was made at 8,000
   steps, where the gap was half as large.
4. **The VAE control at 30 epochs is postponed, not cancelled.** The decision table below says
   when it comes back.

This slice runs the 028 neighbouring row nearly as written (arm D, 24,000 steps, against S30),
with two changes argued under "Design decisions": the new pose set keeps v3's val and test
poses (a superset, not a new split), and it holds 14,400 poses (12,800 train), not 16,000.

## What is measured

1. **Dataset `smpl_proc_v4`.** `smpl_proc_v3`'s generator config with `num_poses: 14400` and
   seed 0. Poses 0–7999 are v3's poses (verified below); poses 8000–14399 are new.
2. **Split `splits/smpl_proc_v4.json` (superset split).** v3's 800 val and 800 test poses
   unchanged; train = v3's 6,400 train poses plus all 6,400 new poses = **12,800 train poses**
   (102,400 images), exactly twice S30's.
3. **Arm P24 (more poses, equal steps).** Arm D recipe exactly as S30
   (`configs/smpl_proc_v3/ae_l128_direct_e30.yaml`: plain AE, 128-d latent, pose weight 10,000,
   `select_weights: final`, seed 0, head 256 × 256, `score_train_pose: true`), on `smpl_proc_v4`,
   at **15 epochs = 24,000 optimizer steps** (102,400 / 64 = 1,600 steps per epoch), cosine LR
   from 1e-3 to 0 over the 24,000 steps. Config changes: `run_name`, `dataset_dir`, `split_file`,
   `epochs`.
4. **Common-test-set checks.** A no-training superset check (C0) that the v3 samples inside v4
   are byte-identical, and two cross-scorings with `pose-errors`: S30's checkpoint on v4's test
   and val splits, and P24's checkpoint on v3's test, val and train splits (X0).
5. **Error analysis.** `pose-errors` (028) on P24 (test and its own train), for a descriptive
   comparison with S30's 028 analysis.

## Settled context (verified 2026-12-20)

- **The sampler draws pose by pose from one stream.** `sample_procedural_poses(n, seed)`
  (`src/strike_a_pose/datagen/procedural.py`) builds one `numpy.random.default_rng(seed)` and
  draws, for pose i = 0, 1, …, the angles, the sparsify count and the kept indices; nothing
  depends on n. So the first 8,000 poses of a 14,400-pose draw with seed 0 are v3's poses.
  Checked once before this spec (a reproduction check, no result): `sample_procedural_poses(12, 0)[:5]
  == sample_procedural_poses(5, 0)`, and pose 7999 of an 8,001-pose draw has the Euler angles
  and the first six axis-angle values recorded in `data/generated/smpl_proc_v3/samples/07999_Front_0.json`.
- **Rendering is per pose.** `generate_dataset` renders each pose with mean body shape
  (`body_shape` absent), the fixed ring of 8 cameras and no camera jitter; `render`, the SMPL
  forward pass and `project` draw no random numbers (camera jitter, the only per-sample random
  draw, is off). Images are written by Pillow with fixed PNG settings. v3 was generated with
  numpy 2.5.4 and Pillow 13.0.0 (`data/generated/smpl_proc_v3/run_info.json`); the locked
  environment has the same versions. So v4's samples of poses 0–7999 are expected to be
  byte-identical to v3's; C0 checks it rather than assuming it.
- **Sample order.** `PoseImageDataset` keeps the manifest's sample order (pose-major, ring order)
  filtered by the split. v4's test samples are v3's test samples in the same order, so a model
  scores them in the same batches.
- **Split files.** `make_split` permutes all poses of a manifest, so a default split of v4 would
  scatter v3's test poses. The loader (`load_split`, `check_split_for`) checks the keys, the
  manifest content hash and that the three pose lists cover the dataset exactly; it does not
  check `algorithm` or `fractions`. A superset split therefore loads with no change to the
  loader or the trainer.
- **Memory (peak RSS).** Every 10-epoch and 30-epoch arm D run on v3 peaked at 6.01–6.17 GB, and
  so did Q50 (25,600 train images) and Q25 (12,800): the peak does not grow with the train
  images, so it lies in the evaluation phase after the train tensors are freed (`del train`).
  The train images are held as uint8 `[n, 1, 256, 192]` (49,152 bytes each): 2.52 GB for v3,
  **5.03 GB** for P24's 102,400. Upper bound for P24: 6.17 + 2.52 = **8.7 GB** (if the peak
  moved into training); central estimate about 6.6–7 GB. The machine has 15.5 GB and 15.5 GB
  available when idle. The queue needs MemAvailable ≥ **10,752 MB** (8.7 GB + 2 GB headroom)
  before every heavy launch. A `pose-errors` run on P24's own train split holds 5.03 GB of images
  (028's analyses peaked at 3.47 GB with 2.52 GB): about 6 GB.
- **Disk.** v3 takes 1.4 GB for 192,000 files; v4 about 2.5 GB and 345,600 files. 50 GB and
  16.3 million inodes are free.
- **Time.** Generation of v3 (8,000 poses) took 18.7 min (`run_info.json`, 10:25:15 to
  10:43:56); v4 (14,400 poses) about 34 min, plus about 5–10 min of validation. S30's epochs took
  375.7 s on average for 800 steps; Q25 / Q50 epochs (200 / 400 steps) give a val pass of about
  27 s and 0.36–0.44 s per step. P24 epoch (1,600 steps): about 610–730 s; 15 epochs about
  2.5–3.0 h, plus about 12 min of loading, train fit and scoring. Details and the task count in
  plan.md "Time".
- **S30's checkpoint is present now** (`runs/ae-l128-direct-e30-smpl_proc_v3-20261220T112428Z/`)
  and ephemeral; its record is in `docs/results/028-schedule-ambiguity/`.

## Design decisions (designer, with reasons)

1. **Equal steps: P24 at 24,000 steps (15 epochs), not 30 epochs (48,000 steps).** The operator
   asked for "the arm D recipe for 30 epochs" on the bigger set. On v4 one epoch is 1,600 steps,
   so 30 epochs would be 48,000 steps: twice S30's step budget and twice its cosine horizon.
   028 just showed that the horizon alone is worth 13.4 mm (8,000 to 24,000 steps), so a 30-epoch
   run on v4 would change two levers at once and the slice could not say how much of a gain is
   variety. At 24,000 steps the LR at every step is identical to S30's (same `LambdaLR` horizon
   in steps), the model initialisation is identical (seed 0), and only the images differ. "Long
   run" is kept in the sense of 028: the 24,000-step horizon, three times the 10-epoch budget.
   Cost decides it too: a 30-epoch P run alone is about 6.5 h (four tasks) and both arms about
   10.4 h (six tasks), over the budget of about five tasks. The 48,000-step run returns in the
   decision table.
2. **A superset, not a new split.** v4 keeps v3's 800 test and 800 val poses and puts every new
   pose in train. Then P24 is scored on exactly v3's test images, so S30's 65.6568 mm is directly
   comparable without retraining or rescoring anything, and the val numbers are comparable too.
   A default split of v4 would give a new test set of 1,600 poses: every comparison with S30
   would need S30 rescored on it (impossible once its checkpoint is gone) and would no longer
   compare with any recorded number.
3. **14,400 poses (12,800 train), not 16,000.** The operator's 16,000 (from the 026 row) meant
   12,800 train poses under the default 80 / 10 / 10 split. With the superset the same 12,800
   train poses need only 14,400 generated poses. Reasons to keep 12,800 train poses: (a) exactly
   twice S30's 6,400, the doubling that 026 D1 forecast (about 2.5 mm at 8,000 steps), so the
   slice tests that forecast at the longer horizon; (b) 24,000 steps is a whole number of epochs
   (15); with 14,400 train poses it would be 13.33 epochs, so equal steps would be impossible;
   (c) 1.8 GB less to generate and hold. Memory would allow 16,000 (upper bound 9.3 GB); it is
   not the reason.
4. **One arm, seed 0, against S30 (seed 0).** One seed of each: the budget holds one 3.2 h arm.
   An UNCLEAR outcome is ruled by the table (seed 1 of both).
5. **No training-code change.** `src/strike_a_pose/train/`, `uv.lock` and `pyproject.toml` stay
   identical to `d16a744` (the code of R and S30), guarded by
   `tests/test_fitted_prior.py::test_training_code_untouched` and by the queue. The trainer
   already accepts any dataset and split file through the config. Code added (none of it imported
   by the trainer): a new module `src/strike_a_pose/data/superset.py` (superset split and
   superset check) with two `strike-a-pose-data` subcommands, and a cross-dataset option for
   `strike-a-pose-eval pose-errors` (score a finished run's checkpoint on another dataset's split
   with identical rendering). Existing functions in `data/split.py`, `data/dataset.py` and
   `eval/pose_errors.py` keep their behaviour; the 028 records re-reproduce through the changed
   `pose-errors` (rule X0, S30 on v3 is not rerun; S30 on v4 is the check).
6. **Generation inside the queue.** One tracked task generates v4 (about 34 min), validates it,
   writes the split, runs the superset check and the S30 cross-scoring, then starts P24. The
   generator is not resumable: a killed generation leaves `"complete": false`, and the queue
   regenerates with `--overwrite`.
7. **The queue stops if the common test set fails** (C0 NOT_COMMON), before any training: three
   hours of training on a broken premise would be wasted. The lead rules; the fallback rule below
   is pre-registered.

## Clarifications

### Session 2026-12-20 (operator and lead frame; designer details)

- Q1 Branch `029-more-poses` from `028-schedule-ambiguity` at `9c9ece1`; never `main`; no pull
  request.
- Q2 Dataset: `configs/smpl_proc_v4/generate.yaml` = `configs/smpl_proc_v3/generate.yaml` with
  `dataset_name: smpl_proc_v4` and `num_poses: 14400`; command `strike-a-pose-data generate
  --config configs/smpl_proc_v4/generate.yaml --seed 0`; output `data/generated/smpl_proc_v4/`
  (never committed).
- Q3 Split: `strike-a-pose-data extend-split data/generated/smpl_proc_v4 --base-split
  splits/smpl_proc_v3.json --out splits/smpl_proc_v4.json` (algorithm `superset-v1`). Committed
  with the results (its SHA-256 is in P24's `metrics.json` and `run_info.json`).
- Q4 Superset check: `strike-a-pose-data check-superset --base-dir data/generated/smpl_proc_v3
  --base-split splits/smpl_proc_v3.json --dir data/generated/smpl_proc_v4 --split
  splits/smpl_proc_v4.json --out data/superset029.json`; copied to the results folder as
  `superset_check.json`.
- Q5 Arm P24: `configs/smpl_proc_v4/ae_l128_direct_p24.yaml`, run name
  `ae-l128-direct-p24-smpl_proc_v4`; = `ae_l128_direct_e30.yaml` with `run_name`, `dataset_dir:
  data/generated/smpl_proc_v4`, `split_file: splits/smpl_proc_v4.json`, `epochs: 15`.
- Q6 Analyses (`strike-a-pose-eval pose-errors`): `pose-errors-e30-on-v4` (S30 checkpoint on v4,
  splits test val), `pose-errors-p24` (P24 on its own dataset, splits test train),
  `pose-errors-p24-on-v3` (P24 on v3, splits test val train).
- Q7 Checkpoints are ephemeral. S30's is in `runs/` now. If it is gone, the S30 cross-scoring is
  skipped (logged), C0 alone carries the common-test-set claim, and nothing is retrained for
  it: S30's record (65.6568) is fixed. If the container was rebuilt (no `data/`), runbook steps
  2–5 first (SMPL file, v3 dataset and content hash, anchor; about 50 min, no training budget).
- Q8 Budget: about 4.2 h in all (generation and checks about 0.8 h, P24 about 3.2 h, analyses
  about 0.2 h): three tracked tasks of at most 2 h expected, at most four.
- Q9 Memory: the queue needs MemAvailable ≥ 10,752 MB before every heavy launch (generation,
  split, check, training, analysis); below it the queue stops with `QUEUE_INCOMPLETE` (memory
  held by another job), never `MEMORY_STOP`. Nothing else runs during the queue.

## Pre-registered rules (fixed 2026-12-20, before any result)

Values: `metrics.json`, `pose_errors.json` and `superset029.json` numbers, mm. Rules are applied
once, mechanically, on unrounded values. Margin **M = 4.2 mm**, noise unit **U = 2.09 mm** as in
025–028. Records: S30 (028) test head **65.6568**, val head **67.8919**, train fit **43.8194**,
gap **g(S30) = 21.8374**.

- **C0 (common test set)**, from the superset check:
  - **COMMON** if (a) v4's split has exactly v3's test and val pose lists; (b) v4's train poses are
    v3's train poses plus every new pose; (c) v4's manifest equals v3's in `config` except
    `dataset_name` and `num_poses`, and in `seed`, `inputs`, `skeleton` and `cameras`; (d) every
    test and val sample of v3 (12,800) is in v4 with the same id, the same `labels_sha256`, and
    image and mask files whose SHA-256 (recomputed from the files) equal v3's.
  - **NOT_COMMON** otherwise. The queue stops before training. Fallback (applies only if the lead
    then lets the queue go on): the rule value of P24 is its `pose-errors-p24-on-v3` test
    `plain_mm` (P24 scored on v3's own test images) instead of its `metrics.json` test head, and
    every verdict carries the label "rescored (C0 NOT_COMMON)".
  - Also reported (descriptive): **SUPERSET** yes / no, (d) for v3's 51,200 train samples too
    (compared by `labels_sha256` and the `checksums.json` entries).
- **X0 (harness and cross-scoring reproduce the records)**, per analysis run, over every split
  whose recorded value applies (own run: test and train as in 028; cross run: only the splits
  whose pose lists are identical in both split files, here test and val):
  **REPRODUCED** if |plain − recorded| ≤ 0.01 mm for every such split, else
  **NOT_REPRODUCED**; also **exact** (`round_sig(plain, 6) == recorded`). Expected exact. Under C0
  COMMON a NOT_REPRODUCED cross run means the two datasets do not score the same: the README says
  so first and every verdict carries "provisional (cross-scoring differs)". S30's cross run
  missing (checkpoint gone): "not checked" (no label).
- **V (variety; the primary rule)**, ΔV = P24 test head − 65.6568:
  - **POSES_HELP** if ΔV ≤ −M (−4.2 mm);
  - **POSES_DO_NOT** if ΔV ≥ −U (−2.09 mm), positive values included (a value ≥ +M is reported as
    "more poses hurt at equal steps");
  - **UNCLEAR** otherwise. P24 missing or aborted: **INCOMPLETE**.
  An equal-step comparison: same recipe, seed, model initialisation, step count and LR at every
  step; only the training images differ (twice as many distinct poses; each pose seen 15 times
  instead of 30; pose standardisation fitted on 12,800 poses instead of 6,400). Both are
  24,000-step runs, so the standing rule (10-epoch and 60-epoch numbers never compared) is not
  touched: P24 enters the ledger's 24,000-step group beside S30, never the 10-epoch table.
- **G (generalisation gap)**, Δg = g(P24) − 21.8374, with g(P24) = P24 test head − P24 train fit
  (`train_fit.pose_head.mpjpe_mm`, on its own 102,400 training images):
  - **GAP_NARROWS** if Δg ≤ −M;
  - **GAP_WIDENS** if Δg ≥ +M;
  - **GAP_SIMILAR** otherwise. P24 missing: INCOMPLETE.
  Each gap is a model against its own training set (S30: 51,200 images; P24: 102,400), as in
  026 D2 and 028 D3.
- **D1 (descriptive: fit on the shared images).** From `pose-errors-p24-on-v3` train: P24's error
  on the 51,200 images S30 trained on, against S30's 43.8194 (Δfit₃ = P24 on v3 train −
  43.8194), and P24's error on the new poses' 51,200 images, `n_new · e_new = n_all · e_all −
  n_v3 · e_v3` (P24's own train fit split by pose origin). Reading fixed now: Δfit₃ ≥ M "P24 fits
  S30's poses worse (it saw them half as often)"; ≤ −M "better"; otherwise "about the same".
- **D2 (descriptive: the 026 forecast).** ΔV against 026 D1's forecast of −2.5 mm for doubling
  (made at 8,000 steps). Reported as "above / about / below the forecast" with the numbers; no
  rule.
- **D3 (descriptive: where the error moved).** `pose-errors` on P24 test and train against S30's
  028 analysis (`docs/results/028-schedule-ambiguity/pose-errors-e30-20261220T144400Z/`): plain,
  mirror gain, flip fraction, view spread with worst and best views, axis minus diagonal, depth
  excess with the three oracle gains, axis RMS, the five largest joints and the per-joint change
  (hands and wrists). The module's A1–A3 labels are printed as descriptive only; any DEPTH label
  carries "A3 is a new, uncalibrated metric".
- **D4 (descriptive)**: val head P24 vs S30 (67.8919); final `train_pose` P24 vs S30 (0.0415);
  per-epoch `train_pose` curves at matching steps (P24 epoch k vs S30 epoch 2k).

### Decision table (fixed now; the README copies the row that fires)

| V | G | Next slice |
|---|---|---|
| POSES_HELP | GAP_NARROWS or GAP_SIMILAR | **Long run on more poses**: P48, arm D on v4 at 30 epochs = 48,000 steps (≈ 6.5 h, four chained tasks), against P24: does the horizon still pay once the data is doubled (the operator's original arm, now with the variety effect measured on its own)? |
| POSES_HELP | GAP_WIDENS | **More poses again**: `smpl_proc_v5` as a superset of v4 (25,600 train poses; check memory first: train images 10.1 GB, beyond this machine's safe range without a loader change) or, if memory rules it out, the long run row above. |
| POSES_DO_NOT | GAP_NARROWS | **Capacity at the long horizon** (suspect 3): more poses closed the gap but did not lower test error, so the model now under-fits the larger set. Arm D with a 256-d latent and a wider encoder on v4 at 24,000 steps, against P24. |
| POSES_DO_NOT | GAP_SIMILAR or GAP_WIDENS | **Back to the 028 fired row**: data is not the lever at 24,000 steps; carry the 24,000-step horizon to the VAE control on v3 (seed 0, ≈ 2.8 h) and report mirror-tolerant error and depth excess beside plain MPJPE. |
| UNCLEAR | any | Add seed 1 of P24 and of S30 (≈ 3.2 h + 2.7 h, four tasks) before deciding. |
| INCOMPLETE | any | Relaunch the queue (it resumes); decide nothing on the analyses alone. |

C0 NOT_COMMON with the lead's go-ahead: the rows apply to the rescored value with the label. X0
NOT_REPRODUCED on a cross run under C0 COMMON: the rows apply with the label "provisional"; fix
the harness before the next slice.

### What each outcome says (stated now)

- POSES_HELP: at the 24,000-step horizon, distinct training poses are a lever for the pose-only
  model beyond the 026 forecast; the gap S30 opened was partly lack of variety.
- POSES_DO_NOT: doubling the distinct poses does not lower test error at equal steps. With G
  NARROWS the model fits the larger set worse by about as much as it generalises better
  (capacity or schedule per pose); with G SIMILAR or WIDENS the gap is not a data shortage of
  this kind (it may be ambiguity, suspect 5, or capacity, suspect 3).
- GAP_NARROWS with POSES_HELP: the textbook data effect, more variety trades fit for
  generalisation and wins.
- D1 says whether P24 lost fit on S30's own poses (seen half as often) or kept it.

### Expectation (designer, before any result; not a rule)

P24 test head ≈ 59–63 mm (ΔV ≈ −3 to −7 mm: UNCLEAR or POSES_HELP, more likely POSES_HELP than
not), train fit ≈ 47–53 mm on its own images (worse than S30's 43.8: each pose seen half as
often), gap ≈ 9–14 mm (GAP_NARROWS). D1: Δfit₃ ≈ +2 to +6 mm. D3: hands and wrists still the
largest joints; depth excess about as on S30. C0 COMMON, SUPERSET yes, X0 REPRODUCED exact.
Likely row: POSES_HELP with GAP_NARROWS (long run on more poses). Nothing depends on this.

### Limits (stated in the results README)

- One seed (0) for P24 and for S30; U = 2.09 mm is the 10-epoch control's seed range, never
  measured at 24,000 steps.
- One draw of new poses (the sampler's poses 8000–14399 of seed 0); which poses were added is
  not varied.
- Equal steps means each pose is seen half as often in P24 as in S30; the slice measures "twice
  the poses at the same compute", not "twice the poses at the same passes per pose".
- The pose standardisation is fitted on the arm's own train poses (part of "more data", as in
  026).
- The two gaps are measured on different training sets (51,200 and 102,400 images); D1 gives the
  same-images comparison.
- Arm D (pose-only, λ 10,000), not the VAE the project keeps.
- Synthetic data only (`smpl_proc_v3` / `v4`, mean body shape, 8 ring cameras at height 0, no
  jitter); test set 800 poses × 8 views, the same as every 025–028 number.
- The pose-errors depth excess (A3) stays uncalibrated; D3 is descriptive.

## Designer doubts (for the lead to rule on)

1. **Equal steps instead of 30 epochs.** The operator's card says "30 epochs". I run 15 epochs on
   v4 (24,000 steps, S30's horizon) and move the 48,000-step run to the decision table. Reasons:
   one lever at a time (028 showed the horizon alone is worth 13 mm), and cost (30 epochs on v4
   ≈ 6.5 h, four tasks; with the equal-step arm ≈ 10.4 h, six tasks). Accept, or run P48 instead
   (one arm, ≈ 6.5 h + 0.8 h data, five tasks, answer confounded with steps), or both?
2. **14,400 generated poses (12,800 train) instead of 16,000.** Same train count as the 026 /
   028 rows meant, exact doubling, integer equal steps. 16,000 would give 14,400 train poses and
   no whole-epoch equal-step run (13.33 epochs). Accept?
3. **Superset split** (`superset-v1`): fractions become 0.889 / 0.056 / 0.056, not 80 / 10 / 10.
   Test stays 800 poses, the same as every recorded number. A new algorithm label in a committed
   split file. Accept?
4. **Reference = S30 alone** (one seed). No 24,000-step seed range exists; M and U come from the
   10-epoch control. Seed 1 of both only on UNCLEAR.
5. **Rule G on each model's own train fit** (different train sets). Alternative: make D1 (fit on
   S30's 51,200 images) the rule. I kept G as 026 / 028 defined the gap.
6. **The table's next steps** are my proposals; in particular row 2 names v5 at 25,600 train
   poses, which would need about 10 GB for the train images alone and likely a loader change.
7. **C0 stops the queue on NOT_COMMON** and needs the lead's ruling (marker file
   `data/superset029.override`) to go on. Alternative: go on automatically with the rescored
   fallback.
8. **The split file is written by the queue** and committed with the results (untracked while P24
   trains; its SHA-256 is recorded in P24's records). Alternative: stop after the data stage,
   commit the split, then train (one extra round trip; the run's `run_info.json` would then name a
   commit that holds the split).
9. **Code outside `train/`**: a new `data/superset.py`, two data subcommands, and a cross-dataset
   option in `pose-errors`. The cross option changes `pose_errors.py`; the S30-on-v4 cross run
   and the P24 own run re-check it against records (X0). Enough, or also rerun the 028 S30
   analysis on v3 (2 min) as a regression check?
10. **Memory guard 10,752 MB** from an upper bound (8.7 GB, never measured for 102,400 train
    images) plus 2 GB. MemAvailable is 15.5 GB idle, so it passes when nothing else runs.
11. **Scored splits of the cross runs**: S30 on v4 test and val only (its v4 train would be a
    different set); P24 on v3 test, val and train (train gives D1).
12. **Departure from the 028 fired row** recorded above; it returns in row 4 of this table
    (POSES_DO_NOT with the gap not narrowing). Right place?

## Lead review 2026-12-20 (before any result)

Rulings on the designer doubts, fixed before any data is generated:

1. Equal steps accepted. P24 (15 epochs on v4, 24,000 steps) is the only arm. The operator's card
   said "30 epochs"; the lead reads the choice as "more poses at the long horizon" and S30's
   horizon is 24,000 steps. The 48,000-step run stays in the decision table. The operator is told
   of this change with the verdict.
2. 14,400 generated poses (12,800 train) accepted.
3. Superset split accepted.
4. S30 alone as reference accepted; the limit is stated in the README.
5. G stays on each model's own train fit. D1 stays descriptive.
6. The next-step rows are proposals; the lead puts the fired row to the operator as before.
7. C0 NOT_COMMON stops the queue. Only the lead writes `data/superset029.override`.
8. The queue writes the split file; it is committed with the results.
9. X0 as designed, plus one regression check: the changed `pose-errors` is rerun on S30 with v3
   (as in 028) when S30's checkpoint is present, and its test and train `plain_mm` must equal
   65.6568 and 43.8194 exactly. Reported with X0; a mismatch makes every verdict "provisional".
10. Memory guard 10,752 MB accepted; the measured peak RSS of P24 is reported.
11. Cross-run splits accepted.
12. Row 4 is the right place for the 028 fired row.

## Functional requirements

- FR-001 Module `src/strike_a_pose/data/superset.py` (plan.md): `extend_split(base_split,
  manifest)` (algorithm `superset-v1`) and `superset_report(base_dir, base_split_path, dir,
  split_path)` with the C0 checks exactly as defined above. Torch-free; not imported by
  `data/__init__.py`.
- FR-002 `strike-a-pose-data extend-split DATASET_DIR --base-split FILE --out FILE
  [--overwrite]` and `strike-a-pose-data check-superset --base-dir --base-split --dir --split
  --out` in `src/strike_a_pose/datagen/cli.py`; exit codes as `split` (config 2, data 1, exists 4).
- FR-003 `strike-a-pose-eval pose-errors --dataset-dir DIR --split-file FILE` (both or neither):
  score a finished run on another dataset's split. Refuses (`ConfigError`) a dataset whose
  manifest differs from the run's beyond `dataset_name` / `num_poses` / `counts` / `samples` /
  `code`. `recorded_mm` only for splits with identical pose lists in both split files. Without
  the two options, behaviour and output are unchanged.
- FR-004 No change under `src/strike_a_pose/train/`, nor to `uv.lock` or `pyproject.toml`
  (identical to `d16a744`); no change to existing functions in `src/strike_a_pose/data/`.
- FR-005 Configs `configs/smpl_proc_v4/generate.yaml` and
  `configs/smpl_proc_v4/ae_l128_direct_p24.yaml`.
- FR-006 Queue `docs/campaign-scripts/poses029_queue.sh` derived from `sched028_queue.sh`
  (plan.md, full text).
- FR-007 Tests `tests/test_superset.py`, `tests/test_pose_errors_cross.py`,
  `tests/test_poses029_files.py` (tasks.md).
- FR-008 Results `docs/results/029-more-poses/` (records only, no `.pt`; the split file under
  `splits/`): README applying C0, X0, V, G, D1–D4 and the decision table, with limits,
  expectation vs outcome and an **ELI5** section; roadmap bullet; ledger rows (P24 in the
  24,000-step group beside S30); handoff note.
