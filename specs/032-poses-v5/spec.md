# Feature Specification: More poses again, at the long horizon

**Feature Branch**: `032-poses-v5` (stacked on `031-disk-loader` at `edccea5`)
**Created**: 2026-12-21
**Status**: Design by the slice designer; scope fixed by the operator 2026-12-21 ("Loader, then
more poses", second half) and the lead (equal steps, as in 029); rulings on the designer doubts
pending (lead review). Every rule below is pre-registered before any result.
**Input**: 030 arm P48 (arm D recipe on `smpl_proc_v4`, 12,800 train poses, 30 epochs = 48,000
steps, seed 0) reads test **53.1495 mm**, val **54.6460 mm**, train fit **38.5110 mm**, gap
**g(P48) = 14.6385 mm**: the longer schedule helped (58.18 to 53.15 mm) but the gap reopened
(9.18 to 14.64 mm). 031 made the train images readable per batch from disk (`train_images:
disk`, LOADER_EXACT against P24), so a training set of 204,800 images now fits this container.
This slice doubles the distinct training poses again at P48's step budget.

## Question

At the 48,000-step horizon, does doubling the distinct training poses (12,800 to 25,600) lower
test error, and does it close the gap that the longer schedule reopened?

## What is measured

1. **Dataset `smpl_proc_v5`.** `smpl_proc_v4`'s generator config with `num_poses: 27200` and
   seed 0. Poses 0–14399 are v4's poses (and 0–7999 v3's); poses 14400–27199 are new.
2. **Split `splits/smpl_proc_v5.json` (superset split, `superset-v1`).** v4's 800 val and 800
   test poses unchanged (they are v3's); train = v4's 12,800 train poses plus all 12,800 new
   poses = **25,600 train poses** (204,800 images), exactly twice P48's.
3. **Arm P48v5 (more poses, equal steps).** P48's config exactly
   (`configs/smpl_proc_v4/ae_l128_direct_p48.yaml`: plain AE, 128-d latent, pose weight 10,000,
   `select_weights: final`, seed 0, head 256 × 256, `score_train_pose: true`), on
   `smpl_proc_v5`, at **15 epochs = 48,000 optimizer steps** (204,800 / 64 = 3,200 steps per
   epoch), cosine LR from 1e-3 to 0 over the 48,000 steps, with **`train_images: disk`** (031).
   Config changes: `run_name`, `dataset_dir`, `split_file`, `epochs`, plus the appended
   `train_images: disk`. The name says "the 48,000-step arm on v5" (P24 and P48 named their
   step budgets).
4. **Checks before training.** R0: P48's checkpoint re-scored in this environment (before the
   v5 generation, so a changed environment stops the queue before an hour of rendering). C0: the
   029 superset check, v4 against v5.
5. **Analyses** (existing `strike-a-pose-eval pose-errors`, no new code): P48v5 on its own test
   and val splits; P48v5 on v4's test, val and train splits (cross-dataset scoring; the train
   split is P48's own 102,400 training images). No `pose-errors` run on v5's train split (see
   "Feasibility" 4 and design decision 4).

## Allowed comparisons (fixed now)

- **P48v5 vs P48: the rule comparison (variety, equal steps).** Same recipe, seed, model
  initialisation, step count, cosine horizon (so the LR at every step), test and val images;
  only the training images differ (twice the distinct poses; each pose seen 15 times instead of
  30; pose standardisation fitted on 25,600 poses instead of 12,800) and where they wait
  (disk instead of memory, shown not to matter by 031 E LOADER_EXACT for this recipe).
- **P48v5 vs P24: descriptive only (equal passes per pose).** Both see each pose 15 times; P48v5
  has twice the poses and twice the steps.
- **P48v5 vs S30: descriptive only** (in the D6 grid).
- **Never against a 10-epoch (8,000-step) number** (standing rule). P48v5 enters the ledger's
  long-horizon arm D group beside S30, P24 and P48.

## Settled context (verified 2026-12-21, read-only)

- **Scope arithmetic.** The lead's brief says "28,800 poses" and "train 25,600 poses = 204,800
  images, 3,200 steps per epoch". These disagree: keeping v4's 1,600 val and test poses, 28,800
  poses would give 27,200 train poses (217,600 images, 3,400 steps per epoch; 48,000 steps =
  14.12 epochs, no whole-epoch equal-step run). The recorded scope (`.claude/handoffs/HANDOFF.md`,
  commit `edccea5`) is 25,600 train poses at 48,000 steps, which needs **27,200 generated poses
  (12,800 new)**, the same construction as 029 (14,400 = 8,000 + 6,400). This spec uses 27,200
  (doubt 1).
- **The sampler draws pose by pose from one stream** (`datagen/procedural.py`; 029 settled
  context and `tests/test_superset.py::test_sampler_prefix`). The first 14,400 poses of a
  27,200-pose draw with seed 0 are v4's poses; C0 checks the samples byte for byte.
- **Generation renders every pose from scratch.** `generate_dataset`
  (`src/strike_a_pose/datagen/generate.py:60-191`) is one process, one loop over all poses
  (`:140`), deletes an existing output with `--overwrite` (`:106-109`) and marks the manifest
  `"complete": true` only at the end (`:188-190`); it does not reuse v4's files and is not
  resumable. v4 (14,400 poses, not 6,400) took 1,999 s (`data/generated/smpl_proc_v4/run_info.json`,
  15:19:29 to 15:52:48), v3 (8,000 poses) 18.7 min: 0.139 s per pose, linear. **v5 (27,200
  poses): about 3,780 s = 63 min**, inside one 2-hour task when it starts at the beginning of a
  task; a killed generation is redone with `--overwrite` (029 pattern).
- **Data in hand.** `data/generated/smpl_proc_v4` complete; raw `manifest.json` SHA-256
  `ef5f74b8…c08d` = P48's `dataset.manifest_sha256`; `splits/smpl_proc_v4.json` committed
  (SHA-256 `f5a7ab6d…3253`, P48's). v4 takes **2.5 GB** on disk (`du`; 1.9 GB apparent) for
  345,600 files; v5 about **4.8 GB** and 652,800 files. Disk free 45 GB; inodes 15.95 million
  free.
- **P48's checkpoint is present now** (`runs/ae-l128-direct-p48-smpl_proc_v4-20261220T200253Z/`,
  ephemeral).
- **Code.** `git diff --quiet 5020624 HEAD -- src/strike_a_pose/train uv.lock pyproject.toml`
  exits 0 at `edccea5` (031's guard base). The disk loader, `extend-split`, `check-superset` and
  `pose-errors --dataset-dir` exist. Nothing under `src/` needs to change (design decision 4).
- **Time.** 031 run L (disk loader, v4): mean epoch 591.97 s (554.7–670.6 s), pack per session
  121–128 s; P48 (in memory): 697.75 s. A v5 epoch (3,200 steps): about **1,190 s** (1,184–1,198 s
  from L), up to about 1,400 s at P48's rate; pack per session about 250 s. Details and the task
  count in plan.md "Time".

## Feasibility findings from the code

1. **Training on 204,800 images with the disk loader fits.** The images go to
   `<run_dir>/train_images.u8` (9,600 MiB) through `load_split(..., images_to=packed)`
   (`src/strike_a_pose/train/trainer.py:656-657`, `:100-140`); only `pose_index` (int64, 1.6 MB)
   and `joints_world` (float32 `[n, 24, 3]`, 59 MB) stay in memory. `train_epoch` reads 64 rows
   per step (`:178-180`). The pose targets (`:663-668`): `rel.double()` 118 MB transient,
   standardized float32 59 MB.
2. **The trainer's train-fit score fits too.** `pose_head_scores` (`trainer.py:913-932`) reads
   `images_u8[i : i + batch_size]` (a `DiskImages` slice, one batch) and converts only that
   batch to float (`:928`). What grows with n: the prediction list and its `torch.cat` (float64
   `[n, 72]`: 118 MB twice), `root_relative(joints_world).double()` (118 MB) and the per-joint
   error (float64 `[n, 24]`, 39 MB): about 0.4 GB transient at n = 204,800. `image_mean` reads
   row slices (`trainer.py:787`, `eval/baselines.py`); the PCA column, the only whole-matrix
   float conversion of the train split (`:789-792`), is refused with `disk` and is off
   (`context_pca_k: null`). The pack is deleted right after (`:793-795`). **No blocker; no
   train-code change.** The scoring-phase peak (val and test float matrices, `:806-810`) does
   not depend on the train size.
3. **Memory projection.** 031 L peaked at 6,216.9 MB (v4, disk); 031's M5 = 6,626.9 MB adds the
   labels that grow with the train set. Three `PoseImageDataset` manifests (train, val, test)
   added about 346 MB over the import baseline on v4 (measured read-only for this spec:
   490 → 836 MB); v5's manifest is about twice v4's (217,600 samples), so about +350 MB more.
   **Projected P48v5 peak about 7.0 GB.** The `pose-errors` cross run on v4 (P48v5 on v4 test,
   val and train with 102,400 images in memory) is like P48's own analysis: 6,181.3 MB.
4. **`pose-errors` on v5's train split does not fit** (031 lead ruling 6). `run_pose_errors`
   calls `load_split(datasets[s], cfg.batch_size, joints=True)` without `images_to`
   (`src/strike_a_pose/eval/pose_errors.py:355`): 204,800 × 49,152 bytes = 10.07 GB of uint8 in
   memory, plus about 1 GB of interpreter, model, manifests and labels: about 11–12 GB against
   15.5 GB available idle, leaving no room for the guard (+2 GB) or the page cache. It converts
   only per batch to float (`predict_joints`, `:88-98`), so it is "only" the uint8 split.
5. **Label arrays scale linearly and stay small**: `pose_index`, `joints_world`, the targets,
   the train-fit predictions: under 0.5 GB together at n = 204,800 (finding 2).
6. **Split mechanism.** `extend_split(base_split, manifest)` (`src/strike_a_pose/data/superset.py`)
   takes any base split (v4's is itself `superset-v1`), keeps its val and test lists and puts
   the base train poses plus every new pose in train; `load_split` / `check_split_for` check
   keys, manifest content hash and coverage, not `algorithm` or `fractions`. v5's split is a
   small JSON (about 0.33 MB; v4's is 0.18 MB), committed like v4's (029 lead ruling 8; in 029
   it was committed between tasks, `adca4e0`). v4's train is a subset of v5's by construction;
   C0 checks it (`split_match.train`, `base_poses_kept`).
7. **One existing test would fail after the results commit.**
   `tests/test_longrun030_files.py::test_no_code_change_030` runs `git diff --quiet 61946c8 --
   … splits/`; a committed `splits/smpl_proc_v5.json` is a difference. Block B adds the
   pathspec `":(exclude)splits/smpl_proc_v5.json"` (pathspec only, test name unchanged).

## Design decisions (designer, with reasons)

1. **Equal steps: 15 epochs on v5 = 48,000 steps, P48's budget** (lead ruling, as 029 did for
   P24 against S30). Same LR at every step, same initialisation; one lever (variety) changes.
2. **27,200 generated poses (25,600 train)** (settled context, doubt 1): an exact doubling of
   P48's train poses and a whole number of epochs at equal steps.
3. **Superset, not a new split**: v4's (= v3's) val and test poses stay; P48v5 is scored on the
   test images of every 025–031 number; P48's records are directly comparable.
4. **`pose-errors` on v5's train split is skipped (option a); no code change.** G uses the
   trainer's own disk-backed train fit (finding 2), as 026–030 did (`train_fit.pose_head`).
   For the descriptive "fit on the shared images" (D1), P48v5 is scored on v4's train split
   (P48's own 102,400 images, in memory, 6.2 GB as measured for P48's analysis); the new-pose fit
   follows from `n_all · e_all − n_v4 · e_v4`. What is lost: the per-joint / per-view / axis
   breakdown of P48v5 on its own 204,800 images, and the harness cross-check (X0) of the
   trainer's own train fit for this one run. Both earlier runs showed the two code paths agree
   exactly (P24 48.9917, P48 38.5110: `predict_joints` mirrors `pose_head_scores`). Option (b),
   for the lead: `pose_errors.py` passes `images_to=<analysis run dir>/train_images.u8` to
   `load_split` (eval code only; the trainer, the guard base and `uv.lock` untouched; about 5
   lines, a fixture test that the records are byte-equal with and without it, about 10 GB of
   transient disk and about 9 min per run). Not proposed: it adds code to buy a descriptive
   breakdown no rule needs.
5. **R0 before the generation.** Re-scoring P48 takes about 45 s; a changed environment then
   stops the queue before 63 min of rendering.
6. **No training-code change.** `src/strike_a_pose/train/`, `uv.lock`, `pyproject.toml` stay at
   `5020624` (guard in the queue, in the file test and in the existing tests); no change under
   `src/` at all. Files: two configs, one queue, one file test, one pathspec in an existing test.
7. **Memory guard 9,728 MB** (as 030 and 031): projected P48v5 peak about 7.0 GB + 2 GB,
   rounded up; the v4 cross analysis measured 6.2 GB on P48. **Disk guard 17,408 MB**: v5 about
   4.8 GB + the 9,600 MiB pack + about 2.5 GB headroom.
8. **Resume guard per launch** (`boot_id-$$`, 030 decision 5); four or more tasks expected.

## Clarifications

### Session 2026-12-21 (operator and lead frame; designer details)

- Q1 Branch `032-poses-v5` from `031-disk-loader` at `edccea5`; never `main`; no pull request.
- Q2 Dataset: `configs/smpl_proc_v5/generate.yaml` = `configs/smpl_proc_v4/generate.yaml` with
  `dataset_name: smpl_proc_v5` and `num_poses: 27200`; `strike-a-pose-data generate --config
  configs/smpl_proc_v5/generate.yaml --seed 0`; output `data/generated/smpl_proc_v5/` (never
  committed). If v4 is missing, the queue regenerates it first (030 pattern; it must pin the
  committed v4 split).
- Q3 Split: `strike-a-pose-data extend-split data/generated/smpl_proc_v5 --base-split
  splits/smpl_proc_v4.json --out splits/smpl_proc_v5.json`; committed (between tasks, or with the
  results; its SHA-256 is in P48v5's records).
- Q4 C0: `strike-a-pose-data check-superset --base-dir data/generated/smpl_proc_v4 --base-split
  splits/smpl_proc_v4.json --dir data/generated/smpl_proc_v5 --split splits/smpl_proc_v5.json
  --out data/superset032.json`, copied to the results as `superset_check.json`. Override file
  (lead only): `data/superset032.override`.
- Q5 Arm P48v5: `configs/smpl_proc_v5/ae_l128_direct_p48v5.yaml`, run name
  `ae-l128-direct-p48v5-smpl_proc_v5`.
- Q6 Analyses: `pose-errors-p48-repro032` (P48, splits test val; R0), `pose-errors-p48v5`
  (P48v5, splits test val), `pose-errors-p48v5-on-v4` (P48v5, `--dataset-dir
  data/generated/smpl_proc_v4 --split-file splits/smpl_proc_v4.json --splits test val train`).
  Override file for R0 (lead only): `data/repro032.override`.
- Q7 Memory: MemAvailable ≥ 9,728 MB before every heavy launch; below it `QUEUE_INCOMPLETE`
  (another job's memory), never `MEMORY_STOP`. Disk: ≥ 17,408 MB free at every launch. Nothing
  else runs during the queue, tests included.
- Q8 Budget: about 7–8.5 h; **four tracked tasks of at most 2 h expected, at most six** (five at
  P48's slower epoch rate; one more for a regenerated v4). After a container rebuild, runbook
  steps 2–5 first in a task of their own (not counted).

## Pre-registered rules (fixed 2026-12-21, before any result)

Values: `metrics.json`, `pose_errors.json` and `superset032.json` numbers, mm, unrounded beyond
what the tools write, applied once. Margin **M = 4.2 mm**, noise unit **U = 2.09 mm** as in
025–031. Records: P48 test **53.1495**, val **54.6460**, train fit **38.5110**, **g(P48) =
14.6385**; P24 test 58.1753, val 59.9739, train fit 48.9917, g 9.1836; S30 test 65.6568, train
fit 43.8194, g 21.8374.

- **R0 (environment reproduces P48)**: `pose-errors-p48-repro032` test and val `plain_mm` equal
  53.1495 and 54.6460, A0 REPRODUCED, `a0_exact` true on both: **REPRODUCED**. Anything else:
  **NOT_REPRODUCED**; the queue stops before the v5 generation; only the lead writes
  `data/repro032.override`; then every verdict carries "provisional (environment differs)".
  P48's checkpoint gone, or v4's raw manifest no longer P48's: **not checked**, no label.
- **C0 (common test set)**, from `data/superset032.json`, as spec 029 C0 with base v4:
  **COMMON** if v5's split has exactly v4's test and val pose lists, v5's train poses are v4's
  train poses plus every new pose, v5's manifest equals v4's except `dataset_name` and
  `num_poses` (and `code`, `counts`, `samples`), and every test and val sample of v4 (12,800) is
  in v5 with the same id, `labels_sha256` and image and mask files of equal SHA-256 (recomputed).
  **NOT_COMMON** otherwise: the queue stops before training; only the lead writes
  `data/superset032.override`; then the rule value of P48v5 is its `pose-errors-p48v5-on-v4` test
  `plain_mm` and every verdict carries "rescored (C0 NOT_COMMON)". Descriptive: **SUPERSET**
  yes / no (v4's 102,400 train samples by `labels_sha256` and checksum entries). Because v4's
  val and test are v3's (029 C0 COMMON), COMMON here means the test images of every 025–031
  number.
- **X0 (harness)**: `pose-errors-p48v5` test and val, and `pose-errors-p48v5-on-v4` test and
  val (pose lists equal in both split files), REPRODUCED and exact. Any failure: every verdict
  carries "provisional (cross-scoring differs)". The cross run's train split has no recorded
  value (different set) and is not part of X0.
- **V (variety; the primary rule)**, ΔV = P48v5 test head − 53.1495:
  - **POSES_HELP** if ΔV ≤ −M (−4.2 mm);
  - **POSES_DO_NOT** if ΔV ≥ −U (−2.09 mm), positive values included (≥ +M is reported as "more
    poses hurt at equal steps");
  - **UNCLEAR** otherwise. P48v5 missing or aborted: **INCOMPLETE**.
- **G (generalisation gap)**, Δg = g(P48v5) − 14.6385, with g(P48v5) = P48v5 test head − P48v5
  train fit (`train_fit.pose_head.mpjpe_mm`, the trainer's own score on its 204,800 training
  images): **GAP_NARROWS** if Δg ≤ −M; **GAP_WIDENS** if Δg ≥ +M; **GAP_SIMILAR** otherwise.
  P48v5 missing: INCOMPLETE. Each gap is a model against its own training set (P48: 102,400
  images; P48v5: 204,800), as in 026–030.
- **D1 (descriptive: fit on P48's images)**: `pose-errors-p48v5-on-v4` train `plain_mm` (the
  102,400 images P48 trained on) against P48's 38.5110: Δfit₄ = that − 38.5110; reading fixed
  now: ≥ +M "P48v5 fits P48's poses worse (it saw them half as often)", ≤ −M "better",
  otherwise "about the same". P48v5's fit on the 12,800 new poses' 102,400 images:
  `(204,800 · e_all − 102,400 · e_v4) / 102,400` (only with SUPERSET yes).
- **D2 (descriptive: equal passes per pose)**: P48v5 − P24 on test, val, train fit and gap,
  label "15 passes per pose each; twice the poses and twice the steps".
- **D3 (descriptive: second doubling against the first)**: ΔV and Δg beside 029's first
  doubling at 24,000 steps (ΔV −7.4815, Δg −12.6538). No rule.
- **D4 (descriptive: where the error moved)**: `pose-errors-p48v5` test against P48's 030
  analysis test (`docs/results/030-long-run-v4/pose-errors-p48-20261221T021553Z/`): plain,
  mirror gain, flip fraction, view spread with worst and best views, axis minus diagonal, depth
  excess with the three oracle gains, axis RMS, the five largest joints, per-joint change. Train
  side, labelled "on P48's 102,400 training images, not P48v5's own": the cross run's train
  split against P48's own train analysis. Module labels descriptive only; any DEPTH label carries
  "A3 is a new, uncalibrated metric".
- **D5 (descriptive)**: val head P48v5 vs P48 (54.6460); final `train_pose` vs P48's
  0.032865393; `train_pose` at equal steps (P48v5 epoch k vs P48 epoch 2k, both at step 3,200 k).
  The LR is equal at every step (same 48,000-step cosine); the results script checks it.
- **D6 (descriptive: the pose × steps grid, extending 030 D5)**: test head / train fit / gap for
  6,400, 12,800 and 25,600 train poses at 24,000 and 48,000 steps: S30 (6,400, 24,000), P24
  (12,800, 24,000), P48 (12,800, 48,000), P48v5 (25,600, 48,000); cells 6,400 at 48,000 and
  25,600 at 24,000 "not run".
- **D7 (descriptive: projections against measurement)**: P48v5 peak RSS against 031's M5
  (6,626.9 MB) and this spec's 7.0 GB; mean `epoch_s` against 031 D1 (1,184–1,198 s); pack per
  session against about 250 s; v5 generation wall against 63 min.

### Decision table (fixed now; the README copies the row that fires; every row is a proposal to the operator)

| V | G | Proposed next |
|---|---|---|
| POSES_HELP | GAP_NARROWS or GAP_SIMILAR | **Variety still pays at the long horizon.** Proposal A: **carry to the kept model**, the VAE control recipe (021 V1: 128-d, β 0.1, head λ 0.03) on v5 at 48,000 steps with the disk loader, seed 0 (about 6–7 h, four or five tasks), against P48v5: the 028 fired row, postponed three times, now at the best arm D setting. Proposal B: **the horizon on v5**, P48v5 at 30 epochs = 96,000 steps (about 10.5–11 h, six or seven tasks), against P48v5. |
| POSES_HELP | GAP_WIDENS | **Variety helps but memorisation grows anyway.** Proposal: a regularisation arm at the same budget (opt-in `shift_px` image shifts, already in the trainer) on v5 at 48,000 steps against P48v5; a v6 superset (51,200 train poses) is not proposed: its generation (about 2.1 h) exceeds one task without a resumable generator, and its pack (19,200 MiB) needs a disk check. |
| POSES_DO_NOT | GAP_NARROWS | **Capacity at the long horizon** (suspect 3): the larger set closed the gap but is under-fitted. Arm D with a 256-d latent and a wider encoder on v5 at 48,000 steps, against P48v5. |
| POSES_DO_NOT | GAP_SIMILAR or GAP_WIDENS | **Data is no longer the lever at 48,000 steps.** Proposal: carry to the kept model on v4 (the 030 row 1: VAE control recipe at 48,000 steps, against P48), or capacity as in the row above; the operator chooses. |
| UNCLEAR | any | **A seed range first.** Proposal A: seed 1 of P24 with the disk loader (about 2.5 h, two tasks), the first long-horizon seed range, then decide. Proposal B: seed 1 of P48v5 and of P48 (about 6.5 h + 6 h, about eight tasks). |
| INCOMPLETE | any | Relaunch the queue (it resumes); decide nothing on the analyses alone. |

C0 NOT_COMMON or R0 NOT_REPRODUCED with the lead's go-ahead, or X0 failing: the rows apply to the
labelled values; fix the cause before the next slice.

### What each outcome says (stated now)

- POSES_HELP: at 48,000 steps the model still gains from new poses; the gap P48 reopened was
  partly a shortage of variety, as on v3 in 029.
- POSES_DO_NOT: a second doubling at equal steps does not lower test error. With G NARROWS the
  model fits the larger set worse by about as much as it generalises better (capacity or passes
  per pose); with G SIMILAR or WIDENS the remaining error is not a pose shortage of this kind.
- GAP_NARROWS with POSES_HELP: the textbook data effect again, variety trades fit for
  generalisation and wins.
- D1 says whether P48v5 lost fit on P48's own poses (seen half as often) or kept it; D3 whether
  the second doubling paid as much as the first.

### Expectation (designer, before any result; not a rule)

P48v5 test ≈ 46–50 mm (ΔV ≈ −3 to −7 mm: POSES_HELP more likely than UNCLEAR), train fit ≈ 41–46
mm (worse than P48's 38.51 mm: each pose seen half as often, as P24 against S30), gap ≈ 3–7 mm
(Δg ≈ −8 to −12 mm: GAP_NARROWS). D1: Δfit₄ ≈ +3 to +7 mm. D3: the second doubling pays less
than the first (|ΔV| below 7.48 mm). D4: hands and wrists still the largest joints; mirror gain
about 0.01 mm. D7: peak RSS 6.6–7.3 GB; mean epoch 1,150–1,450 s; generation 60–70 min. R0, C0
COMMON (SUPERSET yes), X0 REPRODUCED exact. Likely row: POSES_HELP with GAP_NARROWS. Nothing
depends on this.

### Limits (stated in the results README)

- One seed (0) for P48v5 and P48; U = 2.09 mm is the 10-epoch control's seed range, never
  measured at 24,000 or 48,000 steps.
- One draw of new poses (the sampler's poses 14400–27199 of seed 0).
- Equal steps means each pose is seen half as often as in P48; the slice measures "twice the
  poses at the same compute", not "at the same passes per pose" (D2 shows the latter
  descriptively, with steps doubled).
- The pose standardisation is fitted on the arm's own train poses (part of "more data").
- P48 ran with the in-memory loader at `d16a744`, P48v5 with the disk loader at `5020624`; 031
  showed the two bit-identical for this recipe (P24, one seed), not for this run.
- The two gaps are measured on different training sets (102,400 and 204,800 images); D1 gives
  the same-images comparison. P48v5's own train fit is the trainer's score only; its
  `pose-errors` breakdown on the 204,800 images is not computed (design decision 4).
- Arm D (pose-only, λ 10,000), not the VAE the project keeps.
- Synthetic data only (mean body shape, 8 ring cameras at height 0, no jitter); test set 800
  poses × 8 views, the same as every 025–031 number.
- The pose-errors depth excess (A3) stays uncalibrated; D4 is descriptive.

## Designer doubts (for the lead to rule on)

1. **27,200 generated poses, not 28,800.** The brief's 28,800 contradicts its own 25,600 train
   poses and 3,200 steps per epoch; 28,800 would give 27,200 train poses and no whole-epoch
   equal-step run. The recorded scope (25,600 train) needs 27,200. Accept?
2. **Generation cost.** The generator renders all 27,200 poses (about 63 min), not only the
   12,800 new ones; reusing v4's files would need a generator change and a new equality check.
   Accepted as one idempotent queue step (redone with `--overwrite` if killed). Accept?
3. **Skip `pose-errors` on v5's train split (option a)**, G from the trainer's own disk-backed
   train fit, D1 from P48v5 on P48's train images. Option (b) (eval-side `images_to`, about 5
   lines and a test, no train change) is available if the lead wants the breakdown. Accept (a)?
4. **R0 before generation** (saves an hour on a changed environment). Accept?
5. **Task cap six, four expected.** Four at 031's epoch rate (about 1,190 s), five at P48's
   in-memory rate (about 1,400 s), one more for a regenerated v4. The operator's session must stay
   active for about 8–9 h.
6. **Split commit between tasks** (as 029 did at `adca4e0`), so sessions 2+ record a commit that
   holds the split; or with the results only (029 lead ruling 8). Proposed: between tasks, only
   when C0 is COMMON.
7. **Existing-test pathspec** (finding 7): `":(exclude)splits/smpl_proc_v5.json"` added to
   `test_no_code_change_030`, the only edit to an existing test. Accept?
8. **Next-step rows are proposals**; several rows offer two options for the operator.
9. **Arm name P48v5** (not "Q48", which reads like 026's Q25 / Q50 pose-fraction arms).

## Lead review

Pending (before any file or result).

## Functional requirements

- FR-001 Configs `configs/smpl_proc_v5/generate.yaml` and
  `configs/smpl_proc_v5/ae_l128_direct_p48v5.yaml` (plan.md "Configs").
- FR-002 Queue `docs/campaign-scripts/poses032_queue.sh` (plan.md, full text).
- FR-003 No change under `src/`; training code and dependencies identical to `5020624`
  (`src/strike_a_pose/train`, `uv.lock`, `pyproject.toml`); no change to existing configs,
  campaign scripts or `splits/smpl_proc_v4.json`; no new dependency.
- FR-004 Test `tests/test_poses032_files.py` (tasks.md), including the queue-equals-plan check;
  the one pathspec in `tests/test_longrun030_files.py` (finding 7).
- FR-005 `splits/smpl_proc_v5.json`, written by the queue, committed (doubt 6).
- FR-006 Results `docs/results/032-poses-v5/` (records only, no `.pt`, no pack file): README
  applying R0, C0, X0, V, G, D1–D7 and the decision table, with limits, expectation vs outcome
  and an **ELI5** section; roadmap bullet; ledger rows (P48v5 in the long-horizon arm D group);
  handoff note.

## ELI5

The model learns to read a body pose from a silhouette picture. Last time we gave it twice as
many different poses and it got clearly better; then we let it practise twice as long and it got
better again, but it also began to memorise its practice pictures (its error on them fell much
faster than on new ones). The new loader from the previous slice lets the computer hold twice as
many practice pictures, so now we make a new set with twice as many different poses again
(25,600 instead of 12,800), keeping exactly the same test pictures, and practise for exactly the
same number of steps as the last run. Then only one thing changes: how many different poses the
model sees. If its error on the test pictures falls by at least 4.2 mm, more poses still help;
if the gap between practice and test pictures shrinks, it memorises less. We first check that the
old model still scores exactly what it did and that the test pictures are byte for byte the same,
so the numbers can be compared. It is one run per setting, so a result is a strong hint, not a
proof. What to do next is a proposal; the operator decides.

## Lead rulings (2026-12-21, before any result)

1. `smpl_proc_v5` has 27,200 poses (12,800 new), giving 25,600 train poses and 3,200 steps per
   epoch; the 28,800 figure in the brief was an arithmetic slip.
2. Full regeneration of every pose (about 63 min) as one idempotent queue step is accepted.
3. Option (a): no `pose-errors` run on v5's train split; G uses the trainer's own train fit. The
   lost own-train breakdown is stated as a limit in the README.
4. R0 runs before generation.
5. Task cap 6, 4 expected.
6. The lead commits `splits/smpl_proc_v5.json` between tasks, only once C0 reads COMMON.
7. The pathspec edit to the existing 030 files test is accepted.
8. Decision rows are proposals put to the operator.
9. The arm is named P48v5.
