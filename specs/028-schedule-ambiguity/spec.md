# Feature Specification: Schedule and ambiguity

**Feature Branch**: `028-schedule-ambiguity` (stacked on `026-pose-limit` at `73698f3`, which
holds merged slices 026 and 027)
**Created**: 2026-12-20
**Status**: Design by the slice designer; scope fixed by the operator and the lead 2026-12-20.
Every rule below is pre-registered before any result.
**Input**: at 8,000 optimizer steps the pose-only arm D reads test pose at 79.06 mm (026 arm R,
seed 0; 3-seed mean 78.96 mm), and it is already 68.88 mm off on its **own training images**
(026 D2). Of suspects 3 to 5 left open by 026 (bottleneck, schedule, ambiguity), this slice
tests schedule (4) with one longer run and ambiguity (5) with a no-training analysis of the
existing checkpoint.

## Why this slice, and not the row that fired in 026

The 026 decision table fired the row "More poses" (S1 POSES_MATTER, S2 HEAD_DOES_NOT): generate
`smpl_proc_v4` with 16,000 poses and retrain. The operator chose "Longer training" instead
(question card, 2026-12-20). This is a deliberate departure from a pre-registered table, so the
reasons are recorded here:

1. **The forecast gain from more poses is small.** 026 D1 (descriptive): with the measured
   decrements (+9.86 mm when halving, +48.79 mm when quartering; ratio 0.253) the predicted gain
   from doubling to 12,800 train poses is about **2.5 mm**, below the 4.2 mm margin M that every
   rule of 025 and 026 uses. The 026 lead review already noted that S1 measures the cost of
   halving and that "more poses would help" is an inference.
2. **Most of the error is fit error.** R's train fit is **68.88 mm** against 79.06 mm on test
   (gap g = 10.18 mm). More poses can at best close the gap; 68.88 mm of the 79 mm is present on
   images the model trained on, which points at the schedule, at what the latent holds, or at
   ambiguity.
3. **The schedule has direct evidence.** The same VAE model reads 79.40 mm after 10 epochs and
   64.8 mm after 60 epochs (ledger; handoff trap 1); the plain AE + head L2 reads 64.7 mm at
   60 epochs. That is about 15 mm for six times the steps, on other models than arm D.

The "More poses" row is not cancelled; the decision table below says when it comes back.

## What is measured

1. **Arm S30 (schedule).** Arm D recipe, exactly as `configs/smpl_proc_v3/ae_l128_direct_ref026.yaml`
   (plain AE, 128-d latent, pose weight 10,000, `select_weights: final`, seed 0, all 6,400 train
   poses, head 256 × 256, `score_train_pose: true`), at **30 epochs = 24,000 optimizer steps**,
   cosine LR from 1e-3 to 0 over the 30 epochs. The only config changes are `run_name` and
   `epochs`.
2. **Ambiguity analysis (no training).** A new eval subcommand re-scores the pose head of a
   finished run on test (and train) and breaks the error down: by camera view, by joint, with a
   left–right **mirror-tolerant** error, a label-swap-tolerant error, and a camera-frame axis
   decomposition (how much of the error lies along the camera's depth axis). It runs on arm R's
   checkpoint (026, 10 epochs) for the rules, and on S30's checkpoint for a descriptive
   comparison. CPU, minutes.

## Settled context (verified 2026-12-20)

- **Target.** The head predicts `joints_world` (`POSE_TARGET`): the 24 SMPL joints in the world
  frame, made root-relative (`root_relative`: minus joint 0, the pelvis). The score is
  `mpjpe` (`src/strike_a_pose/eval/metrics.py`): per sample, the mean over the 24 joints of the
  Euclidean distance after subtracting each pose's root, averaged over samples, × 1000 (mm). The
  pelvis contributes 0. Code: `pose_head_scores` in `src/strike_a_pose/train/trainer.py`.
- **Root orientation is zero.** Procedural poses (`src/strike_a_pose/datagen/procedural.py`) keep
  the pelvis rotation at zero, so every body faces the same way in the world frame and the world
  frame is the body frame. The body's left is world **+x**: in the test poses `left_hip` sits at
  x = +0.0695 m in every pose. So the target does not depend on the camera: the head must work
  out the view from the image to report the pose.
- **Cameras.** `smpl_proc_v3` has one fixed ring of 8 cameras (`RING8_NAMES`: `Front_0`,
  `FrontRight_45`, `Right_90`, `BackRight_135`, `Back_180`, `BackLeft_225`, `Left_270`,
  `FrontLeft_315`; yaw 0 to 315 in steps of 45 degrees), distance 3.5 m, height 0, focal 320 px,
  **no camera jitter** (the manifest config has no `camera_jitter` key) and mean body shape. A
  sample's camera is the suffix of its sample id (`parse_sample_id`), its index the position of
  that name in the manifest's `cameras` list, and its world-to-camera rotation `R` (OpenCV: camera
  x right, y down, z forward, i.e. depth) is the manifest's `cameras[k]["R"]`. Test = 800 poses ×
  8 views = 6,400 samples; every test pose appears in all 8 views.
- **Images.** Grey flat-shaded body on black, light at the camera (`render.py`: shade
  `|n · v|`, 162 grey levels in a sample image). Not a binary silhouette: occlusion order and
  shading carry some depth and facing cues, so the symmetries below are near-ambiguities, not
  exact ones.
- **Joint names** (`SMPL24_JOINT_NAMES`): 24 names; 18 come in `left_*` / `right_*` pairs and 6
  are unpaired (`pelvis`, `spine1`, `spine2`, `spine3`, `neck`, `head`). Swapping each `left_` and
  `right_` prefix gives the permutation
  π = (0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14, 13, 15, 17, 16, 19, 18, 21, 20, 23, 22).
- **The checkpoint reproduces the record.** Checked once before this spec was written, as a
  reproduction check only: rebuilding R's model and head from
  `runs/ae-l128-direct-ref026-smpl_proc_v3-20261220T055754Z/checkpoint.pt` (epoch 10; model moved
  to `channels_last` as the trainer does; batch 64) gives a plain test MPJPE of 79.06106489 mm,
  which rounds to the stored 79.0611. Only that one number was computed; no breakdown, view,
  mirror or axis number was looked at before the rules below were fixed. Wall time 23 s for the
  6,400 test images.
- **Resume and the cosine schedule.** The scheduler is `LambdaLR` with horizon
  `cfg.epochs × steps_per_epoch` (24,000 for S30), rebuilt from the config on resume; its step
  counter, the optimizer, the data-order generator and the model are restored from
  `checkpoint.pt` after every epoch. Existing tests show a resumed run equals an uninterrupted
  one (`tests/test_train.py::test_resume_equals_uninterrupted`,
  `tests/test_train_pose.py::test_pose_resume_equals_uninterrupted`,
  `tests/test_train_pose_limit.py::test_wide_head_resume_equals_uninterrupted`), and 026 resumed
  Q50 and Q25 across tracked tasks. So S30 can span two 2-hour tasks with no change to its
  numbers.
- **Related record.** A frozen-latent probe on the recon-only v3 AE classified the camera
  (8 ways) with accuracy 0.981 / 0.983 (val / test; `docs/results/smpl-campaign-015/README.md`).
  Another model, but it suggests the view is mostly readable from these images.

## Ambiguity definitions (fixed now)

Notation: `p`, `t` are predicted and true joints `[n, 24, 3]` in metres, float64, each made
root-relative (minus its own joint 0). `mean` without index runs over samples and joints.

- **Joint error** `e[i, j] = ‖p[i, j] − t[i, j]‖`. **Plain** error = `float(mpjpe(p, t).mean() * 1000)`,
  the exact formula of `pose_head_scores`.
- **Mirror** `Mir(t) = t[:, π] · diag(−1, 1, 1)`: reflect the body's lateral axis (world x) and
  swap the left / right labels. It maps a valid body to the valid left–right mirrored body.
  Why this is the natural confusion for this target: (a) **front / back views**: the `Back_180`
  image of a body P is exactly the `Front_0` image of P rotated by 180 degrees; reflecting that in
  depth (a near-ambiguity) gives the `Front_0` image of `Mir(P)` (labels do not show in pixels).
  So a head that mistakes a back view for a front view outputs about `Mir(P)`. (b) **side views**:
  from `Right_90` / `Left_270` the depth axis is world x, so the image of `Mir(P)` is the image of
  P reflected in depth (which arm is near and which far). (c) **diagonal views** have no such
  twin among valid bodies (the reflected body would be rotated by 90 degrees, never a target), so
  the mirror predicts tolerant gains at the four axis views (yaw a multiple of 90) and little at
  the four diagonal views. Imperfections: the SMPL neutral joint template is not exactly
  symmetric (rest pose: `Mir` moves the joints by 5.4 mm on average, 13.6 mm at most), and the
  procedural angle ranges are not exactly mirror-symmetric (for example ankle z in [−25, 30)).
- **Mirror-tolerant** error: per sample `a[i] = mean_j e[i, j]`, `b[i] = mean_j ‖p[i, j] − Mir(t)[i, j]‖`;
  tolerant = `1000 · mean_i min(a[i], b[i])`; **mirror gain** = plain − tolerant (≥ 0);
  **flip fraction** = share of samples with `b[i] < a[i]`.
- **Label-swap-tolerant** error (descriptive only): the same with `Swap(t) = t[:, π]` (labels
  swapped, positions kept). For a body-frame target with a fixed facing direction a pure label
  swap puts each left joint on the body's right side, which no target ever does, so a gain here
  is not expected; it is reported because "swap" is the usual image-frame definition.
- **Camera-frame axis decomposition.** For sample i with camera k, `c[i, j] = R_k (p[i, j] − t[i, j])`
  (both root-relative, so the root drops out); components `image_x`, `image_y`, `depth` =
  `c[..., 0]`, `c[..., 1]`, `c[..., 2]`. Per axis: RMS `1000 · sqrt(mean c_a²)`; **axis oracle**
  `O_a = 1000 · mean ‖c with component a set to 0‖` (the error if that one axis were perfect and
  nothing else changed); gain `G_a = 1000 · mean ‖c‖ − O_a`. **Depth excess**
  `X = G_depth − (G_image_x + G_image_y) / 2` (mm). For an error with no preferred direction
  X ≈ 0; X > 0 means the error lies along the camera's line of sight more than across it.
- **Why no global depth-flip-tolerant error.** A whole-body reflection along the camera's view
  axis is well defined (R is known), but (a) it turns the body's handedness (for `Front_0` the
  body would face backwards with its left side still at +x), which no training target ever has,
  so a regression head never commits to it and a tolerant minimum would measure nothing; (b) the
  real depth ambiguity of a single image is per limb (each limb forward or back, 2^k
  combinations), and a minimum over all combinations would forgive ordinary error too. The
  committed, valid-body form of the front / back and side depth confusions is `Mir` (above);
  the rest is measured without a twin model by the axis decomposition.
- **By view**: every quantity above restricted to the samples of one camera (800 on test); also
  the sample sd of `1000 · a[i]`. **View spread** = max − min of the 8 per-view plain errors.
  **Axis minus diagonal** = mean plain error of the 4 views with yaw a multiple of 90 minus that
  of the other 4.
- **By joint**: `1000 · mean_i e[i, j]` per joint name.
- **Model-free reference numbers** (depend on the data only): mirror distance
  `1000 · mean MPJPE(t, Mir(t))` and mirror midpoint error `1000 · mean MPJPE((t + Mir(t)) / 2, t)`,
  the error of a head that averages a pose and its mirror twin.

## Design decisions (designer, with reasons)

1. **One arm, seed 0.** S30 costs about 2.7 h of the 5 h budget and spans two tracked tasks.
   The schedule effect expected from the records (about 15 mm for 6× the steps on other models)
   is several times M, so one seed can decide it; an UNCLEAR outcome is ruled by the table (add
   seed 1). A second arm (20 epochs for a curve, or the VAE control at 30 epochs) would add
   1.9–2.8 h and a third or fourth task for a question the table can ask next. Not included.
2. **Same seed and recipe as R**, so S30 differs from R only in `epochs` (and through it the LR
   horizon, the step count and the number of passes). R's record is reused unchanged (026 R0:
   exact reproduction of 025 D seed 0 at the same training code).
3. **No training-code change.** The analysis is a new eval module and CLI subcommand that load a
   finished run's `checkpoint.pt`. `src/strike_a_pose/train/`, `uv.lock` and `pyproject.toml`
   stay identical to `d16a744` (the code R and Q50 / H / Q25 ran at), so
   `tests/test_fitted_prior.py::test_training_code_untouched` keeps passing and the queue checks
   the same. The new module imports `load_split`, `to_float` and `CL` from the trainer and copies
   the 12-line prediction loop of `pose_head_scores` rather than refactoring it.
4. **Analysis on train as well as test.** Train costs about 3 min and 2.5 GB; it tells whether the
   68.88 mm train fit is itself ambiguity (descriptive D4). Rules use test only.
5. **Command-line arguments, no YAML config.** The analysis has four inputs (the run dir, the
   splits, run root, run name) and every other value comes from the run's own `config.yaml`,
   `metrics.json` and the dataset manifest; the effective arguments are written to the output
   `config.yaml`. (027 used a YAML config because it had about 20 knobs.)
6. **The queue runs everything**, in order: R (trained only if missing, e.g. after a container
   rebuild), the analysis on R, S30, the analysis on S30. The analysis runs only when no trainer
   is running (memory and the 6× slowdown seen when 027's tests shared the cores with 026 R).

## Clarifications

### Session 2026-12-20 (operator and lead frame; designer details)

- Q1 Branch `028-schedule-ambiguity` from `026-pose-limit` at `73698f3`; never `main`; no pull
  request.
- Q2 Arm S30: `configs/smpl_proc_v3/ae_l128_direct_e30.yaml`, run name
  `ae-l128-direct-e30-smpl_proc_v3`; = `ae_l128_direct_ref026.yaml` with `epochs: 30`. Train
  51,200 images, batch 64: 800 steps per epoch, 24,000 steps, cosine horizon 24,000. Expected
  about 2.7 h (30 × ≈ 300–310 s per epoch measured in 026 R epochs 2–10, plus ≈ 9 min of load,
  train fit and scoring).
- Q3 Analysis: subcommand `strike-a-pose-eval pose-errors --run-dir <training run>`, output run
  dirs `runs/pose-errors-ref026-<stamp>/` (on R) and `runs/pose-errors-e30-<stamp>/` (on S30),
  each with `config.yaml`, `run_info.json`, `pose_errors.json`.
- Q4 Checkpoints are ephemeral. R's checkpoint is in `runs/` now. If the container was rebuilt
  (no `runs/`), runbook steps 2–5 first (SMPL file, dataset, anchor; about 50 min, no training
  budget), then the queue retrains R from `ae_l128_direct_ref026.yaml` (10 epochs, about 60 min;
  026 showed this recipe reproduces exactly on this machine) before analysing it. The rebuilt R
  is checked against the record (rule A0, part "R identity").
- Q5 Budget: S30 about 2.7 h of new training (+ about 1 h for R only after a rebuild), at most
  about 5 h: two tracked tasks of at most 2 h expected (three after a rebuild), at most four.
- Q6 Memory: the queue's preflight runs before every trainer and analysis launch and needs
  MemAvailable ≥ 8,192 MB (peak RSS of a 10-epoch arm D run 6.05–6.17 GB in 026, + 2 GB
  headroom on the 15 GB machine); below it the queue stops with `QUEUE_INCOMPLETE` (memory held
  by another job), never `MEMORY_STOP`. Nothing else runs during the queue: no tests, no other
  job (026 R epoch 1 took 1,915 s instead of about 300 s while 027's test suite ran).

## Pre-registered rules (fixed 2026-12-20, before any result)

Values: `metrics.json` and `pose_errors.json` numbers in mm. Rules are applied once,
mechanically, on unrounded values (the module computes A0–A3 before rounding; the results script
recomputes them from the stored 6-significant-digit values and reports any disagreement; the
module's label governs). Margin **M = 4.2 mm** and noise unit **U = 2.09 mm** as in 025 / 026.
Records: R (026) test head **79.0611**, train fit **68.8784**; D seeds 0 / 1 / 2 (025) test head
79.0611 / 79.5512 / 78.2811, mean **D̄ = 78.9645**.

- **A0 (analysis reproduces the record).** For each analysed run and each split with a recorded
  value (test: `splits.test.pose_head.mpjpe_mm`; train: `train_fit.pose_head.mpjpe_mm`):
  **REPRODUCED** if |plain − recorded| ≤ **0.01 mm** for every such split, else
  **NOT_REPRODUCED**. Also report **exact** = `round_sig(plain, 6) == recorded`. NOT_REPRODUCED
  on a run: no A1–A3 verdict for it ("not applied: harness"), and the README says so first.
  **R identity** (only if the analysed R is not the 026 record, i.e. R was retrained after a
  rebuild): its test head vs 79.0611: identical within 1.0 mm (as 026 R0) or the R-based verdicts
  carry the label "provisional (R retrained, not reproduced)".
- **S (schedule; horizon comparison)**, ΔS = S30 test head − D̄:
  - **HORIZON_HELPS** if ΔS ≤ −M (−4.2 mm);
  - **HORIZON_DOES_NOT** if ΔS ≥ −U (−2.09 mm), positive values included;
  - **UNCLEAR** otherwise. S30 missing or aborted: **INCOMPLETE**.
  This compares a 30-epoch run with 10-epoch runs **on purpose**: the slice's question is what a
  3× longer horizon does to the same recipe and seed. It is a horizon comparison, not an
  equal-budget comparison of two models, and the standing rule "10-epoch and 60-epoch numbers
  are never compared" (which guards model comparisons against mixed horizons) is not relaxed for
  anything else: S30 does not enter the 10-epoch ledger table, and no other model is compared
  with S30. ΔS vs R alone (S30 − 79.0611) is reported beside it.
- **A1 (mirror ambiguity)**, on R's test analysis: mirror gain Δmir = plain − mirror-tolerant:
  - **MIRROR_MATERIAL** if Δmir ≥ M;
  - **MIRROR_MINOR** if Δmir ≤ U;
  - **UNCLEAR** otherwise.
- **A2 (view dependence)**, on R's test analysis: view spread V = max − min of the 8 per-view
  plain errors:
  - **VIEW_DEPENDENT** if V ≥ **2M = 8.4 mm**;
  - **VIEW_FLAT** if V ≤ **M = 4.2 mm**;
  - **UNCLEAR** otherwise.
  Cut points doubled from (M, U): V is a max − min over 8 means, which is positive even with no
  view effect. With a per-sample sd near 30 mm (an assumption) each per-view mean has a standard
  error near 1.1 mm and the expected range of 8 such means is about 2.85 × 1.1 ≈ 3 mm, so U and M
  would sit at or near the no-effect value. The module reports each view's sd; if
  2.85 × (largest sd) / √800 > M, the README flags A2 as within noise whatever its label.
- **A3 (depth)**, on R's test analysis: depth excess X:
  - **DEPTH_MATERIAL** if X ≥ M;
  - **DEPTH_MINOR** if X ≤ U;
  - **UNCLEAR** otherwise.
- **D3 (descriptive: fit or generalisation)**, S30 vs R: Δfit = S30 train fit − 68.8784;
  g(S30) = S30 test − S30 train fit; Δg = g(S30) − 10.1827 (g(R)). Reading fixed now: Δg ≥ M
  "gain is fit; the gap widened: S30 fits its own images better than new ones, so data (026's
  lever) matters more at the longer horizon"; Δg ≤ −M "the gap shrank"; otherwise "gain is fit
  at about the same gap". Reported whatever S says.
- **D4 (descriptive)**: the A1–A3 quantities on R's train analysis (is the 68.88 mm train fit
  itself mirror or depth error?) and on S30's test and train analyses (does the ambiguity share
  shrink with the horizon?). Also descriptive: per-joint errors, flip fraction by view, mirror
  gain at the axis views vs the diagonal views (the mirror account predicts the axis views), the
  label-swap gain, the model-free mirror numbers, and the axis RMS by view.

AMB (used by the table) = **YES** if A1 = MIRROR_MATERIAL or A3 = DEPTH_MATERIAL; **NO** if
A1 = MIRROR_MINOR and A3 = DEPTH_MINOR; **UNCLEAR** otherwise. A2 does not enter the table; it
says where the error sits and is read with the mirror account (axis views vs diagonals).

### Decision table (fixed now; the README copies the row that fires)

| S | AMB | D3 | Next slice |
|---|---|---|---|
| HORIZON_HELPS | NO or UNCLEAR | gap did not widen (Δg < M) | **Longer still**: arm D at 60 epochs (48,000 steps, ≈ 5.2 h, three chained tasks, the resume pattern proven by S30) to find where the horizon gain stops; the VAE control follows at the chosen horizon. |
| HORIZON_HELPS | NO or UNCLEAR | gap widened (Δg ≥ M) | **More poses at the long horizon** (the 026 row, moved): `smpl_proc_v4` with 16,000 poses (new split, anchor), arm D at 24,000 steps (15 epochs) against S30. |
| HORIZON_HELPS | YES | any | **Long schedule plus an honest metric**: carry the 30-epoch horizon to the VAE control (seed 0, ≈ 2.8 h) and report the mirror-tolerant error and depth excess next to plain MPJPE in every pose result from then on; the ambiguous share is a floor no schedule removes. |
| HORIZON_DOES_NOT | YES | any | **Ambiguity is the floor at this input**: stop changing the model to chase head error. Operator chooses: a two-view input slice (two ring cameras per sample) or moving to D4 (new goal). |
| HORIZON_DOES_NOT | NO or UNCLEAR | any | **Capacity** (suspect 3): arm D with a 256-d latent and a wider encoder at 10 epochs against R, analysed with `pose-errors`. |
| UNCLEAR | any | any | Add S30 seed 1 (≈ 2.7 h, two tasks) before deciding. |
| INCOMPLETE | any | any | Relaunch the queue (it resumes); decide nothing on the analysis alone. |

A0 NOT_REPRODUCED on R: AMB is "not applied"; read the rows with AMB = UNCLEAR and fix the
analysis before the next slice.

### What each outcome says about suspects 3–5 (stated now)

- HORIZON_HELPS: part of the 79 mm is the short schedule (suspect 4), for arm D itself, not only
  for the 60-epoch models of other slices. Whether the gain is fit or generalisation is D3.
- HORIZON_DOES_NOT: 3× the steps do not lower arm D's error; with 026's train fit (68.88 mm)
  the head cannot fit its own images better with more steps either (D3 shows it), so the limit
  is in what one image holds (5) or in the encoder (3).
- AMB YES: a measurable share of the error is the image's own ambiguity (mirror twin or depth);
  no model change at this input removes it. The A1 / A3 numbers bound that share for this
  checkpoint.
- AMB NO: the head rarely commits to the mirror twin and its error has no strong depth
  direction; the error is mostly not the classic single-image ambiguity, which points back at
  schedule (4) and capacity (3).
- A2 VIEW_DEPENDENT with the worst views at yaw 0 / 90 / 180 / 270: fits the mirror account;
  with the worst views on the diagonals: does not.

### Expectation (designer, before any result; not a rule)

S30 test head ≈ 69–73 mm (ΔS ≈ −6 to −10 mm: HORIZON_HELPS), train fit ≈ 52–60 mm, gap
≈ 12–18 mm (Δg near M). A1: mirror gain ≈ 0.5–3 mm, flip fraction ≤ 3 % (the probe read the
camera at 98 %): MIRROR_MINOR or UNCLEAR. A2: spread ≈ 5–12 mm. A3: depth excess ≈ 8–20 mm:
DEPTH_MATERIAL. Likely row: HORIZON_HELPS with AMB YES. Nothing depends on this.

### Limits (stated in the results README)

- One seed (0) for S30; a single-seed difference near M can be seed noise (U = 2.09 mm).
- S vs the 10-epoch record is a horizon comparison: the LR horizon, the number of steps and the
  number of passes over the data change together; the slice cannot say which of them matters.
- ΔS uses the 3-seed 10-epoch mean D̄; train fit and gap exist only for R (seed 0), so D3 is a
  single-seed pair.
- The ambiguity rules rest on one 10-epoch checkpoint (R, seed 0) of arm D (pose-only), not the
  VAE the project keeps; S30's analysis is descriptive.
- The images are flat-shaded grey bodies, not binary silhouettes: occlusion and shading break the
  exact symmetries, so the mirror and depth twins are near-ambiguities.
- The mirror map uses world x as the lateral axis, valid only because procedural poses keep the
  root orientation at zero; the SMPL neutral joint template is asymmetric by 5.4 mm on average at
  rest (13.6 mm at most) and the procedural angle ranges are not exactly mirror-symmetric, so
  `Mir(P)` is a near-twin.
- The tolerant minimum credits committed flips only. A head trained with a squared loss tends to
  average two near-twins; that shows as higher error in the views where twins exist (A2), not as
  a tolerant gain. The midpoint error (model-free) gives the size of that case.
- Axis-oracle errors are counterfactual ("this axis perfect, nothing else changed"), not errors
  any model achieves.
- A2's cut points rest on an assumed per-sample sd; the README checks it.
- Synthetic data only (`smpl_proc_v3`, mean body shape, 8 ring cameras at height 0, no jitter).

## Designer doubts (for the lead to rule on)

1. **Departure from the 026 table.** Recorded above as the operator's choice with reasons; the
   "More poses" row reappears in this table (HORIZON_HELPS, gap widened). Is that the right place
   for it, or should it also follow HORIZON_DOES_NOT?
2. **The standing rule on horizons.** Rule S compares 30 epochs with 10 epochs by design. I
   framed it as a horizon comparison and kept S30 out of the 10-epoch ledger table (it gets its
   own row group "30 epochs, arm D"). Does the lead accept that as consistent with the rule?
3. **Reference for S: D̄ (78.9645, 3 seeds) or R alone (79.0611, same seed).** I used D̄ like 026;
   the two differ by 0.1 mm, so the label can only differ if ΔS lands within 0.1 mm of a cut.
4. **No second arm.** Options left out: S20 (a 10 / 20 / 30 curve, +1.9 h) or the VAE control at
   30 epochs (+2.8 h). Both fit "about 5 h" only without an R rebuild.
5. **A2 cut points 2M / M instead of M / U**, argued from the max − min bias; the sd behind it is
   assumed (30 mm). Alternative: a paired bootstrap over poses, which adds code.
6. **A3 is my construction** (axis-oracle gains, excess over the in-plane mean). It is in mm and
   is 0 for direction-free error, but it is a new metric with no record to calibrate it.
7. **A1 and the averaging case.** The tolerant minimum cannot see a head that averages a pose and
   its twin. I added the model-free midpoint error and the axis-vs-diagonal comparison as
   descriptive lines, not a rule. A rule on "error closer to the midpoint than to the target"
   is possible but I could not find a clean cut point.
8. **Label-swap-tolerant error kept as descriptive only** (physically implausible for this
   target, argued above).
9. **The reproduction pre-check.** I computed R's plain test MPJPE once (79.06106489) to verify
   the loading path before writing the rules; nothing else. Acceptable under pre-registration?
10. **Analysis on the train split** (51,200 images, about 3 min, 2.5 GB) adds D4. Keep, or test only?
11. **No YAML config** for the analysis (decision 5), unlike 027.
12. **A0 tolerance 0.01 mm.** The stored values have 6 significant digits (0.0001 mm at 79 mm);
    0.01 mm allows for summation-order differences across thread counts. The pre-check was exact.
13. **The early-stop line of the S30 config** keeps the ref026 comment ("min_epochs 20 > 10
    epochs, the guard could never fire"), which no longer explains the value at 30 epochs; the
    value `null` is what is wanted (the run must reach its cosine horizon). Kept byte-identical so
    the file test stays "only `run_name` and `epochs` differ". Change the comment?

## Lead review 2026-12-20 (before any result)

Rules A0, S, A1–A3, D3, D4 and the decision table stand as written. Rulings on the doubts:

1. The "More poses" row stays where it is (HORIZON_HELPS with a widened gap). After
   HORIZON_DOES_NOT the 026 forecast (about 2.5 mm) still applies, so it does not return there.
2. Accepted. Rule S is a horizon comparison of one recipe and seed; the standing rule guards
   model comparisons across horizons and is unchanged. S30 stays out of the 10-epoch table.
3. Reference D̄ accepted; ΔS vs R alone is reported beside it.
4. One arm accepted.
5. A2 cut points 2M / M accepted, with the README noise flag. A2 does not enter the table.
6. A3 accepted as a new, uncalibrated metric. The README must say so beside any DEPTH verdict,
   and an AMB YES that rests on A3 alone is reported as "AMB YES (depth metric only)".
7. Accepted: the averaging case stays descriptive (midpoint error, axis vs diagonal views).
8. Accepted.
9. Accepted: one plain reproduction number that every rule assumes is not a result under test.
10. Keep the train split.
11. Accepted.
12. Accepted.
13. Keep the config comment byte-identical.

## Functional requirements

- FR-001 Module `src/strike_a_pose/eval/pose_errors.py` (plan.md): mirror permutation from the
  joint names, `Mir`, `Swap`, joint errors, the prediction loop, the breakdowns and A0–A3
  exactly as defined above; `run_pose_errors(run_dir, splits, run_root, run_name, argv, log)`.
  Refuses (`ConfigError`, nothing created) a run dir without `config.yaml`, `metrics.json` or
  `checkpoint.pt`; a run with `select_weights` other than `final` or whose checkpoint epoch is not
  `metrics.json` `selection.epoch`; a run without a pose head; a dataset whose manifest
  `pose_source` is not `procedural` or that has camera jitter; an unknown split. `DatasetError`
  when the dataset's raw manifest hash differs from the run's `metrics.json`.
- FR-002 CLI subcommand `pose-errors` in `src/strike_a_pose/eval/cli.py`: `--run-dir`
  (required), `--splits` (default `test train`), `--run-root` (default `runs`), `--run-name`
  (default `pose-errors`); prints the run dir, A0 and, for test, A1–A3 with their numbers; exit
  codes as the other subcommands (config 2, data 1, exists 4).
- FR-003 No change under `src/strike_a_pose/train/`, nor to `uv.lock` or `pyproject.toml`
  (identical to `d16a744`).
- FR-004 Config `configs/smpl_proc_v3/ae_l128_direct_e30.yaml` (S30).
- FR-005 Queue `docs/campaign-scripts/sched028_queue.sh` derived from `limit026_queue.sh`: lock,
  memory preflight before every launch (≥ 8,192 MB, else `QUEUE_INCOMPLETE`), no other trainer
  running, data / hash / anchor / configs / `src/` clean / training code = `d16a744` / SMPL
  preflight, `pose-errors` available, steps R → analysis R → S30 → analysis S30, resume per
  epoch, stale run dirs moved to `runs/stale028/`, two passes, terminal lines `QUEUE_DONE` /
  `QUEUE_INCOMPLETE` / `MEMORY_STOP`.
- FR-006 Tests `tests/test_pose_errors.py` and `tests/test_sched028_files.py` (tasks.md).
- FR-007 Results `docs/results/028-schedule-ambiguity/` (records only, no `.pt`): README applying
  A0, S, A1–A3, D3, D4 and the decision table, with limits, expectation vs outcome and an
  **ELI5** section; roadmap bullet; ledger rows (S30 in its own 30-epoch group); handoff note.
