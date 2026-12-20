# Feature Specification: Pose limit

**Feature Branch**: `026-pose-limit` (stacked on `025-direct-regression` at `5528474`)
**Created**: 2026-12-20
**Status**: Scope and budget fixed by the lead 2026-12-20; design by the slice orchestrator.
Every rule below is pre-registered before any result.
**Input**: at 10 epochs the test pose-head error is about 80 mm whatever the model: VAE control
80.65 mm (3 seeds, range 2.09 mm), plain AE + head 80.39 mm (1 seed), near pose-only arm D
78.96 mm (3 seeds, range 1.27 mm). Slice 025 showed that sharing the latent with reconstruction
is not the limit. What is? Suspects: (1) too few distinct training poses, (2) pose head too
small, (3) encoder / 128-d bottleneck, (4) short schedule, (5) the silhouette is ambiguous.
This slice tests (1) and (2) with compute and states what existing records and each outcome say
about (3) to (5).

## What slice 015 actually measured (suspect 1)

`configs/smpl_proc_v3/generate.yaml` says `num_poses: 8000  # 4x smpl_proc_v1: where the
more-poses gain saturates (spec 015)`. That comment states the **aim** of spec 015 ("to locate
where the more-poses gain saturates", spec 015 input (a)), not its finding. What was measured
(`docs/results/smpl-campaign-015/README.md`, "Pose-count curve" and grill point 7):

- Model: the **plain AE, reconstruction only** (no pose head), **60 epochs**, three different
  datasets (v1 / v2d / v3 = 2,000 / 4,000 / 8,000 poses, i.e. 1,600 / 3,200 / 6,400 train
  poses), each with its own val / test poses.
- Metrics: val image MSE 0.00218 / 0.00178 / 0.00158, and a **frozen-latent MLP probe**
  (trained after the fact on the recon-only latent) at 175 / 150 / 131 mm. Finding, verbatim:
  "Diminishing but not saturated." Decrements per doubling: 25 mm, then 19 mm.
- Grill point 7: v1 trained step-matched (240-epoch schedule, early-stopped at 41) memorised its
  1,600 poses (train MSE 38 % below val, val flat), so the v1 → v3 gain was pose count, not
  training length.

So 015 says: for a reconstruction-trained latent read by a probe, at 60 epochs, more poses
still helped at 6,400 train poses. It says nothing about the **jointly trained pose head** at
10 epochs, whose error (≈ 79 mm) is far below the probe's (131 mm) and may have a different
limit. It does not answer suspect 1 for the head; the run below is needed. Its curve is used as
a comparison for the reading (descriptive D1).

## Existing records that bear on the other suspects (no new compute)

- **Suspect 4 (schedule): strong evidence it matters.** The same V1 model reads pose at
  79.40 mm after 10 epochs and 64.8 mm (test) after 60 epochs (ledger; handoff trap 1). L2
  (plain AE + head, 60 epochs) 64.7 mm. Six times the steps buy about 15 mm. So part of the
  80 mm is the short schedule, and every number in this slice is "at 8,000 optimizer steps".
- **Suspect 3 (bottleneck): weak evidence it does not.** At 60 epochs with λ 0.03, the 64-d
  P2 reads 66.6 mm (test) and the 128-d L2 64.7 mm (`018`, `019` READMEs): doubling the latent
  bought about 2 mm. In arm D the 128 numbers serve 72 targets (60 active coordinates) alone.
  Encoder depth or width was never varied.
- **Suspect 2 (head): weak evidence it does not, for the reader's training.** A separately
  trained frozen-latent MLP probe (hidden 256 × 256 like the head, 100 epochs, weight decay
  picked on val) matches the jointly trained head within 0.3 mm (P2 66.6 / 66.6 mm, L2
  64.7 / 64.9 mm). Retraining the reader does not help; a **larger** reader was never tried.
- **Suspect 5 (ambiguity):** no record.

## Design decisions (orchestrator, with reasons)

1. **Base arm: D (plain AE, λ 10,000, `select_weights: final`), seed 0.** Reasons: (a) the
   question is what limits pose reading; arm D removes reconstruction and KL from the
   encoder's objective, so any effect of poses or head size acts on pose alone; (b) slice 025
   showed D and the VAE control equal within 4.2 mm, so a finding on D transfers to the joint
   model at that resolution; (c) D's seed range (1.27 mm) is the smaller one; (d) D scores its
   final epoch, while the VAE control selects by reconstruction val loss, which in a 40-epoch
   run on 1,600 poses could pick an earlier epoch for reasons unrelated to pose; (e) same cost
   as the control (the decoder still trains). Against: D is not the model the project keeps;
   accepted, because of (b).
2. **Fewer poses, compared at equal optimizer steps (8,000), not equal epochs.** At equal
   epochs the 25 % arm would take 2,000 steps, a quarter of the reference's, so a steep curve
   could just mean under-training: it confounds data with schedule, and the schedule is already
   known to matter (suspect 4). At equal steps the per-step cosine schedule is identical
   (horizon = 8,000 steps in every arm) and only the number of distinct poses differs. Cost:
   equal steps give no saving. The fewer-poses arms run 20 and 40 epochs, so they pay extra
   per-epoch val evaluations and cost about as much as a 10-epoch arm, or somewhat more. This
   departs from the lead's hint ("use the saving"); the total is still about four arms.
   Subsets are by **pose** (all 8 views of a kept pose), nested (25 % ⊂ 50 %), drawn once with
   a fixed subset seed 0. Val and test are unchanged.
3. **Code change: yes, small, opt-in, default bit-identical.** No config key exists for the
   head width (`POSE_HEAD_HIDDEN` is a constant) or for a train-pose subset (split files must
   cover every dataset pose, so a smaller split file is impossible without touching val / test).
   Three keys are added to `TrainConfig`, each defaulting to the pre-026 behaviour:
   `pose_head_hidden` (default `[256, 256]`), `train_pose_fraction` (default `1.0`) and
   `score_train_pose` (default `false`; a diagnostic, decision 5). About 40 lines in `src/`.
4. **Reference rerun R.** `src/` changes, so `git diff --quiet c5d962c HEAD -- src/ uv.lock
   pyproject.toml` fails and recorded runs cannot be reused unchecked. R reruns arm D seed 0
   under the new code (the three new keys at their defaults, except `score_train_pose: true`,
   which runs only after training and cannot change the trained weights). R must reproduce the
   recorded D seed 0 (rule R0). R also gives the train-fit diagnostic at 100 % poses.
5. **Train-fit diagnostic (`score_train_pose`).** After training, score the head on the run's
   own training images (eval mode, scored weights) and record it next to val / test. Cost
   ≈ 1–2 min per run. It separates "cannot fit even the training images" (under-fitting:
   suspects 2–5) from "fits training images better than new ones" (a generalisation gap:
   suspect 1). It is descriptive (D2), not a verdict rule.
6. **One seed (0) per new arm.** Budget: four arms ≈ 4–4.5 h (plan.md "Time"). More seeds do
   not fit. The rules use the 3-seed recorded D mean as reference and a margin of twice the
   control's seed range, so a single-seed arm needs a clear effect to count.

## Clarifications

### Session 2026-12-20 (lead's frame; orchestrator details, not to be reopened)

- Q1 Branch `026-pose-limit` from `025-direct-regression`; never `main`; no pull request.
- Q2 Arms (all: arm D settings = plain AE, `beta: 0.0`, `pose_weight: 10000.0`,
  `select_weights: final`, seed 0, batch 64, lr 1e-3 cosine to 0 over **8,000 steps**, AdamW wd
  0, 128-d latent, head on μ; `score_train_pose: true`):

  | Arm | Config | Train poses | Epochs | Steps | Head hidden | Est. time |
  |---|---|---|---|---|---|---|
  | R (reference) | `ae_l128_direct_ref026.yaml` | 6,400 (100 %) | 10 | 8,000 | 256 × 256 | ≈ 60 min |
  | Q50 | `ae_l128_direct_poses50.yaml` | 3,200 (50 %) | 20 | 8,000 | 256 × 256 | ≈ 56–68 min |
  | H | `ae_l128_direct_head1024x3.yaml` | 6,400 | 10 | 8,000 | 1024 × 1024 × 1024 | ≈ 60 min |
  | Q25 | `ae_l128_direct_poses25.yaml` | 1,600 (25 %) | 40 | 8,000 | 256 × 256 | ≈ 60–84 min |

  Order R, Q50, H, Q25: R first (it validates the code change for everything else), then the
  point closest to 100 % (the slope that matters), then the head, then the curvature point.
- Q3 Head H: hidden (1024, 1024, 1024), 2,305,096 parameters vs 117,320 (19.6×; 4× width, one
  more layer). Same activation (ReLU), same loss, same optimizer. A clearly larger head, not a
  tuned one.
- Q4 Reuse: the recorded D seeds 0 / 1 / 2 (`docs/results/025-direct-regression/`, commit
  `23a33b0`, whose `src/` equals `c5d962c`'s) are the reference **only through R** (rule R0).
  The queue checks `git diff --quiet c5d962c HEAD -- uv.lock pyproject.toml` (dependencies
  unchanged) and logs `git diff --stat c5d962c HEAD -- src/`.
- Q5 Budget ≈ 236–272 min: three tracked tasks of ≤ 2 h expected, at most four.
- Q6 Concurrency: a slice 027 diagnostic may use CPU and memory at the same time. The queue's
  memory preflight runs before **every** trainer launch, requires MemAvailable ≥ 8,192 MB (peak
  RSS of a 10-epoch arm ≈ 6.1 GB + 2 GB headroom on the 15 GB machine) and on failure stops
  with `QUEUE_INCOMPLETE` (another job holds the memory), never with `MEMORY_STOP`. CPU
  sharing slows runs but does not change their numbers.

## Pre-registered rules (fixed 2026-12-20, before any result)

Metric: test head error = `splits.test.pose_head.mpjpe_mm` of `metrics.json` (mm, unrounded as
stored). Noise unit U = **2.09 mm** (control 3-seed range). Margin M = **4.2 mm** (as in 025).
Recorded D: seed 0 **79.0611**, seed 1 79.5512, seed 2 78.2811; mean D̄ = **78.9645 mm**.

- **R0 (reference check).** R test head vs the recorded D seed 0 (79.0611):
  - **REPRODUCED** if |R − 79.0611| ≤ **1.0 mm** (half of U). Also report whether it is
    **exact** (every `history.csv` value except `epoch_s`, and val / test head, equal to the
    record's). Then ref = **D̄ = 78.9645 mm**.
  - **NOT_REPRODUCED** otherwise. Then ref = R's own test head, every S verdict below carries
    the label "provisional (code change not verified)", and the README says so first.
  - R missing: ref = D̄, label "provisional (reference not rerun)".
- **S1 (suspect 1, distinct poses)**, Δ50 = Q50 − ref (error added by halving the poses):
  - **POSES_MATTER** if Δ50 ≥ M (4.2 mm);
  - **POSES_DO_NOT** if Δ50 ≤ U (2.09 mm), negative values included;
  - **UNCLEAR** otherwise.
  Reason: on a usual learning curve the gain from doubling is smaller than the loss from
  halving, so Δ50 ≤ U bounds the gain from 12,800 poses below one seed range. Q50 missing:
  S1 INCOMPLETE (Q25 alone does not decide).
- **S2 (suspect 2, head size)**, ΔH = H − ref:
  - **HEAD_MATTERS** if ΔH ≤ −M (−4.2 mm);
  - **HEAD_DOES_NOT** if ΔH ≥ −U (−2.09 mm), positive values included (a value ≥ +M is
    reported as "the larger head trains worse in 8,000 steps");
  - **UNCLEAR** otherwise. H missing: S2 INCOMPLETE.
- **D1 (descriptive, curve shape)**: Δ25 = Q25 − ref. If Δ50 > 0 and Δ25 > Δ50, the decrement
  ratio ρ = Δ50 / (Δ25 − Δ50) and the predicted gain from doubling to 12,800 poses ≈ Δ50 × ρ
  (geometric decrements; an assumption, not a measurement). Otherwise "not estimable". Shown
  next to 015's probe decrements (25 then 19 mm, ρ ≈ 0.76).
- **D2 (descriptive, generalisation gap)**: per arm, g = test head − train-fit head
  (`train_fit.pose_head.mpjpe_mm`). Reading fixed now: at R, g < M → "fits its own training
  images about as badly as new ones: under-fitting; more poses cannot help much; the limit is
  capacity, schedule or ambiguity"; g ≥ M → "generalisation gap: fits training images better".
  If S1 = POSES_MATTER while g(R) < M, or S1 = POSES_DO_NOT while g(R) ≥ 3M, the README flags
  the disagreement.
- All rules are applied once, mechanically, on unrounded values.

### Lead review 2026-12-20 (adversarial reading, before any code or result)

Rules R0, S1, S2, D1, D2 and the decision table stand as written. Notes fixed now, no rule
change:

- Every new arm has one seed and is compared with a 3-seed mean. The margin M = 2 U covers
  that; a verdict of UNCLEAR is a valid outcome and the table already rules it (add seed 1).
- S1 measures the cost of **halving**; "more poses would help" stays an inference (D1), and
  the README must say so beside any POSES_MATTER line.
- At equal steps Q50 / Q25 see each pose 2x / 4x as often. If train fit improves while test
  worsens in those arms, that is the expected signature of a data limit, not a defect.
- Slice 027 may run at the same time (2 threads, about 5.5 GB). It slows the arms and cannot
  change their numbers; R0's "exact" check ignores `epoch_s` for that reason.

### Decision table (fixed now; the README copies the row that fires)

| S1 | S2 | Next slice |
|---|---|---|
| POSES_MATTER | HEAD_DOES_NOT or UNCLEAR | **More poses**: generate `smpl_proc_v4` with 16,000 poses (≈ 60 min, new split, anchor) and train arm D (seed 0) and the VAE control on it at 8,000 steps. |
| POSES_DO_NOT or UNCLEAR | HEAD_MATTERS | **Larger head in the joint model**: VAE control with head 1024 × 3, seeds 0 / 1 / 2, against the recorded control (head, MSE, prior valid). |
| POSES_MATTER | HEAD_MATTERS | Both levers: the larger head first (config only, cheap), then more poses on top. |
| POSES_DO_NOT | HEAD_DOES_NOT | **Neither**: the limit is among suspects 3–5. Next: schedule (a 30-epoch arm D, ≈ 2.7 h; the 60-epoch records already show ≈ 15 mm) plus an ambiguity analysis on R's checkpoint (no training: error by camera view and a left–right-swap-tolerant error). |
| any other combination (an UNCLEAR with no MATTERS) | | Add seed 1 of each UNCLEAR arm (≈ 1 h each) before deciding. |

### What each outcome implies for suspects 3–5 (stated now)

- S1 POSES_MATTER: the 128-d bottleneck and the encoder are not the binding limit at this step
  count (fewer poses hurt, so the model uses the data it gets); ambiguity cannot be the main
  floor, because irreducible ambiguity would not depend on the pose count.
- S1 POSES_DO_NOT with g(R) < M: the model under-fits at 8,000 steps. Points to schedule (4)
  or capacity (2, 3); ambiguity (5) stays possible.
- S2 HEAD_MATTERS: the bottleneck holds more pose than the small head reads; suspect 3 weakens.
- S2 HEAD_DOES_NOT: the latent's pose content, not its reader, sets the error: suspects 3, 4
  or 5 (or 1).
- Neither: suspects 3–5 remain, ordered by the records: 4 (schedule) has direct evidence; 3
  weak evidence against; 5 untested.

### Expectation (orchestrator, before the run; not a rule)

R reproduces exactly (same CPU, threads and library versions as the record). Δ50 ≈ +3 to
+6 mm (S1 UNCLEAR or POSES_MATTER), Δ25 ≈ +8 to +14 mm. ΔH ≈ −2 to +2 mm (HEAD_DOES_NOT).
g(R) ≈ 5–15 mm. Nothing depends on this.

### Limits (stated in the results README)

- One seed per new arm (0). A single-seed difference near M can be seed noise (U = 2.09 mm).
- 8,000 optimizer steps (the 10-epoch budget), not 60 epochs; the limit at 60 epochs (≈ 65 mm)
  may differ. Equal steps means the 25 % arm sees each pose 4× as often as R.
- One nested subset draw (subset seed 0); the noise of which poses are kept is unmeasured.
- Fewer-poses arms also fit the pose standardisation on fewer poses (part of "less data").
- The head arm tests one larger MLP (width and depth together), not other heads, learning
  rates or regularisation.
- Near pose-only arm D (λ 10,000), not the VAE the project keeps; transfer rests on 025's TIE.
- Synthetic silhouettes only (`smpl_proc_v3`, mean body shape, 8 ring cameras).
- Extrapolating to more poses (D1) assumes a smooth learning curve.

## Functional requirements

- FR-001 `train_pose_fraction` (float in (0, 1], default 1.0; `LEGACY_VALUES` 1.0): the
  trainer keeps the train poses `train_pose_subset(train poses, fraction)` = the sorted first
  round(fraction × n) poses of a permutation of the sorted train poses by
  `numpy.random.default_rng(0)`, with all their views; val and test unchanged. Nested in the
  fraction. No draw from the global RNG. Fewer than one pose: `ConfigError` before the run dir
  exists. `metrics.json` `training.train_pose_fraction` only when < 1.0.
- FR-002 `pose_head_hidden` (list of integers ≥ 1, non-empty, default `[256, 256]`;
  `LEGACY_VALUES` `[256, 256]`): the head's hidden widths. Not the default only with
  `pose_weight > 0`. `metrics.json` `pose_head.hidden` = the head's own widths.
- FR-003 `score_train_pose` (bool, default false; `LEGACY_VALUES` false; needs
  `pose_weight > 0`): after weight selection, score the head on the run's train images
  (`pose_head_scores`) and write `metrics.json` `train_fit = {samples, poses, pose_head}`. No
  `train_fit` key when false.
- FR-004 With all three keys at their defaults a run is bit-identical to the pre-026 trainer
  (same parameters drawn in the same order, same data, same metrics keys).
- FR-005 Queue `docs/campaign-scripts/limit026_queue.sh` (modelled on `direct025_queue.sh`):
  lock, memory preflight before every trainer launch (≥ 8,192 MB, else `QUEUE_INCOMPLETE`),
  no other trainer running, data / hash / anchor / configs / `src/` clean / dependency /
  SMPL preflight, resume per epoch, two passes, terminal lines `QUEUE_DONE` /
  `QUEUE_INCOMPLETE` / `MEMORY_STOP`. **025 defect fixed**: a run dir with neither
  `checkpoint.pt` nor `metrics.json` (nor `aborted.json`) is moved to `runs/stale026/` and the
  arm restarts fresh, logged `STALE`, not counted as OOM.
- FR-006 Four configs (Q2), code tests, file tests (tasks.md).
- FR-007 Results `docs/results/026-pose-limit/` (records only, no `.pt`), README applying R0,
  S1, S2, D1, D2 and the decision table, with limits, expectation vs outcome and an **ELI5**
  section; roadmap bullet; ledger rows; handoff note.
