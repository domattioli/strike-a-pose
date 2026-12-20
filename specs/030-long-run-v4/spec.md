# Feature Specification: Long run on more poses

**Feature Branch**: `030-long-run-v4` (stacked on `029-more-poses` at `61946c8`)
**Created**: 2026-12-20
**Status**: Design by the slice designer; scope fixed by the operator 2026-12-20 ("Long run, big
set", the row that fired in 029); rulings on the designer doubts pending (lead review). Every rule
below is pre-registered before any result.
**Input**: 029 arm P24 (arm D recipe on `smpl_proc_v4`, 12,800 train poses, 15 epochs = 24,000
steps, seed 0) reads test **58.1753 mm**, val **59.9739 mm**, train fit **48.9917 mm**, gap
**g(P24) = 9.1836 mm**. The 029 decision table fired "Long run on more poses": P48, the same
recipe at 30 epochs = 48,000 steps, against P24. Context only (no rule uses it): on v3, 028 went
from 10 to 30 epochs (8,000 to 24,000 steps) and gained 13.3 mm on test while the gap grew by
11.65 mm.

## Question

Does the horizon still pay once the data is doubled, and does the gap reopen as it did on v3?

## What is measured

1. **Arm P48.** `configs/smpl_proc_v4/ae_l128_direct_p48.yaml` = P24's config with `run_name:
   ae-l128-direct-p48-smpl_proc_v4` and `epochs: 30`. 30 × 1,600 = **48,000 optimizer steps**,
   cosine LR from 1e-3 to 0 over the 48,000 steps, seed 0, final weights, train fit scored. Same
   dataset, split (`splits/smpl_proc_v4.json`, committed), model, initialisation and test images
   as P24.
2. **Checks before training.** The 029 superset check (C0) rerun on the data in hand, and P24's
   checkpoint re-scored in this environment (R0).
3. **Analyses** (existing `strike-a-pose-eval pose-errors`, no new code): P48 on its own test and
   train splits; P48 on v3's test, val and train splits (cross-dataset scoring, as 029 did for
   P24).

## Allowed comparisons (fixed now)

- **P48 vs P24: the rule comparison (horizon, same data).** Same recipe, seed, initialisation,
  images and test set; the step count, the cosine horizon and the passes per pose (30 against 15)
  change together. A horizon comparison on purpose, like 028's S.
- **P48 vs S30 (028): descriptive only.** Both see each training pose 30 times, but P48 has twice
  the poses and twice the steps. Two levers differ; no rule uses it.
- **Never against a 10-epoch (8,000-step) number** (standing rule: the LR horizon differs). P48
  enters the ledger's long-horizon arm D group beside S30 and P24.

## Settled context (verified 2026-12-20, read-only)

- **Data in hand.** `data/generated/smpl_proc_v4` is complete; its raw `manifest.json` SHA-256 is
  `ef5f74b8…7c08d`, equal to P24's `dataset.manifest_sha256`. `splits/smpl_proc_v4.json` is
  committed (SHA-256 `f5a7ab6d…3253`, equal to P24's `dataset.split_file_sha256`).
  `data/superset029.json` says C0 COMMON, superset true. The container rebooted just before this
  design (`uptime` 0 min) and `data/` and `runs/` survived: disk persists across a reboot.
- **P24's checkpoint is present now** (`runs/ae-l128-direct-p24-smpl_proc_v4-20261220T155809Z/`,
  56 MB) and ephemeral.
- **Code.** `git diff --quiet d16a744 HEAD -- src/strike_a_pose/train uv.lock pyproject.toml`
  exits 0. The trainer, the split loader, `check-superset` and `pose-errors --dataset-dir` all
  exist (029). Nothing under `src/` needs to change.
- **Memory.** P24 peaked at **7,436.6 MB** RSS (102,400 train images); P48 holds the same data and
  model, and the epoch count does not change what is held. The pose-errors analysis on P24's own
  train split peaked at 6,170.1 MB. The machine has 4 cores and 15.5 GB (15,703 MB available
  idle).
- **Time.** P24's epochs (1,600 steps) took 722.1 s on average (656–788 s); load about 150 s per
  start; final train fit and scoring about 340 s. 30 epochs ≈ 6.0 h (5.5–6.6 h) of epochs, about
  6.9 h in all. Details and the task count in plan.md "Time".

## Design decisions (designer, with reasons)

1. **One arm, seed 0, against P24 (seed 0).** As the table row says. The budget holds one 6 h arm.
2. **No change under `src/`.** A config, a queue and a file test only. The training code,
   `uv.lock` and `pyproject.toml` stay identical to `d16a744` (the code of R, S30 and P24),
   guarded by the existing tests, a new file test and the queue.
3. **Reproduction check R0 before training.** A 6 h run rests on the environment scoring as it
   did in 029. Re-scoring P24's checkpoint costs about one minute and must give its record
   exactly. If the checkpoint is gone, R0 is "not checked" and nothing is retrained for it.
4. **C0 rerun on the data in hand** (about 2 min) before training, with the 029 functions. If v4
   is gone, the queue regenerates it (about 34 min), checks that it pins the committed split, and
   reruns C0, exactly as the 029 queue did. P24's record (58.1753) is fixed either way.
5. **Resume guard per queue launch, not per boot.** The 029 guard stops (MEMORY_STOP) when a run is
   resumed a second time on the same boot. 029 and 028 never resumed twice, but P48 needs about
   four tasks: tasks 2, 3 and 4 each resume, possibly on the same boot. The guard keys on the boot
   id plus the queue's process id, so it still stops a second failed resume inside one launch.
6. **Memory guard from the measured peak**: 7,436.6 MB + 2,048 MB, rounded up to **9,728 MB**
   MemAvailable before every heavy launch (029 used 10,752 MB from an upper bound).

## Clarifications

### Session 2026-12-20 (operator and lead frame; designer details)

- Q1 Branch `030-long-run-v4` from `029-more-poses` at `61946c8`; never `main`; no pull request.
- Q2 Arm P48: `configs/smpl_proc_v4/ae_l128_direct_p48.yaml`, run name
  `ae-l128-direct-p48-smpl_proc_v4`; = `ae_l128_direct_p24.yaml` with `run_name` and `epochs: 30`.
- Q3 R0 analysis: `pose-errors-p24-repro030` (P24's checkpoint, splits test val). P48 analyses:
  `pose-errors-p48` (splits test train) and `pose-errors-p48-on-v3` (`--dataset-dir
  data/generated/smpl_proc_v3 --split-file splits/smpl_proc_v3.json --splits test val train`).
- Q4 C0: `strike-a-pose-data check-superset … --out data/superset030.json`, copied to the results
  as `superset_check.json`. Lead override file: `data/superset030.override`.
- Q5 Budget: about 6.9 h, four tracked tasks of at most 2 h expected, **at most five**. After a
  container rebuild, runbook steps 2–5 come first in a task of their own (not counted).
- Q6 Memory: MemAvailable ≥ 9,728 MB before every heavy launch; below it the queue stops with
  `QUEUE_INCOMPLETE` (memory held by another job), never `MEMORY_STOP`. Nothing else runs during
  the queue.

## Pre-registered rules (fixed 2026-12-20, before any result)

Values: `metrics.json` and `pose_errors.json` numbers, mm, unrounded, applied once. Margin
**M = 4.2 mm**, noise unit **U = 2.09 mm** as in 025–029. Records: P24 test **58.1753**, val
**59.9739**, train fit **48.9917**, **g(P24) = 9.1836**; S30 test 65.6568, train fit 43.8194.

- **C0 (common test set)**: as spec 029 C0, on `data/superset030.json`. COMMON: go on. NOT_COMMON:
  the queue stops before training; only the lead writes `data/superset030.override`; then the rule
  value of P48 is its `pose-errors-p48-on-v3` test `plain_mm` and every verdict carries
  "rescored (C0 NOT_COMMON)".
- **R0 (environment reproduces P24)**: `pose-errors-p24-repro030` test and val `plain_mm` equal
  58.1753 and 59.9739, A0 REPRODUCED, `a0_exact` true on both: **REPRODUCED**. Anything else:
  **NOT_REPRODUCED**, the queue stops before training; only the lead writes
  `data/repro030.override`; then every verdict carries "provisional (environment differs)". P24's
  checkpoint gone, or v4's raw manifest no longer P24's (regenerated): **not checked**, no label.
- **X0 (harness on P48)**: `pose-errors-p48` test and train, and `pose-errors-p48-on-v3` test and
  val (the splits whose pose lists equal P48's own), REPRODUCED and exact. A failure makes every
  verdict "provisional (cross-scoring differs)".
- **H (horizon; the primary rule)**, ΔH = P48 test head − 58.1753:
  - **HORIZON_HELPS** if ΔH ≤ −M (−4.2 mm);
  - **HORIZON_DOES_NOT** if ΔH ≥ −U (−2.09 mm), positive values included (≥ +M is reported as
    "the long horizon hurts");
  - **UNCLEAR** otherwise. P48 missing or aborted: **INCOMPLETE**.
- **G (generalisation gap)**, Δg = g(P48) − 9.1836, with g(P48) = P48 test head − P48 train fit
  (on its own 102,400 images): **GAP_NARROWS** if Δg ≤ −M; **GAP_WIDENS** if Δg ≥ +M (the gap
  reopens); **GAP_SIMILAR** otherwise. P48 missing: INCOMPLETE.
- **D1 (descriptive: equal passes per pose)**: P48 − S30 on test, val, train fit and gap, printed
  with the label "30 passes per pose each; twice the poses and twice the steps".
- **D2 (descriptive: fit on v3's train images)**: `pose-errors-p48-on-v3` train `plain_mm` (the
  51,200 images S30 trained on) against P24's 49.0159 and S30's 43.8194; P48's fit on the new
  poses' 51,200 images from `n_all · e_all − n_v3 · e_v3`.
- **D3 (descriptive: where the error moved)**: `pose-errors-p48` test and train against P24's 029
  analysis (`docs/results/029-more-poses/pose-errors-p24-20261220T191317Z/`), same quantities as
  029 D3. Module labels descriptive only; any DEPTH label carries "A3 is a new, uncalibrated
  metric".
- **D4 (descriptive)**: val head P48 vs P24; final `train_pose`; `train_pose` at equal steps (P48
  epoch 2k vs P24 epoch k; the LR differs at every step, so the curves are not a controlled
  comparison).
- **D5 (descriptive: 2 × 2 summary)**: test head, train fit and gap for poses 6,400 / 12,800 ×
  steps 24,000 / 48,000: S30 (6,400, 24,000), P24 (12,800, 24,000), P48 (12,800, 48,000). The
  cell 6,400 poses at 48,000 steps (60 epochs on v3) does not exist for arm D and is not run.

### Decision table (fixed now; the README copies the row that fires)

| H | G | Next slice |
|---|---|---|
| HORIZON_HELPS | GAP_NARROWS or GAP_SIMILAR | **Carry to the kept model**: both levers pay and the gap stays closed. The VAE control recipe (021 V1: 128-d, β 0.1, head λ 0.03) on v4 at 48,000 steps, seed 0 (about 7 h, five tasks), against P48: the 028 fired row, postponed twice, now at the best arm D setting. |
| HORIZON_HELPS | GAP_WIDENS | **More poses again, after a loader change**: the gap reopens at 30 passes per pose, so variety stays the binding lever. A v5 superset (25,600 train poses) needs 10.1 GB of train images held in memory, beyond this machine's safe range: first a loader slice (images read per batch from disk, P24's record reproduced exactly), then v5 at the long horizon. |
| HORIZON_DOES_NOT | any | **Capacity at the long horizon** (suspect 3): arm D with a 256-d latent and a wider encoder on v4 at 24,000 steps, against P24. |
| UNCLEAR | any | Seed 1 of P24 and of P48 (about 3.4 h + 6.9 h, about six tasks) before deciding: no seed range has been measured at 24,000 or 48,000 steps. |
| INCOMPLETE | any | Relaunch the queue (it resumes); decide nothing on the analyses alone. |

C0 NOT_COMMON or R0 NOT_REPRODUCED with the lead's go-ahead, or X0 failing: the rows apply to the
labelled values; fix the cause before the next slice.

### What each outcome says (stated now)

- HORIZON_HELPS: on doubled data the longer schedule still pays; the 24,000-step horizon was not
  enough for 12,800 poses. With GAP_WIDENS the model again fits its own images faster than it
  improves on new ones (as on v3 in 028), so more data is worth more than more steps; with
  NARROWS or SIMILAR the two levers add up without over-fitting.
- HORIZON_DOES_NOT: 24,000 steps already took what the schedule can give at 12,800 poses; the
  rest is the model (capacity, suspect 3) or the input (ambiguity, suspect 5).
- D1 says whether 30 passes over twice the poses beats 30 passes over v3's poses, at twice the
  compute. D2 says whether P48 fits S30's own poses as tightly as S30 did with the same passes.

### Expectation (designer, before any result; not a rule)

P48 test ≈ 51–55 mm (ΔH ≈ −3 to −7 mm: HORIZON_HELPS more likely than UNCLEAR), train fit ≈ 37–43
mm, gap ≈ 12–17 mm (Δg ≈ +3 to +8 mm: GAP_WIDENS more likely than SIMILAR). D1: P48 − S30 ≈ −10
to −14 mm on test. D2: P48 on v3 train ≈ 38–44 mm, close to S30's 43.82 (same passes per pose).
D3: hands and wrists still the largest joints; mirror gain about 0.01 mm. C0 COMMON, R0 and X0
REPRODUCED exact. Likely row: HORIZON_HELPS with GAP_WIDENS. Nothing depends on this.

### Limits (stated in the results README)

- One seed (0) for P48 and P24; U = 2.09 mm is the 10-epoch control's seed range, never measured
  at 24,000 or 48,000 steps.
- H is a horizon comparison: steps, cosine horizon and passes per pose change together; the slice
  cannot say which of them matters.
- D1 (against S30) changes poses and steps at once; descriptive only.
- The 2 × 2 table has one empty cell (6,400 poses at 48,000 steps).
- One draw of new poses (029's poses 8000–14399 of seed 0).
- Arm D (pose-only, λ 10,000), not the VAE the project keeps.
- Synthetic data only (mean body shape, 8 ring cameras at height 0, no jitter); test set 800
  poses × 8 views, the same as every 025–029 number.
- The pose-errors depth excess (A3) stays uncalibrated; D3 is descriptive.

## Designer doubts (for the lead to rule on)

1. **Resume guard per launch** (design decision 5) departs from the 029 queue. Without it, a
   second resume on one boot (task 3 when no reboot happened) would stop the queue with a false
   MEMORY_STOP. Accept?
2. **R0 stops the queue** on NOT_REPRODUCED and needs `data/repro030.override`. Alternative: go
   on automatically with the "provisional" label (saves a round trip, risks 6 h on a changed
   environment).
3. **C0 rerun always** (about 2 min) even with v4 present and unchanged; 029's record already
   says COMMON. Alternative: rerun only after a regeneration.
4. **Memory guard 9,728 MB** from the measured peak (+2 GB), lower than 029's 10,752 MB. Both pass
   on an idle machine.
5. **Five-task cap, four expected.** Chaining four 2 h tasks is untested here (028 and 029 used
   two and three); the operator's session must stay active for about 7–8 h. Slow epochs (788 s)
   still fit in four; a regeneration of v4 makes it five.
6. **The UNCLEAR row costs about 10 h** (seed 1 of both arms). Alternative: seed 1 of P24 only
   (3.4 h) for a first 24,000-step seed range, then decide.
7. **Next-step rows are proposals.** Row 1 names the VAE control at 48,000 steps (the 028 fired
   row, postponed); row 2 names a loader slice before v5. The lead puts the fired row to the
   operator.
8. **No VAE, no seed, no new code** this slice, by the brief; the 029 limits on arm D carry over.

## Lead review 2026-12-20 (before any result)

1. Resume guard per launch (`boot_id-$$`) accepted: the 029 per-boot guard would stop a run that is
   resumed by a second task on the same boot, and P48 needs four tasks.
2. R0 mismatch stops the queue; only the lead writes the override files.
3. C0 reruns every time accepted.
4. Memory guard 9,728 MB accepted (measured peak plus 2 GB).
5. Four chained tasks accepted; cap five.
6. The UNCLEAR row and the other next-slice rows are proposals; the lead puts the fired row to the
   operator.
7. One seed and U from the 10-epoch control: stated as limits in the README.
8. A3 depth labels stay marked "new, uncalibrated metric".

## Functional requirements

- FR-001 Config `configs/smpl_proc_v4/ae_l128_direct_p48.yaml` (plan.md "Config").
- FR-002 Queue `docs/campaign-scripts/longrun030_queue.sh` (plan.md, full text).
- FR-003 No change under `src/` (in particular `src/strike_a_pose/train/`), nor to `uv.lock`,
  `pyproject.toml`, `splits/`, existing configs, tests or campaign scripts; training code and
  dependencies identical to `d16a744`.
- FR-004 Test `tests/test_longrun030_files.py` (tasks.md), including the check that the queue file
  equals the plan's text.
- FR-005 Results `docs/results/030-long-run-v4/` (records only, no `.pt`): README applying C0, R0,
  X0, H, G, D1–D5 and the decision table, with limits, expectation vs outcome and an **ELI5**
  section; roadmap bullet; ledger rows; handoff note.
