# Feature Specification: Does the variety gain carry to the kept model?

**Feature Branch**: `033-kept-model-v5` (stacked on `032-poses-v5` at `210e9af`; scope recorded at `d1195d8`)
**Created**: 2026-12-21
**Status**: Design by the slice designer; scope chosen by the operator 2026-12-21 (proposal A of the
032 decision row, "carry to the kept model"); lead rulings below. Every
rule below is pre-registered before any result.
**Input**: with the pose-only arm D, more distinct training poses lowered test error twice (029:
-7.48 mm at 24,000 steps; 032: -4.36 mm at 48,000 steps, 0.16 mm past the bar). The project does
not keep arm D. It keeps the model that reads pose, redraws and generates: 021 V1 (128-d VAE, beta
0.1, pose head lambda 0.03 on mu), trained once, at 48,000 steps, on 6,400 poses: test head 64.80
mm, test MSE 0.00169166, 426 of 1,024 prior samples valid (41.6 %).

## Question

Do the pose gains found with the pose-only arm D carry to the model the project keeps, and what
happens to its generative side?

## What is measured

1. **Arm K48v5 (kept model, 48,000 steps, v5).** V1's recipe on `smpl_proc_v5`: 25,600 train poses
   (V1: 6,400), 15 epochs = 48,000 optimizer steps (V1: 60 epochs = 48,000), `train_images: disk`,
   seed 0. The only training run.
2. **Its generative side, on V1's own yardstick**: 1,024 prior samples (`sample`), then a latent
   probe and a probe round trip, all against `smpl_proc_v3`, the dataset V1 was scored on.
3. **Checks before training**: C0 (both datasets hold the recorded pixels), H0 (the sampler still
   gives a recorded result exactly), B0 (V1's recipe, run for one epoch through the disk loader,
   against the first row of V1's recorded history).

## Allowed comparisons (fixed now)

- **K48v5 vs V1: the rule comparison** (rules V, S and Q). Same recipe, seed, initialisation, step
  count, learning rate at every step, val and test images. What differs is the training set (4
  times the distinct poses, each seen 15 times instead of 60, pose standardisation fitted on them).
  The remaining config differences do not change the training computation (finding 1).
- **K48v5 vs P48v5 (032): a fixed reading, P, not a rule.** Same data, steps, learning rates and
  shuffle order; the objective differs (KL term and sampled latent, pose weight 0.03 against 10,000,
  `best_val` against `final`). It says what the kept model's extra jobs cost in pose accuracy at
  this scale. It cannot answer "does more variety help the kept model", because the variety is the
  same in both. The 032 row named P48v5 as the comparison; this spec keeps it, but moves the rule
  to V1 (doubt 1).
- **Against 021's bars and the other recorded VAEs: descriptive only** (D4, D7).
- **Never against a 10-epoch number** (standing decision). V1 and K48v5 are both 48,000-step runs.

## Feasibility findings (verified 2026-12-21; read-only, plus one fixture check in a scratch folder)

1. **V1 is an equal-step control.** V1's record
   (`docs/results/021-generative-pose-vae/ae-l128-vae-beta0.1-pose-l0.03-smpl_proc_v3-20261103T023050Z/`)
   says 48,000 steps, 60 epochs, 6,400 poses, `stopped_early: null`. Its config is
   `configs/smpl_proc_v3/ae_l128_vae_beta0.1_pose_l0.03.yaml`. Every difference:

   | Key | V1 | K48v5 | Effect |
   |---|---|---|---|
   | `dataset_dir`, `split_file` | v3 | v5 | **the lever**: 6,400 to 25,600 train poses; val and test lists equal |
   | `epochs` | 60 | 15 | none on steps or learning rate: 60 x 800 = 15 x 3,200 = 48,000 |
   | `early_stop` | patience 10 from epoch 20 | null | none: it did not fire in V1 and cannot fire before epoch 20 |
   | `score_train_pose` | absent (false) | true | scoring after training only |
   | `train_images` | absent (memory) | disk | none intended (031 and finding 3); B0 checks it |
   | `run_name` | V1's | K48v5's | none |

   Keys added since V1 (`pose_input`, `pose_head_hidden`, `train_pose_fraction`) keep V1's values by
   default (`src/strike_a_pose/train/config.py`, `LEGACY_VALUES`).
2. **What is expressed in epochs.** The cosine horizon is `epochs * steps_per_epoch` optimizer steps
   (`src/strike_a_pose/train/trainer.py:673`), so it is equal. There is no KL warm-up: beta is
   constant from step 1 (`trainer.py:194-195`). Early stopping is the only other epoch-based item
   (`train/guards.py:58`). Weight selection (`best_val`, `trainer.py:326`) picks from 15 candidate
   epochs instead of 60. V1 picked epoch 57 (val MSE 0.00171248) over epoch 60 (0.00171293), where
   the learning rate is nearly 0, so the choice is worth very little there.
3. **The disk loader supports the VAE path.** The trainer refuses `disk` only with
   `context_pca_k` set (`train/config.py:285`); V1 has null. The loader touches one line of the
   training step, `images[idx]` (`trainer.py:180`), before the encoder; the VAE's noise comes from
   the global torch generator afterwards, and a resumed session restores that generator after the
   repack (`trainer.py:657`, `:689`). 031 proved exactness on real data for arm D only, and its
   README says the VAE "is covered by the fixture tests", but `tests/test_disk_images.py` has **no
   variational case**. For this spec a scratch script ran V1's objective on the 16-image fixture
   from memory, from disk, and from disk with a resume: `metrics.json`, history, `checkpoint.pt`
   and `best.pt` weights were equal in all three. Block B turns that into a permanent test.
4. **V1's checkpoint is gone; its records are enough.** No V1 `best.pt` is on this machine. Rules V
   and Q use its recorded scores on images that are byte-identical in v5 (029 C0 and 032 C0,
   COMMON). The scoring code has not changed: `git diff a77bc03 HEAD` touches neither
   `src/strike_a_pose/models` nor `eval/sample.py` nor `eval/metrics.py`; under `train/` it touches
   `config.py`, `disk_images.py`, `objective.py` and `trainer.py` (022, 026 and 031, all opt-in).
   Torch, NumPy and Python versions are the same; the CPU is not (V1 trained on a 2.80 GHz Xeon, the
   current one is 2.30 GHz). B0 tests code, environment and loader together against V1's own first
   epoch.
5. **V1 has no recorded train fit** (`metrics.json` has no `train_fit`; the option came with 026) and
   it cannot be computed without the checkpoint. So **there is no gap rule in this slice**. V1's
   final `train_pose` (0.025714; the running training loss in standardized units, not a score in mm)
   is recorded and is compared descriptively (D2).
6. **Validity is measured against V1's band, not a new one.** `sample` takes the 1st to 99th
   percentile of silhouette area over the **train split of the dataset in its config**
   (`src/strike_a_pose/eval/sample.py:220-221`): for V1, v3's 51,200 train masks, [2642, 4662] px.
   It checks only the image size of the checkpoint (`:210`), not its training set, so K48v5 can be
   sampled with v3's config. The latent draws are the same (seed 0, 1,024 x 128, `:224`). The number
   is then comparable with 41.6 % sample by sample.
7. **No evaluation step needs v5's train split, so no change under `src/`.** What would load it:

   | Step | Loads | On v5 | Here |
   |---|---|---|---|
   | `sample` | train images as uint8 (`eval/sample.py:156`, `:220`) | 10.07 GB, does not fit safely | on v3: V1 peaked at 5,538 MB |
   | `probe` | images in batches, latents and labels of the whole train split (`eval/probe.py:74`) | fits, about 4 times slower | on v3: V1's 1,465 MB |
   | `round-trip` | the probe's cache, val and test (`eval/roundtrip.py:373`) | as `probe` | on v3: V1's 2,810 MB |
   | trainer train fit | one batch at a time from disk (`trainer.py:775`) | fits (032: 6,192 MB) | on v5 |
   | `pose-errors` on train | whole split (032 finding 4) | does not fit | not run (next item) |
   | `fitted-prior` | whole train split (`eval/fitted_prior.py:611`) | does not fit | not run |

8. **`pose-errors` cannot read this run**: it accepts only `select_weights: final`
   (`eval/pose_errors.py:225`). V1 used `best_val`, and V1 has no such breakdown to compare with.
   The slice keeps V1's `best_val` and gives up the per-joint table (doubt 4).
9. **Runtime.** Arm D already decodes the image every step (`trainer.py:186` has no condition), so
   the VAE adds only one linear layer, one noise draw and the KL term. At 10 epochs on v3 the VAE
   control took 311 s per epoch and arm D 325 s. P48v5's mean epoch (1,162.8 s; 1,087.8 to 1,271.3)
   is therefore the estimate for K48v5.
10. **The spread at 48,000 steps is not entirely unmeasured.** The handoff says so, and it is true
    for arm D and for prior validity. But the records hold two seed pairs of the closest sibling
    recipe (plain AE, pose head lambda 0.03, v3, 48,000-step schedule, seeds 0 and 1): test head
    64.6995 / 65.0457 mm at 128-d (019, 021's "L2") and 66.6475 / 66.3405 mm at 64-d (018): **0.35 and
    0.31 mm apart**; test MSE 0.75 % and 0.15 % apart. Three plain 64-d AE seeds span 0.5 % in MSE.
    These are pairs, on another objective, so they suggest a small spread and prove none.

## Pre-registered rules (fixed 2026-12-21, before any result)

Values from `metrics.json` and `samples.json`, unrounded, applied once. V1: test head **64.8024**
mm, val 66.7913; test MSE **0.00169166**, val 0.00171248; prior valid **426** of 1,024 (fail area
154, components 444). P48v5: test head **48.7870** mm.

**Checks.**

- **C0 (data)**: v3's and v5's manifests match their committed splits, and their `checksums.json`
  SHA-256 are V1's (`df56a642...`) and P48v5's (`79b3433a...`). Otherwise the queue stops
  (PIXELS_DIFFER). With 032's C0 COMMON this gives the same val and test images for all three models.
- **H0 (sampler)**: the 10-epoch control's checkpoint (022 V1-short, still in `runs/`) sampled again:
  the same area band, neighbour set size, checkpoint hash and all validity counts of `vae_prior`
  (211 valid) and `vae_recon_val` as recorded: **REPRODUCED**. Otherwise NOT_REPRODUCED: the queue
  stops; only the lead writes `data/repro033.override`, and every verdict then carries "provisional
  (sampler not reproduced)". Checkpoint gone: "not checked", no label.
- **B0 (baseline)**: V1's config with `train_images: disk`, epoch 1 only (48,000-step cosine kept),
  row 1 of its history against V1's row 1. **EXACT**: every column but `epoch_s` equal as written.
  **NEAR**: `lr` equal and the five loss columns each within 3 %: go on, every verdict labelled "V1
  not bit-reproducible here". **DIFFERS**: the queue stops; only the lead writes
  `data/base033.override` (label "provisional (V1's first epoch differs)").

**Cut points and the marginal label.** Each rule has a bar and a noise unit from measured ranges. A
result past its bar by **less than one noise unit** gets the suffix **MARGINAL** and is not written
up as a finding that stands on its own. (By this label 032's V, 0.16 mm past its bar, would have
read MARGINAL.)

| Rule | Bar | Noise unit | Source |
|---|---|---|---|
| V | 4.2 mm | 2.09 mm | the project's M and U since 025; U = three-seed range of the same VAE recipe at 10 epochs (024) |
| S | 82 counts (8.0 pts) | 40 counts (3.9 pts) | 024: its re-label threshold, and the three-seed range of prior valid at 10 epochs |
| Q | +5 % | +5 % | 021's cost rail; three-seed range 5.4 % at 10 epochs (024) |

- **V (does the gain carry; the primary rule)**, dV = K48v5 test head - 64.8024:
  - **GAIN_CARRIES** if dV <= -4.2 mm (test <= 60.6024); MARGINAL if dV > -6.29 mm;
  - **GAIN_DOES_NOT** if dV >= -2.09 mm, positive values included;
  - **UNCLEAR** otherwise.
- **S (prior samples)**, dS = valid count - 426, n = 1,024:
  - **VALID_UP** if dS >= +82 (at least 508, 49.6 %); MARGINAL below 548;
  - **VALID_DOWN** if dS <= -82 (at most 344, 33.6 %); MARGINAL above 304;
  - **VALID_SAME** if |dS| <= 40 (386 to 466); **UNCLEAR** otherwise.
  The sampling-only sd of the difference is about 22 counts, so the bar is about 3.7 sd of that.
- **Q (sharpness rail)**, q = test image MSE / 0.00169166: **RAIL_HELD** if q <= 1.05 (0.00177624);
  **RAIL_BROKEN** if above; MARGINAL up to 1.10 (0.00186083).
- K48v5 missing or aborted, or its samples missing: **INCOMPLETE**.

**P (fixed reading, no rule; decides no row)**, dP = K48v5 test head - 48.7870: NO_MEASURABLE_COST
if |dP| <= 2.09 mm; COSTS if dP >= +4.2 (MARGINAL below 6.29); BETTER if dP <= -4.2; UNCLEAR
otherwise.

**Descriptive (no rule).**

- **D1** train fit of K48v5 on its 204,800 images and its gap, beside P48v5's (42.37 mm, 6.42 mm).
  V1: "not recorded".
- **D2** `train_pose`, `train_recon`, `train_kl` and val MSE at equal steps (K48v5 epoch k against V1
  epoch 4k; the learning rates must be equal there).
- **D3** failure mix, validity of val reconstructions (V1 89.6 %), foreground size, and
  nearest-neighbour MSE. The neighbours are V1's 51,200 v3 train images, a quarter of what K48v5 saw,
  so the distance is comparable with V1's but cannot rule out copying of a v4 or v5 pose.
- **D4** final train KL against V1's 237.5, and the validity that the ledger's KL line (-0.29 pts per
  nat) predicts from it. A change of S that the KL explains is a change of how tight the latent is.
- **D5** round trip: plausible share, shuffled-pose control and margin (V1 37.7 / 22.6 / 15.1 pts),
  and the frozen-latent probe (V1 68.0 / 66.1 mm). S only asks for one connected blob of a normal
  size; the round trip asks whether a body can explain it.
- **D6** peak memory, epoch time, loads, sessions against the estimates in plan.md.
- **D7** the four 021 checks read again (head <= 80 mm; MSE <= 1.05 x L2 mean; valid >= 56 %; margin
  >= 13 pts). **021 stays PARTIAL final whatever this says**; only the operator reopens it.

### Decision table (fixed now; the README copies the row that fires; every row is a proposal to the operator)

| # | V | S and Q | Proposed next |
|---|---|---|---|
| 1 | GAIN_CARRIES, not marginal | S not VALID_DOWN and Q RAIL_HELD | **K48v5 becomes the kept model.** Proposal A: seed 1 of K48v5 (about 5.5 h, four tasks), because the project's base would rest on one seed. Proposal B: stop the pose campaign here and choose the new goal (D4 in `docs/reference/next-directions.md`: real photographs). |
| 2 | GAIN_CARRIES, not marginal | S VALID_DOWN or Q RAIL_BROKEN | **The pose gain is paid for on the generative side.** Proposal A: beta 0.2 on v5 at 48,000 steps if S fell (023: beta buys validity) or lambda 0.01 if only Q broke. Proposal B: keep V1's recipe for generation and P48v5 for pose, two models. |
| 3 | GAIN_CARRIES MARGINAL, or UNCLEAR | any | **A seed range first**: seed 1 of K48v5 (about 5.5 h). V1's seed range would need V1 retrained (about 6 h per seed). |
| 4 | GAIN_DOES_NOT | any | **The kept objective does not use the variety.** Proposal: lambda 0.3 on v5 at 48,000 steps, against K48v5. P helps to read this row: COSTS says that the same data does serve a pose-only objective. |
| 5 | INCOMPLETE | any | Relaunch the queue (it resumes); decide nothing. |

S UNCLEAR counts as "not VALID_DOWN" in row 1, but the README must say the generative side is
unresolved. S VALID_UP changes no row; it is reported to the operator as the first sign that
variety, not only beta, moves validity.

### What each outcome says (stated now)

- GAIN_CARRIES: four times the poses at the same compute makes the kept model read pose better. It
  does **not** say that it gains as much as arm D: arm D was never run with 6,400 poses at 48,000
  steps, so there is no arm D number for the same move.
- GAIN_DOES_NOT: the arm D results do not transfer at lambda 0.03; pose-only slices then stop being a
  guide for the kept model.
- VALID_SAME with GAIN_CARRIES: variety helps reading and leaves inventing where it was, which
  points to the prior mismatch (027) rather than to a shortage of poses.

### Expectation (designer, before any result; not a rule)

Test head 51 to 57 mm (dV -8 to -14: GAIN_CARRIES, not marginal). dP +2 to +8 mm (UNCLEAR or COSTS).
Train fit 45 to 51 mm. Test MSE 0.00150 to 0.00170 (RAIL_HELD: worse on its own images, better on new
ones). Final KL 232 to 245. Valid 390 to 490 (VALID_SAME or UNCLEAR). B0 EXACT or NEAR, H0
REPRODUCED. Mean epoch 1,100 to 1,300 s; peak RSS 6.1 to 6.6 GB. Likely row: 1.

## Design decisions (designer, with reasons)

1. **The rule comparison is V1, not P48v5** (see "Allowed comparisons"): it changes one lever, and it
   is the only one with a generative side at all.
2. **One training run.** A matched control exists as a record. V1 on v3 is not retrained (about 6 h):
   B0 buys most of the assurance for about 8 minutes. If B0 is EXACT, retraining would very probably
   return V1's record and add only its train fit.
3. **Keep V1's `best_val`** rather than 032's `final`, so the V comparison has no second difference.
4. **All generative scoring on v3** (findings 6 and 7): the same band, neighbours, probe images and
   latent draws as V1, and no code change.
5. **Probe and round trip are included, last.** They cost about 40 minutes, need no training and
   test plausibility, which prior validity does not. They carry no rule, so the verdicts are
   complete without them.
6. **No change under `src/`**; guard base `5020624`.

## Clarifications (operator and lead frame; designer details)

- Q1 Branch `033-kept-model-v5`; never `main`; no pull request.
- Q2 Arm config `configs/smpl_proc_v5/ae_l128_vae_beta0.1_pose_l0.03_k48v5.yaml`, run name
  `ae-l128-vae-beta0.1-pose-l0.03-k48v5-smpl_proc_v5`.
- Q3 B0 has no config file: the queue loads V1's config and overrides `run_name` and `train_images`.
- Q4 Samples: `configs/smpl_proc_v3/sample_k48v5.yaml` (V1's settings without the plain-AE reference,
  whose checkpoint is gone; it does not affect `vae_prior`); H0: `sample_repro033.yaml`.
- Q5 Probe and round trip: `configs/smpl_proc_v3/probe_k48v5.yaml`, `roundtrip_k48v5.yaml`.
- Q6 Guards: MemAvailable >= 9,728 MB before every heavy launch, 17,408 MB of free disk. Nothing else
  runs during the queue, tests included.
- Q7 Budget: about 6.5 h; **four tracked tasks of at most 2 h expected, at most six.** The probe
  cannot resume, so it starts only in the first 3,900 s of a task; otherwise the queue ends the task
  with a line that says so.

## Limits (stated in the results README)

- One seed for K48v5 and for V1. The spread of this recipe at 48,000 steps is unmeasured. The noise
  units come from 10 epochs, where the prior-valid level is half of V1's; a proportion near 42 %
  varies more than one near 22 %, so 40 counts may be too small a unit. The head unit may be too
  large (finding 10).
- Four times the poses at equal steps is also a quarter of the passes per pose; the two are not
  separated. The slice jumps two doublings at once and cannot say which one paid.
- V1 is a record from another CPU. B0 covers its first 800 steps, not the other 47,200.
- V1 has no train fit, so nothing is said about how far the kept model's generalisation gap closed.
- P compares two recipes that differ in several terms at once.
- Validity is a silhouette test with a band from v3's train masks; it does not test the pose. The
  round-trip threshold is recalibrated per model on real test images, as in 021.
- One draw of poses, synthetic data, mean body shape, eight ring cameras.

## Designer doubts (for the lead to rule on)

1. **Rule against V1, reading against P48v5.** The operator's row said "against P48v5". I propose to
   report both on the first lines of the README, with the rule on V1. Accept?
2. **B0's NEAR band (3 %) is a judgement.** For scale: a slightly different learning-rate horizon
   (V1 against V1-short, epoch 1) moves the KL by 2.1 % and the losses by 1 % or less. Accept 3 %, or
   treat anything but EXACT as a stop?
3. **S's bar is strict (8 pts).** 023's test would have called 5 pts HELPS or HURTS. I took the seed
   range seriously, so a real change of 5 pts will read UNCLEAR. Accept?
4. **No per-joint breakdown** (finding 8). The alternative is `select_weights: final`, which departs
   from V1 but allows `pose-errors` against P48v5; if the best epoch is 15, both choices score the
   same weights. I kept `best_val`. Accept?
5. **Probe and round trip**: 40 minutes for descriptive numbers. Drop them if the budget is tight;
   the queue's `evaluate` and `pending` lose two steps and nothing else changes.
6. **031's README overstates its test coverage** (finding 3). Block B adds the missing test; should
   the README also get a one-line correction? Not planned here, since it is outside this slice's files.
7. **The handoff's "long-horizon seed spread unmeasured"** could be made precise with finding 10 in
   block C. It does not rescue 032's margin: it is another recipe, and two pairs.

## Lead rulings (2026-12-21, before any file or result)

1. Accepted: the rule is against V1, the comparison with P48v5 is the fixed reading P. Only V1 isolates
   the number of poses for the kept model. Both go on the first lines of the README, and the operator is
   told that the 032 row's comparison became a reading.
2. Accepted: NEAR within 3 % goes on, labelled. DIFFERS stops the queue.
3. Accepted: S stays strict. A 5-point change on one seed is not a finding at this noise level.
4. Accepted: `best_val`, no per-joint table. One lever matters more than a descriptive breakdown.
5. Keep the probe and the round trip, last in the queue. If the task cap is reached they are dropped, and
   V, S and Q stand without them.
6. The 031 README gets a one-line dated correction, made by the lead in the block-B commit.
7. The handoff's seed-spread item is made precise with finding 10 in block C.
8. Block-B review of the queue: the script stays as planned. The lead reads the log for what it can
   mislabel: `QUEUE_DONE` after an `ABORTED` line is INCOMPLETE; `H0 NOT_REPRODUCED` or `MEMORY_STOP`
   may be a plain crash (read the traceback first); after a task timeout, check for orphan processes
   before the relaunch.

## Functional requirements

- FR-001 Five configs (plan.md "Configs").
- FR-002 Queue `docs/campaign-scripts/kept033_queue.sh` (plan.md, full text).
- FR-003 No change under `src/`, `uv.lock`, `pyproject.toml`, `splits/`, existing configs, tests or
  campaign scripts; training code identical to `5020624`.
- FR-004 Test `tests/test_kept033_files.py` (tasks.md), including the variational disk-loader cases.
- FR-005 Results `docs/results/033-kept-model-v5/` (records only, no `.pt`, no pack): README applying
  C0, H0, B0, V, S, Q, the reading P, D1 to D7 and the decision table, with limits, expectation vs
  outcome and an **ELI5**; roadmap bullet, ledger rows, handoff note.

## ELI5

We have two kinds of model. One only reads body poses from silhouettes; we used it for the last few
experiments because it is simple. The other is the one we want to keep: it reads the pose, redraws
the picture, and can invent new bodies. With the simple one we learned that showing more different
poses makes it better. Now we check whether that is also true for the one we keep.

We already trained the keeper once, on 6,400 poses. We train it again in the same way and for the
same number of steps, but with 25,600 poses, and test it on the same pictures. If its pose error
falls by at least 4.2 mm, the lesson carries over. If it only just passes, we say so with a special
label instead of celebrating. We also ask it to invent 1,024 bodies and count the proper ones (last
time 426), and check that its redrawn pictures are not more than 5 % worse. The old model's file is
gone, but its scores are written down; to be sure they still count, we first repeat the very
beginning of its training and check that we get the same numbers. It is one run, so the answer is a
strong hint, not a proof, and the operator decides what comes next.
