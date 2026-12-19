# Feature Specification: Direct regression

**Feature Branch**: `025-direct-regression` (stacked on `024-seed-spread` at `8eaf6af`)
**Created**: 2026-12-19
**Status**: Scope and decisions fixed by the lead 2026-12-19; design by the slice orchestrator.
Every rule below is pre-registered before any result.
**Input**: is the VAE earning its keep for pose reading? The 10-epoch control (128-d VAE, β 0.1,
pose head λ 0.03 on μ) reads pose at 79.40 / 81.05 / 81.49 mm (test, seeds 0 / 1 / 2). Would
the same encoder and the same pose head, trained on the pose loss alone, read pose better?

## Settled context (committed records, verified 2026-12-19 at `8eaf6af`)

- Control = V1-short, `configs/smpl_proc_v3/ae_l128_vae_beta0.1_pose_l0.03_e10.yaml`, three
  recorded seeds (all trained at a commit whose `src/`, `uv.lock`, `pyproject.toml` equal
  `c5d962c`'s; dirty false):

  | seed | test head (mm) | val head (mm) | test MSE | scored epoch | record |
  |---|---|---|---|---|---|
  | 0 | 79.4009 | 81.8733 | 0.0020855 | 10 (best_val = final) | `docs/results/022-head-on-z/ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T223100Z` |
  | 1 | 81.0527 | 83.588 | 0.00211463 | 10 | `docs/results/024-seed-spread/ae-l128-vae-beta0.1-pose-l0.03-e10-seed1-smpl_proc_v3-20261210T004320Z` |
  | 2 | 81.4862 | 83.8008 | 0.00219787 | 10 | `docs/results/024-seed-spread/ae-l128-vae-beta0.1-pose-l0.03-e10-seed2-smpl_proc_v3-20261210T014437Z` |

  Control mean test head **80.6466 mm** (quoted as 80.65); range 2.0853 mm (quoted as 2.09).
- No 10-epoch record of a plain (non-variational) AE with a pose head exists. The only plain
  AE + head λ 0.03 records (L2, `ae_l128_pose_l0.03*.yaml`, slice 019) are 60-epoch runs and must
  not be compared with 10-epoch numbers (handoff 2026-12-10 section 5).
- Container state 2026-12-19: warm (dataset, SMPL file, anchor marker
  `data/headz022_anchor.ok`, `.venv` present; 4 cores, 15.7 GB available).

## Mechanism: pose-only training with no training-code change

The trainer's loss is `recon [+ γ·grad] [+ β·KL/(H·W)] + λ·pose` (`train/trainer.py`
`train_epoch`). There is no key that switches the reconstruction term off. Two ways were
weighed:

1. **Chosen: config only.** Arm D = the plain AE (`variational: false`, `beta: 0.0`, so no KL
   and no sampling noise) with the pose weight raised from λ 0.03 to **λ = 10,000**. The
   encoder's gradient is `∇recon + λ·∇pose`; at λ 10,000 the reconstruction term carries 10⁻⁴
   of the pose term's weight (in the control it carries 33× the pose term's weight, a
   3.3 × 10⁵-fold shift). Adam (AdamW, weight decay 0) normalises each parameter's step by its
   own gradient scale, so multiplying the pose loss by a constant does not change the head's or
   the encoder's step size (up to ε = 10⁻⁸, which becomes even smaller relative to the scaled
   gradients). In float32 the reconstruction part of the encoder gradient then sits at or
   below the rounding level of the summed gradient: the encoder and head train on pose alone
   for practical purposes. The decoder still trains (its only gradient is the reconstruction
   term), but it never feeds back into the encoder beyond that 10⁻⁴ share. It is a by-product,
   not part of the comparison.
2. Rejected: a `recon_weight` key (default 1.0, 0 skips the decoder). It is exact (zero
   reconstruction gradient) and would make arm D about twice as fast (the decoder is ≈ 64 %
   of the convolution multiply-adds), but it changes `src/`. That breaks the control-reuse
   check, so it needs a control rerun (≈ 57 min) plus a reproduction tolerance. Total compute
   comes out about the same (≈ 204 min against ≈ 228 min). It stays the fallback if the lead
   rejects the λ approximation (see "Fallback").

Consequences of option 1:

- `git diff --quiet c5d962c HEAD -- src/ uv.lock pyproject.toml` stays exit 0: the three
  recorded control seeds are reused and **no control rerun is needed**. This slice changes
  only configs, one file-level test and one queue script.
- Arm D still runs the decoder, so it costs as much as the control: **≈ 54–60 min per 10-epoch
  arm** (measured control: 3,241 / 3,519 / 3,631 s wall). It is not faster.
- Arm D's `val_loss` (the per-epoch reconstruction MSE) does not track pose, so selecting
  weights by it would be arbitrary. Arm D therefore scores the **final** epoch
  (`select_weights: final`). All three control seeds scored epoch 10 (best_val selected the
  final epoch), so the selection rule is the same in practice.
- Init and data order: `_setup` builds the AE (no `logvar` layer when not variational) and then
  the head from the seeded global RNG. So arm D at seed s and arm P at seed s start from
  identical encoder, decoder and head weights and see the same batch order. The control at seed
  s shares the encoder and decoder init and the batch order (its `logvar` layer is built after
  the decoder), but its head init differs, because the head is drawn after `logvar`.

## Clarifications

### Session 2026-12-19 (lead decisions, not to be reopened)

- Q1 Branch `025-direct-regression` from `024-seed-spread`; never `main`; no pull request.
- Q2 Arms (all 10 epochs, cosine horizon 10, batch 64, lr 1e-3, AdamW wd 0, data order by
  `seed`, evaluation as the control's: val + test, pose head MPJPE on μ = encoder output):
  - **D (direct)**: plain AE + head, λ 10,000, `select_weights: final`; seeds **0, 1, 2**.
  - **P (plain AE)**: plain AE + head λ 0.03 (the control without the KL and without sampling
    noise), `select_weights: best_val` as the control; seed **0**. In scope: it separates
    "the KL costs pose" from "reconstruction costs pose" and costs one arm.
  - No prior sampling (the plain AE has no prior), no probe, no round trip.
- Q3 Control reuse: the three recorded seeds are reused only if
  `git diff --quiet c5d962c HEAD -- src/ uv.lock pyproject.toml` exits 0 at run time. The queue
  checks it in its preflight and stops with `QUEUE_INCOMPLETE` if it does not (this slice never
  changes those paths, so a failure means something else changed them; report to the lead).
  Checked 2026-12-19 at `8eaf6af`: exit 0.
- Q4 Budget: 4 arms × ≈ 57 min ≈ 228 min → **two or three tracked tasks of ≤ 2 h**. The queue is
  idempotent and resumes per epoch. Order D0, D1, D2, P (most important first: D0 and D1 make a
  verdict possible).

## Pre-registered report and rules (fixed 2026-12-19, before any result)

- **Metric**: test head error = `splits.test.pose_head.mpjpe_mm` of each train run's
  `metrics.json` (mm). Per arm: per-seed values and their mean. Also reported per seed: val head
  error (`splits.val.pose_head.mpjpe_mm`), final `train_pose` (last row of `history.csv`) and
  the scored epoch.
- **Control mean** C̄ = (79.4009 + 81.0527 + 81.4862) / 3 = **80.6466 mm**.
- **Margin** M = **4.2 mm** (twice the control's three-seed range, 2.09 mm, rounded).
- **R1 (verdict)**, on D̄ = mean test head over the arm-D seeds that finished:
  - **DIRECT_BETTER** if D̄ ≤ C̄ − M = **76.4466 mm**;
  - **VAE_BETTER** if D̄ ≥ C̄ + M = **84.8466 mm**;
  - **TIE** otherwise.
  Applied once, mechanically, to the mean over the seeds run. Values are compared unrounded.
- **Missing data**: a D seed whose run aborted (`aborted.json`) or lacks `metrics.json` after the
  last tracked task is excluded and listed. If fewer than **two** D seeds finished, R1 is
  **INCOMPLETE** (no verdict).
- **R2 (descriptive, arm P, single seed; no verdict)**: seed-matched at seed 0, with
  C₀ = 79.4009, P₀ = arm P test head and D₀ = arm D seed-0 test head:
  - total gap G = C₀ − D₀; KL share K = C₀ − P₀; reconstruction share R = P₀ − D₀ (G = K + R).
  - If |G| < 2.09 mm (inside the control's seed range), report "no seed-0 gap to split".
  - Otherwise report K / G: ≥ 2/3 → "mostly the KL"; ≤ 1/3 → "mostly reconstruction";
    between → "both". State that one seed per arm cannot separate these from seed noise
    (± ≈ 2 mm).
  If P or D0 is missing, R2 is INCOMPLETE.
- **Reconstruction numbers of arm D**: arm D's `ae` image metrics come from a decoder fitted to
  a pose-only encoder. They are **not** a reconstruction result and are left out of the main
  table. At most one descriptive line, labelled "decoder fitted to a pose-only latent (not a
  reconstruction result)". Arm P's image MSE is a real reconstruction number and is shown
  next to the control's as a descriptive extra.
- **What each verdict means for the roadmap** (fixed now; the README copies the one that
  fires):
  - DIRECT_BETTER: at 10 epochs the VAE costs at least 4.2 mm of pose accuracy. Pose-reading
    work should start from a direct regressor, and the VAE stays only where reconstruction or
    generation is the goal. Before any architecture decision, confirm at 60 epochs (one D run).
  - TIE: reconstruction and KL cost no pose accuracy beyond 4.2 mm at 10 epochs. Keep the joint
    model as the pose base (it also reconstructs and generates); no direct-regression branch.
  - VAE_BETTER: reconstruction with KL helps pose reading by at least 4.2 mm at 10 epochs. Keep
    the joint model; a later slice may test a larger head λ.
- **Limits** (stated in the results README):
  - 10 epochs, not 60. 10-epoch head errors (≈ 80 mm) are not 60-epoch ones (V1: 64.8 mm), and
    the gap between arms may change with training length.
  - λ 0.03 gives the control's pose loss a small share of its objective. So this compares "pose
    as a side task" with "pose as the only task", not "VAE vs no VAE at a tuned λ".
  - Arm D is pose-only up to a 10⁻⁴ relative weight on reconstruction (λ 10,000 instead of an
    exact zero; see "Mechanism").
  - Synthetic silhouettes only (`smpl_proc_v3`).
  - The direct model cannot generate, and its reconstruction is not a goal. A DIRECT_BETTER
    verdict speaks only to pose accuracy.
  - Arm D has no `logvar` layer and scores its final epoch. The control scored its final
    epoch too (best_val = epoch 10 in all three seeds).
  - Arm P is one seed. R2 is a reading, not a test.
- **Expectation** (orchestrator, before the run; not a rule): D̄ ≈ 70–77 mm (DIRECT_BETTER or a
  TIE near the lower bound); P₀ ≈ 76–80 mm. Stated so the outcome can be compared; nothing
  depends on it.

## Fallback (only if the lead rejects the λ approximation before the run)

Add `recon_weight` (TrainConfig + Objective + `LEGACY_VALUES` default 1.0; 0 skips the decode
and the per-epoch val MSE, requires `variational: false`, `pose_weight > 0`,
`select_weights: final`, gradient / mask / dropout off), with a frozen-loop bit-identity test as
in `tests/test_train_head_on_z.py`. Then add one control rerun at seed 0 that must reproduce the
recorded test head and test MSE: exactly, or within 1.0 mm / 2 % if the CPU differs. That design
is not specified further here.

## Functional requirements

- FR-001 Arm D configs `configs/smpl_proc_v3/ae_l128_direct_e10_seed{0,1,2}.yaml`: equal to the
  control config except `run_name` (`ae-l128-direct-e10-seed{N}-smpl_proc_v3`), `seed` (N),
  `variational: false`, `beta: 0.0`, `pose_weight: 10000.0`, `select_weights: final`.
- FR-002 Arm P config `configs/smpl_proc_v3/ae_l128_pose_l0.03_e10.yaml`: equal to the control
  config except `run_name` (`ae-l128-pose-l0.03-e10-smpl_proc_v3`), `variational: false`,
  `beta: 0.0`.
- FR-003 Queue `docs/campaign-scripts/direct025_queue.sh`, modelled on `seed024_queue.sh`: lock,
  memory preflight, data / hash / anchor / config / `src/` clean / control-reuse / SMPL
  preflight, OOM guard, resume per epoch, two passes, train only, terminal lines `QUEUE_DONE`
  / `QUEUE_INCOMPLETE` / `MEMORY_STOP`.
- FR-004 File-level test `tests/test_direct025_files.py`.
- FR-005 Results `docs/results/025-direct-regression/` (records only, no `.pt`) and a README
  that applies R1 and R2 mechanically, with limits, expectation vs outcome and an **ELI5**
  section; roadmap bullet; results-ledger rows; handoff note.
- No file under `src/`, `scripts/`, `uv.lock`, `pyproject.toml`, and no existing config, test or
  campaign script changes.
