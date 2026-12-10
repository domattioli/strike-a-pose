# Feature Specification: Seed spread

**Feature Branch**: `024-seed-spread` (slice `024-seed-spread`, stacked on `023-beta-up` at `03e3652`)
**Created**: 2026-12-10
**Status**: Scope and rules fixed by the lead 2026-12-10 (from `docs/reference/next-directions.md`
D2); design by the slice orchestrator. Rules below are pre-registered before any result.
**Input**: every verdict of slices 021–023 compares single training-seed-0 runs; their 2 sd tests
cover only the noise of drawing 1,024 prior samples, not training-seed variation (handoff
2026-12-10 section 5). This slice measures a rough training-seed range at the 10-epoch control.

Settled context (committed records, verified 2026-12-10 at `03e3652`):

- Control = **V1-short**: `configs/smpl_proc_v3/ae_l128_vae_beta0.1_pose_l0.03_e10.yaml`
  (128-d VAE, β 0.1, pose head λ 0.03 on μ, 10 epochs, cosine horizon 10, early stop null,
  **seed 0**). Records: train
  `docs/results/022-head-on-z/ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T223100Z`
  and sample `docs/results/022-head-on-z/sample-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T232503Z`
  (git commit `c5d962c56b4cd3b60755ebf6ef6936be88a74632`, dirty false).
- Seed-0 numbers: prior valid **211/1024 = 20.6055 %** (fail_components 599, fail_area 214);
  test head MPJPE **79.4009 mm**; test pixel MSE **0.0020855**; final (epoch 10) `train_kl`
  **264.21579** nats.
- Recorded effects the rules refer to (prior-valid counts out of 1,024, arm − control 211):
  022 head on z 109 → **−102 counts = −9.96 pts** ("−10.0"); 023 A β 0.3 375 → **+164 = +16.02
  pts** ("+16.0"); 023 B β 0.2 362 → **+151 = +14.7 pts**
  (exactly 14.746: the brief says "+14.8", the 023 README "+14.7"; the rules use counts).
- Dataset `smpl_proc_v3` unchanged; split pin `manifest_content_sha256`
  `d3cc3594061d300552d9050f250bbd1c3bdbe5fc113033160d42d0c4a27b88f7`; anchor marker
  `data/headz022_anchor.ok`.
- Code: `seed` is an existing train key (`src/strike_a_pose/train/config.py`, default 0);
  **nothing under `src/`, `uv.lock` or `pyproject.toml` changes in this slice**.

## What the training `seed` changes (confirmed from the code, 2026-12-10)

Read from `src/strike_a_pose/train/trainer.py`, `objective.py`, `runlog.py` and
`src/strike_a_pose/eval/sample.py` at `03e3652`:

| Thing | Driven by training `seed`? | Where |
|---|---|---|
| Weight init of the AE and the pose head | **yes** | `_setup`: `seed_everything(cfg.seed)` (Python, NumPy, global torch RNG) before `ConvAutoencoder(...)` and `PoseHead(...)` are built |
| Data order (per-epoch shuffle) | **yes** | `torch.Generator().manual_seed(cfg.seed)` → `torch.randperm(n, generator=gen)` in `train_epoch` |
| VAE reparameterisation noise | **yes** | `reparameterize`: `torch.randn_like(mu)` on the global torch RNG seeded by `seed_everything(cfg.seed)` |
| Train / val / test split | no — fixed | read from the committed `splits/smpl_proc_v3.json` |
| Dataset content | no — fixed | `data/generated/smpl_proc_v3`, content hash pinned above |
| Sampling draw (the 1,024 z of the prior test) | no — fixed | sample config `seed: 0`: `seed_everything(0)` and `torch.Generator().manual_seed(0)` in `eval/sample.py`, independent of the training seed |
| Validity area bounds | no — fixed | percentiles of the train split's areas (`eval/sample.py`) |
| Shift / dropout draws | none drawn | `shift_px: 0` and `dropout: 0.0` in the control: no RNG call |

So `seed` varies all three things the comparison needs varied (init, data order, VAE noise) and
none of the things it needs fixed. On resume, every RNG state is restored from the checkpoint
(`_rng_state` / `_set_rng_state`), so a resumed run continues its own seed's streams. The same
1,024 z vectors are decoded by each seed's model.

## Clarifications

### Session 2026-12-10 (lead decisions, not to be reopened)

- Q1 Runs: two new 10-epoch runs identical to the control config except `seed: 1` (S1) and
  `seed: 2` (S2) and their `run_name`s; each followed by the standard 1,024-sample run with
  sampling seed 0 (sample config identical to the control's except `run_name` and the
  checkpoint placeholder; no reference checkpoint). Order: S1 (train, sample), then S2 (train,
  sample). No probe, no round trip.
- Q2 Seed-0 reuse: the recorded seed-0 run is reused **only if**
  `git diff --quiet c5d962c HEAD -- src/ uv.lock pyproject.toml` exits 0 at run time (the 023
  rule). The queue checks it in its preflight. If it does not exit 0, seed 0 is **rerun** as a
  third arm after S1 and S2 (configs `*_e10_c024.yaml`, distinct run names) and the rerun
  replaces the record in the table; this needs a second tracked task. Checked 2026-12-10 at
  `03e3652`: exit 0. This slice must not change training code.
- Q3 Budget: one 2-hour tracked task (≈ 2 × (54 min train + 2 min sample) + ≈ 1 min preflight
  ≈ 113 min — tight). The queue is idempotent and resumes training per epoch, so a second
  tracked task finishes whatever the first did not.

## Pre-registered report and rules (fixed 2026-12-10, before any result)

- **P1 Table**: for seeds 0, 1, 2: prior-valid count out of 1,024 and %, test head MPJPE (mm),
  test pixel MSE, final train KL (last row of `history.csv`, `train_kl`). For each column: mean
  of the three and range (max − min). Val head / MSE, failure mix and recon valid are shown as
  descriptive extras.
- **R1 (read-across rule)**: let *range_pts* = 100 × (max count − min count) / 1024 over the
  three seeds' prior-valid counts. If *range_pts* ≥ 8.0 (equivalently, count range ≥ 82), the
  022 and 023 verdicts are re-labelled **"single-seed, within seed range"**; otherwise
  (count range ≤ 81) they **stand**. Applied mechanically, once, to all three verdicts together.
- **R2 (descriptive)**: for each recorded effect — 022 (−102 counts, −10.0 pts), 023 A (+164,
  +16.0 pts), 023 B (+151, +14.7 pts) — state whether |effect| **exceeds** the observed range
  (|effect counts| > count range: "exceeds"; otherwise "does not exceed"). No test, no p-value.
- **Missing data**: if a seed's training aborts or its sample run is missing after the queue's
  second tracked task, P1 reports it as INCOMPLETE and R1 / R2 are reported **INCOMPLETE**
  (not applied to two seeds).
- **Limits (stated in the results README)**: three seeds give a rough range, not a variance
  estimate; a 10-epoch spread may differ from a 60-epoch spread (the 021 bar and the V1-vs-V2
  reading are 60-epoch); nothing here reopens the closed 021 goal (PARTIAL final) — R1 changes
  labels only, no decision.
  The spread is measured at β 0.1 with the head on μ only: applying it to the head-on-z and
  β 0.2 / 0.3 arms assumes their seed spread is similar, which is unmeasured (added by the lead's
  adversarial read, 2026-12-10, before any result).
- **Expectation** (orchestrator, before the run, not a rule): range of prior valid ≈ 3–6 pts
  (R1 does not fire), head within ≈ ±2 mm, MSE within ≈ ±3 %. Stated so the outcome can be
  compared, nothing depends on it.

## Functional requirements

- FR-001 Train configs `configs/smpl_proc_v3/ae_l128_vae_beta0.1_pose_l0.03_e10_seed1.yaml` and
  `…_seed2.yaml`: equal to the control config except `seed` (1, 2) and `run_name`
  (`ae-l128-vae-beta0.1-pose-l0.03-e10-seed1-smpl_proc_v3`, `…-seed2-…`).
- FR-002 Sample configs `configs/smpl_proc_v3/sample_l128_vae_beta0.1_pose_l0.03_e10_seed1.yaml`
  and `…_seed2.yaml`: equal to the control sample config except `run_name`
  (`sample-l128-vae-beta0.1-pose-l0.03-e10-seed1-smpl_proc_v3`, `…-seed2-…`) and the checkpoint
  placeholder; `seed: 0`, `n_samples: 1024`, no reference checkpoint.
- FR-003 Seed-0 rerun configs `ae_l128_vae_beta0.1_pose_l0.03_e10_c024.yaml` /
  `sample_…_e10_c024.yaml` (used only per Q2): control except `run_name`
  (`…-e10-c024-smpl_proc_v3`).
- FR-004 Queue `docs/campaign-scripts/seed024_queue.sh` modelled on `beta023_queue.sh`: lock,
  preflight (data complete, content hash, anchor, configs load with seeds 1 / 2, `src/` clean,
  Q2 check deciding the rerun arm, SMPL file), OOM guard, resume per epoch, two passes,
  terminal lines `QUEUE_DONE` / `QUEUE_INCOMPLETE` / `MEMORY_STOP`.
- FR-005 File-level test `tests/test_seed024_files.py` (configs equal the control up to the
  named keys; queue syntax, needles and order).
- FR-006 Results `docs/results/024-seed-spread/` (records only, no `.pt`) and README applying
  P1, R1, R2 mechanically, with limits and an **ELI5** section.
