# Spec 022 amendment: paired short schedule ("headz022s")

Written 2026-12-02, **before any short-run result exists**. Amends spec.md Q5–Q7, FR-005/006/008,
SC-002/003. Everything not named here stays as in spec.md / plan.md.

## Why

The cloud container reboots whenever the session goes idle, so the planned 60-epoch V3
(≈ 6 min/epoch, 6.4 h train, 7.1 h campaign) cannot finish. The operator chose to **shorten**
the run. Realistic continuous budget: ≈ 2.5 h of wall time, everything included.

A shortened V3 cannot be compared with the 60-epoch V1/V2 records of slice 021: any difference
would mix "head on z" with "6× fewer epochs and a different LR schedule". So the comparison is
re-made at equal cost: a **paired short schedule**.

## Decision

| | V3-short | V1-short |
|---|---|---|
| Config | `configs/smpl_proc_v3/ae_l128_vae_beta0.1_pose_l0.03_headz_e10.yaml` | `configs/smpl_proc_v3/ae_l128_vae_beta0.1_pose_l0.03_e10.yaml` |
| run_name | `ae-l128-vae-beta0.1-pose-l0.03-headz-e10-smpl_proc_v3` | `ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3` |
| pose_input | `z` | `mu` |
| Sample config | `sample_l128_vae_beta0.1_pose_l0.03_headz_e10.yaml` | `sample_l128_vae_beta0.1_pose_l0.03_e10.yaml` |

- **Epochs 10** for both (measured 355–400 s/epoch on this machine → ≈ 60–62 min per run).
  2 × ≈ 62 min + end-of-run eval + 2 × ≈ 3 min sampling ≈ **2.2 h**, leaving ≈ 15–20 min slack
  in the 2.5 h budget. 11 epochs would leave < 5 min slack; 10 is the largest safe value.
- **LR schedule**: `lr_schedule: cosine` decays per step to 0 over `epochs × steps`; with
  `epochs: 10` the horizon scales with the run in both arms (identical schedule shape).
- **Early stop**: `early_stop: null` in both. The original guard (`min_epochs: 20`) could never
  fire in a 10-epoch run, so this is a no-op made explicit. Divergence guard unchanged.
- Everything else (seed 0, data, split, batch, lr 0.001, β 0.1, λ 0.03, architecture,
  `select_weights: best_val`) identical to V1/V3 and to each other; the only difference
  between the arms is `pose_input`.
- **The 4 epochs already done** (`runs/ae-l128-vae-beta0.1-pose-l0.03-headz-smpl_proc_v3-20261202T110203Z`)
  are **not reused**: they were trained under a 60-epoch cosine horizon (lr 0.000989 at
  epoch 4 vs ≈ 0.00065 under a 10-epoch horizon), so resuming would not match V1-short's
  schedule. That run is abandoned (kept on disk, not reported); do not run `headz022_queue.sh`,
  which would resume it.
- **Dropped for budget**: probes (≈ 0.6 h each) and round trips. The round-trip margin bar and
  the frozen-latent probe are not assessed in this amendment.
- **Order**: V3-short first (the arm of interest), then V1-short, then samples; V3's sample is
  taken right after V3 trains so a lost session still leaves a complete V3 record.
  Queue: `docs/campaign-scripts/headz022s_queue.sh` (copy `data/headz022s_queue.sh`), same
  preflight, lock and anchor marker (`data/headz022_anchor.ok`) as `headz022_queue.sh`.

## Pre-registered comparison (primary)

V3-short vs V1-short on the N(0, I) prior valid fraction (n 1024 each, seed 0), with
`compare_prior` (two-proportion, unpooled sd = sqrt(p3(1−p3)/1024 + p1(1−p1)/1024), threshold
2 sd), diff = p3 − p1:

- **HELPS** iff diff > 2 sd; **HURTS** iff diff < −2 sd; else **NO-DIFFERENCE**.
- At p ≈ 0.42–0.46 the sd is ≈ 0.022, so HELPS needs roughly ≥ +4.4 points (~45 more valid
  samples out of 1024).
- If either arm aborts or is missing: **INCOMPLETE** (no conclusion, no retry within this
  amendment).

This is the only inferential claim of the amendment.

## Descriptive only (no verdict)

- The 021 GOAL bars (head MPJPE ≤ 80 mm val/test; pixel MSE ≤ L2 two-seed mean × 1.05;
  prior valid ≥ 0.56) are reported for both short arms, labelled descriptive: 10-epoch models
  are not the slice's target model, so no GOAL-MET / PARTIAL verdict is issued from them.
- The 60-epoch V1 (41.6 %) and V2 (46.0 %) are shown as context, never tested against.
- Secondary paired differences (head MPJPE, pixel MSE V3-short − V1-short) are reported as
  numbers without a threshold.

## What follows from the outcome

- HELPS: "head on z" is worth a full-length V3 once a long, uninterrupted session is available
  (the original spec 022 campaign, unchanged).
- NO-DIFFERENCE or HURTS: the next step falls to spec 022 Q8's next candidate
  ("capacity or β", operator), with this result cited as the short-schedule evidence.
- The early-training caveat is stated in the report either way: a difference at 10 epochs need
  not persist at 60.
