# Feature Specification: Fitted latent prior diagnostic

**Feature Branch**: `027-fitted-prior` (stacked on `025-direct-regression` at `5528474`)
**Created**: 2026-12-20
**Status**: Design. Scope fixed by the lead 2026-12-20; details decided by the slice orchestrator.
Every rule below is pre-registered before any result.

**This slice is descriptive only.** The 021 goal ("one model whose N(0, I) samples are valid")
is closed as **PARTIAL final** (operator, 2026-12-10), and this slice does not reopen it: 021
research R1 / R7 rejected a fitted prior as "a second model", and nothing measured here counts
toward that goal line. The operator asked for this measurement as a side diagnostic
(next-directions D3). No model is trained; no training code changes.

**Input**: decoded N(0, I) samples of the 10-epoch VAEs are valid far less often than
reconstructions (β 0.1 seed 0: 211/1024 prior vs 793/1024 val reconstructions). Is that because
the encoder's codes do not fill the standard normal ("prior holes")? Test: draw latents from
densities fitted to the encoder's μ on the training set, decode them, and score them with the
same scorer as `strike-a-pose-eval sample`.

## Settled context (verified 2026-12-20)

- Scorer (`src/strike_a_pose/eval/sample.py`): a decoded image is **valid** when its foreground
  (`x > 0.075`) is non-empty, its area lies inside the 1st–99th percentile band of the 51,200
  train masks' areas (**[2642, 4662] px** on `smpl_proc_v3`), and its largest 8-connected
  component holds ≥ 95 % of it. Failures are counted as `empty`, `area` or `components`.
  `nn_mse` = exact MSE to the nearest of the 51,200 train images (L2 search in float32 chunks
  of 2,048, then float64 MSE). Prior z = `torch.randn(1024, 128,
  generator=torch.Generator().manual_seed(0))`; decoding in batches of 256. Val
  reconstructions = decoded μ of the first 1,024 val images (loader order), batches of 256.
- Images are 256 × 192 = 49,152 px. The train set as uint8 is 2.52 GB; it is the dominant
  memory cost. The recorded sample runs peaked at ≈ 5.3 GB RSS in 103–154 s (4 threads).
- Checkpoints in `/home/user/strike-a-pose/runs/` (ephemeral; all 10-epoch, 128-d, head λ 0.03
  on μ; each folder has `best.pt` and `checkpoint.pt`; every recorded sample run used `best.pt`
  = epoch 10, and its SHA-256 equals the one in the committed `samples.json`):

  | name | β | train seed | prior valid (recorded) | fail area / comp. | val recon valid | `best.pt` SHA-256 (prefix) | committed sample record |
  |---|---|---|---|---|---|---|---|
  | beta0.1-seed0 | 0.1 | 0 | **211**/1024 | 214 / 599 | 793/1024 | `f87defef941c` | `docs/results/022-head-on-z/sample-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T232503Z` |
  | beta0.1-seed1 | 0.1 | 1 | 251 | 288 / 485 | 781 | `dec4bfcb51ce` | `docs/results/024-seed-spread/…seed1…` |
  | beta0.1-seed2 | 0.1 | 2 | 221 | 468 / 335 | 747 | `573b3075ac59` | `docs/results/024-seed-spread/…seed2…` |
  | head-on-z | 0.1 (z) | 0 | 109 | 214 / 701 | 809 | `d6fdc3d7a619` | `docs/results/022-head-on-z/` |
  | beta0.2 | 0.2 | 0 | 362 | 205 / 457 | 752 | `461cdf41477e` | `docs/results/023-beta-up/` |
  | beta0.3 | 0.3 | 0 | **375**/1024 | 311 / 338 | 727/1024 | `225085998ab3` | `docs/results/023-beta-up/sample-l128-vae-beta0.3-pose-l0.03-e10-smpl_proc_v3-20261209T224312Z` |

  No 60-epoch checkpoint exists (the 60-epoch head-on-z folder stopped at epoch 4 of a
  60-epoch cosine horizon and is not usable). Training-seed range of the β 0.1 control: 40
  counts (slice 024).
- `git diff --quiet c5d962c HEAD -- src/strike_a_pose/train uv.lock pyproject.toml` exits 0 at
  `5528474`.
- Decoder determinism across thread counts: decoding the first 64 prior z of beta0.1-seed0 at
  2 and at 4 threads gave bit-identical images (checked 2026-12-20). The run uses 2 threads.
- The worktree's code runs with the main checkout's environment, no second `.venv`:
  `PYTHONPATH=/home/user/sap-fp/src /home/user/strike-a-pose/.venv/bin/python` imports
  `/home/user/sap-fp/src/strike_a_pose` (checked; `PYTHONPATH` precedes the editable install's
  path). The full suite runs that way: 682 passed, 1 skipped at `5528474`.

## Clarifications

### Session 2026-12-20 (lead frame; orchestrator decisions marked "decided")

- Q1 Branch `027-fitted-prior` from `025-direct-regression`, in the worktree `/home/user/sap-fp`.
  Never `main`; no pull request. The main checkout `/home/user/strike-a-pose` is only read
  (data, checkpoints, `.venv`); nothing is written there.
- Q2 Checkpoints (decided): **beta0.1-seed0** (primary; the recorded control) and **beta0.3**
  (secondary). Why beta0.3: it asks whether a higher β leaves less for a fitted prior to gain,
  and it costs ≈ 20 min more in the same process (one data pass serves both encoders).
  β 0.2 is not added: 023 found β 0.2 and 0.3 within 1 pt of each other, so β 0.3 alone
  carries the β question. Seeds 1 and 2 are not added (budget ≈ 1 h); the 40-count seed range
  enters the rules as the noise unit instead. Head-on-z is out of scope.
- Q3 Samplers (all decode 1,024 latents with the checkpoint's decoder; `eps` = the recorded
  prior z, i.e. `torch.randn(1024, d, generator=Generator().manual_seed(0))`, shared by every
  Gaussian-family sampler so comparisons are paired):

  | set | kind | latent |
  |---|---|---|
  | `prior` | baseline + harness | `eps` |
  | `prior_t0.85`, `prior_t0.7` | temperature | `T · eps` |
  | `diag` | fitted | `m + s ⊙ eps`; m, s² = per-dimension mean and variance of train μ |
  | `full` | fitted | `m + L eps`; `L Lᵀ` = covariance of train μ |
  | `full_agg` | fitted (decided, added) | `m + L' eps`; `L' L'ᵀ` = cov(μ) + diag(mean σ²) |
  | `gmm10`, `gmm50` | fitted | component k ~ weights (own generator, seed 1), then `m_k + L_k eps` |
  | `agg_post` | reference | random train image i (seed 2): `μ_i + σ_i ⊙ eps` |
  | `recon_train` | ceiling | `μ_i` of the same 1,024 train images |
  | `recon_val` | harness + copy reference | μ of the first 1,024 val images |
  | `real_heldout` | reference (once) | the 1,024 real val images themselves, not decoded |

  Every fit uses train μ only (51,200 images); covariances are population (divide by N),
  computed in float64, with `reg_covar` = 1e-4 added to the diagonal (decided: inactive
  dimensions have var(μ) near 0; 1e-4 keeps every Cholesky factor finite and is far below the
  active dimensions' variance). GMMs: full covariance, torch EM, float64. Init (decided):
  k-means++ seeding (generator seed `em_seed` 0) plus 10 Lloyd iterations; EM starts with an
  M-step from those hard assignments. A prototype with "K random points as means, global
  covariance" init stalled in a two-components-on-both-clusters solution for 2 of 5 seeds on
  two well-separated clusters; the k-means++ init recovered them for 8 of 8. At most 100
  iterations; stop when the mean per-point log-likelihood changes by < 1e-3 nats
  (scikit-learn's default tolerance). Prototype cost at 2 idle threads on 51,200 × 128
  float64: ≈ 4.5 s per iteration for K = 50, ≈ 0.9 s for K = 10. No scikit-learn, no new
  dependency.
- Q4 Posterior vs μ-fitted sampling (decided; why `full_agg` and `agg_post` are in). The decoder
  was trained on z ~ q(z | x) = μ + σ ⊙ ε, so the region it decodes well is the aggregate
  posterior: the cloud of μ widened by each image's σ. A density fitted to μ alone is
  narrower than that region by ≈ mean σ² per dimension, so part of any gain from `diag` /
  `full` could come from sampling the dense core rather than from the right shape: the same
  thing low temperature does. Three controls separate those readings: the temperature sets
  (pure shrinkage of N(0, I)), `full_agg` (the moment-matched Gaussian of the aggregate
  posterior: same shape as `full`, the decoder's training width), and `agg_post` (sampling
  the aggregate posterior itself; it re-uses real train images, so it is expected to "copy"
  and is a reference, not a candidate).
- Q5 Copy guard (decided; departure from the lead's wording justified). Reference statistic =
  `nn_mse` of `recon_val`: decoded μ of held-out images, blurred by the same decoder as every
  sampler but not in the train set. Threshold `c` = the 5th percentile of the 1,024 `recon_val`
  nn_mse values (`torch.quantile`, linear). `copy_count(set)` = samples with nn_mse < c. A set
  is **COPYING** when `copy_count ≥ ceil(2 × 0.05 × 1024) = 103` (twice the held-out rate).
  The held-out **real** images' nn_mse (`real_heldout`) is reported beside it, as the lead
  asked, but is not the threshold: real images are sharp, decoded samples are blurred, so a
  real-image threshold would flag nothing. Guard check: `recon_train` (decoded μ of train
  images: copies by construction) must come out COPYING; if it does not, the guard is void.
  Also reported, no rule: `unique_nn` (distinct nearest train images among the 1,024).
- Q6 Harness (lead). Before anything counts, per checkpoint, the tool recomputes `prior` and
  `recon_val` and compares them with the committed sample record: equal valid count,
  `fail_empty`, `fail_area`, `fail_components`, `n` (exact), `foreground_px_mean` equal at 6
  significant digits, area bounds equal, checkpoint SHA-256 equal. `nn_mse_mean` is compared
  for information only (nearest-neighbour ties may resolve differently). A mismatch stops the
  run (exit 3) with a harness-only record; nothing of that checkpoint counts. A checkpoint
  whose SHA-256 or sampling settings differ from the record is refused before any compute
  (exit 2).
- Q7 Compute (lead budget ≈ 1 h CPU, one tracked task ≤ 2 h, alongside a possible slice 026
  training run on the same 4-core, 15 GB machine): one process, `torch.set_num_threads(2)`
  and `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`; one pass over the train PNGs that builds the
  uint8 train array and encodes μ, log σ² for both checkpoints in the same batches (no second
  copy of the train set); one decoded set (≈ 200 MB) held at a time. Expected wall
  **45–60 min** (worst case ≈ 80 min if both K = 50 fits run all 100 iterations under
  contention), expected peak RSS **≈ 5.5 GB** (≤ 6 GB); with 026's 6.1 GB peak the machine
  stays near 11.6 GB of 15 GB. Guards: refuse to start when `MemAvailable` < 7,000 MB (exit 5,
  nothing written); stop with a partial record when the process's peak RSS passes 8,000 MB.
- Q8 Placement: new eval module + config module + CLI subcommand `strike-a-pose-eval
  fitted-prior`, unit tests on tiny synthetic data, one config file. No change to training
  code, `uv.lock` or `pyproject.toml`.

## Pre-registered rules (fixed 2026-12-20, before any result)

All counts are out of n = 1,024. `N0` = the checkpoint's harness-verified `prior` count
(211 for beta0.1-seed0, 375 for beta0.3). "2 sd test" = `compare_prior` in
`src/strike_a_pose/eval/generative.py` (two-proportion, diff > 2 sd → HELPS). Noise unit =
the 40-count training-seed range from 024.

- **H1 harness**: per Q6, exactly 211 (fail area 214, comp. 599, empty 0) and 793 val recon
  (fail area 231) for beta0.1-seed0; exactly 375 (311 / 338 / 0) and 727 val recon (296 area,
  1 comp.) for beta0.3; area bounds [2642.0, 4662.0]. Fail → that checkpoint reports nothing
  else; the run stops.
- **G1 copy guard validity**: `recon_train` must be COPYING. If not, every COPYING flag of
  that checkpoint is "guard void" and any CONFIRMED below is labelled "CONFIRMED (copy guard
  void)".
- **R1 prior holes** (per checkpoint). Candidates = the fitted sets `diag`, `full`,
  `full_agg`, `gmm10`, `gmm50` that are not COPYING. `best` = the largest candidate count;
  `gain` = best − N0.
  - **CONFIRMED**: gain ≥ 80 (two seed ranges) and the 2 sd test says HELPS.
    beta0.1-seed0: best ≥ **291**. beta0.3: best ≥ **455**.
  - **NOT CONFIRMED**: gain ≤ 40 (inside one seed range).
    beta0.1-seed0: best ≤ **251**. beta0.3: best ≤ **415**.
  - **WEAK**: anything between (252–290; 416–454).
  - **NO ELIGIBLE SAMPLER**: every fitted set is COPYING.
  The 80-count bar is ≈ 4 sd at these rates, which also covers picking the best of five.
- **R2 readings** (descriptive labels, per checkpoint; "clear" = |difference| ≥ 40 counts and
  the 2 sd test agrees in sign):
  - R2a shape: `full` − `diag`: "correlations help" / "correlations hurt" / "no clear difference".
  - R2b width: `full_agg` − `full`: "posterior width helps" / "posterior width hurts" / "no clear difference".
  - R2c modes: max(`gmm10`, `gmm50`) − `full`: "modes help" / "modes hurt" / "no clear difference".
  - R2d shrinkage: max(`prior_t0.85`, `prior_t0.7`) − N0: ≥ 80 "shrinking N(0, I) closes the
    gap"; ≤ 40 "shrinking does not help"; else "weak".
  - R2e gap closed: (best − N0) / (`recon_train` − N0), a number (none if the denominator ≤ 0).
- **R3 β question** (only if both checkpoints pass H1): gain(beta0.1-seed0) − gain(beta0.3)
  ≥ 40 → "higher β leaves less to gain"; ≤ −40 → "higher β leaves more to gain"; else
  "no clear difference".

### Lead review 2026-12-20 (adversarial reading, before any code or result)

Rules H1, G1, R1, R2, R3 stand as written. Rulings on the designer's four doubts:

- Copy reference = val reconstructions, not real images: **accepted**. A real-image threshold
  compares sharp images with blurred samples and would flag nothing. Known weak point, stated
  now: `recon_train` may sit only a little closer to the train set than `recon_val` at this
  blur level, so G1 may come out void. That case is already ruled (label "copy guard void");
  no rule changes after the result.
- EM init k-means++ plus 10 Lloyd steps: **accepted** (fixed seed, deterministic, tested).
- EM tolerance 1e-3 nats per point, at most 100 iterations: **accepted**. A GMM that stops
  unconverged at 100 iterations still counts; the README states `converged` and `n_iter`.
- 2-thread bit-identity checked on 64 samples only: **accepted, with one fallback fixed now**.
  H1 itself checks all 1,024 samples exactly at run time. If H1 fails at 2 threads, exactly one
  rerun with `--threads 4` (the recorded runs' setting) is allowed; if that passes, its results
  count and the README reports both. A second failure is final: nothing counts.

Reading notes fixed now (no rule change): `copy_count` is taken over all 1,024 samples, valid
or not; a CONFIRMED that comes with R2d "shrinking N(0, I) closes the gap" or R2b "posterior
width hurts" is reported as "mostly scale, not shape" per the outcome lines above.

### What each outcome means (one line each)

- CONFIRMED: the decoder can draw valid bodies far more often when sampled where the encoder
  puts its codes, so a large part of the N(0, I) failure is a mismatch between N(0, I) and
  the codes (prior holes), not a weak decoder.
- WEAK: a fitted density helps, but by no more than about two training seeds' worth of noise;
  prior holes are at most part of the story at 10 epochs.
- NOT CONFIRMED: sampling where the codes are does not help; the gap to reconstructions is in
  the decoder or in the space between codes, not in N(0, I)'s placement.
- NO ELIGIBLE SAMPLER: every fitted density only works by reproducing training images; the
  diagnostic cannot separate prior holes from memorization.
- R2d "shrinking closes the gap" together with CONFIRMED: most of the hole is plain scale
  (codes sit closer to the origin than N(0, I)), not shape.
- R2b "posterior width hurts": the core of the μ cloud is easier to decode than the region the
  decoder was trained on; part of any fitted gain is shrinkage.
- R3 "higher β leaves less to gain": β closes the same hole a fitted prior closes.
- H1 fail: the tool does not reproduce the recorded scorer; fix the harness, report nothing.
- G1 void: the copy guard cannot tell copies apart at this blur level; R1 stands only with
  that caveat.

### Expectation (orchestrator's guess, recorded separately; not a rule)

beta0.1-seed0: `recon_train` ≈ 790–820; `agg_post` ≈ 600–750 and COPYING; temperature 0.85 /
0.7 ≈ 260 / 320; `diag` ≈ 300–400; `full` ≈ 400–550; `full_agg` ≈ 350–500; `gmm10` ≈
450–600; `gmm50` ≈ 500–650, not COPYING. R1 **CONFIRMED** (≈ 75 % confident). beta0.3: gain
smaller than at β 0.1 by ≥ 40 counts (R3 "higher β leaves less to gain", ≈ 60 % confident).
D3's earlier guess: GMM 50–65 %, Gaussian 35–50 %.

## Limits (state in the results README)

- 10-epoch checkpoints only: their prior validity is about half of the 60-epoch models'. No
  60-epoch checkpoint exists; the answer may differ at 60 epochs.
- One sampling seed (0), one EM seed (0), one training seed per β. Sampling noise ≈ 2 sd ≈ 38
  counts; the 40-count seed range is a rough unit from three seeds at β 0.1 only.
- Paired samplers (shared `eps`) make the 2 sd test conservative for differences between sets.
- Descriptive only: the 021 goal stays PARTIAL final; a fitted prior is a second model.
- Validity is a silhouette check (area band, one component), not pose realism. The copy guard
  is pixel MSE to the nearest train image; it can miss copies that differ by a small shift.
- `gmm50` has ≈ 413,000 parameters fitted on 51,200 codes; overfitting toward memorization is
  possible, which is why it must pass the copy guard to count.

## Requirements

- **FR-001** `src/strike_a_pose/eval/fitted_prior.py`: Gaussian fits (full, diagonal, with
  added posterior variance), torch EM for full-covariance GMMs, samplers, a scorer that returns
  the `score_set` record plus per-sample nn_mse, the copy guard, the harness check, the R1 /
  R2 / R3 functions, and `run_fitted_prior`.
- **FR-002** `src/strike_a_pose/eval/fitted_prior_config.py`: frozen config dataclass, YAML
  loader with validation (`ConfigError`).
- **FR-003** `strike-a-pose-eval fitted-prior --config … [--run-root …] [--only NAME]
  [--threads N]`; exit codes 0 ok, 1 data, 2 config, 3 harness mismatch, 4 run dir exists,
  5 memory guard.
- **FR-004** Record: one run dir with `config.yaml`, `fitted_prior.json` (rewritten after each
  checkpoint, `complete` true at the end), `samples_<name>.png` per checkpoint,
  `run_info.json` (git, env, threads, wall, peak RSS, status).
- **FR-005** `configs/smpl_proc_v3/fitted_prior_027.yaml` (the run) and
  `configs/fitted_prior_fixture.yaml` (tests).
- **FR-006** `tests/test_fitted_prior.py`: unit tests on synthetic data (EM recovers two
  separated clusters; diagonal vs full; deterministic under seed; scorer equals `score_set`;
  rules at their boundaries), the real config pinned, and an end-to-end fixture run whose
  harness reproduces a fixture `sample` run exactly.
- **FR-007** No change to `src/strike_a_pose/train`, `uv.lock`, `pyproject.toml`; no new
  dependency; nothing under `assets/`, `data/`, `runs/` committed.

## Success criteria

- SC-001 Block B: ruff clean; full suite 682 + new tests passed (1 skipped) from the worktree.
- SC-002 Block C: H1 passes for beta0.1-seed0; the run finishes inside one 2 h task; the
  README reports every set's count, failure mix, copy count, R1 / R2 / R3 labels, limits and
  an ELI5.
