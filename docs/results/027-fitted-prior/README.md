# 027 fitted latent prior — sampling where the codes are

Status: descriptive only. The 021 goal (one model whose N(0, I) samples are valid) stays **PARTIAL final**; a fitted prior is a second model, and nothing here counts toward that goal.

Verdict (rule R1): **CONFIRMED** at beta 0.1 seed 0 and **CONFIRMED** at beta 0.3. At beta 0.1 seed 0 the best fitted sampler is `gmm50` with 523/1024 valid against N0 = 211 (gain 312; bar 291), and it is not copying (copy count 30, flag at 103). At beta 0.3 the best is `gmm50` with 499/1024 against N0 = 375 (gain 124; bar 455). At beta 0.3 R2d fires, so by the pre-registered reading note that CONFIRMED is reported as **mostly scale, not shape**. R3: **higher β leaves less to gain** (gain 312 against 124).

Spec: `specs/027-fitted-prior/spec.md` (rules H1, G1, R1, R2, R3 fixed 2026-12-20 before any result; lead review the same day). Plan: `specs/027-fitted-prior/plan.md`. Run record: `fitted-prior-027-smpl_proc_v3-20261220T055727Z/` in this folder (`config.yaml`, `run_info.json`, `fitted_prior.json`, two sample figures). One run, one task, no rerun. No model was trained.

What was done: for each of two 10-epoch VAEs (128-d, head lambda 0.03 on mu), densities were fitted to the encoder's mu on the 51,200 train images, 1,024 latents were drawn from each density, decoded, and scored with the same scorer as `strike-a-pose-eval sample` (valid = non-empty foreground, area inside the 1st to 99th percentile band of the train masks, one component holding at least 95 %). Every Gaussian-family sampler shares the same noise `eps` as the N(0, I) baseline, so the comparisons are paired.

## Tables

Columns: valid count out of 1,024; failure mix; median MSE to the nearest train image (`nn_mse`); copy count (samples closer to a train image than the 5th percentile of `recon_val`'s nn_mse; COPYING when the count is at least 103); `unique_nn` (distinct nearest train images among the 1,024); gain against N0 with the two-proportion 2 sd label (`two_sd`). `real_heldout` is the 1,024 real val images, not decoded.

### beta0.1-seed0 (N0 = 211; copy threshold nn_mse 0.00230037)

| Set | Valid / 1024 | % | Fail area / comp. / empty | nn_mse median | Copy count | COPYING | unique_nn | Gain vs N0 (2 sd) |
|---|---|---|---|---|---|---|---|---|
| `prior` | 211 | 20.6 | 214 / 599 / 0 | 0.01002 | 0 | no | 382 | n/a |
| `prior_t0.85` | 251 | 24.5 | 362 / 411 / 0 | 0.00914 | 0 | no | 267 | +40 (HELPS) |
| `prior_t0.7` | 188 | 18.4 | 661 / 175 / 0 | 0.00896 | 0 | no | 131 | -23 (NO-DIFFERENCE) |
| `diag` | 129 | 12.6 | 693 / 202 / 0 | 0.00948 | 0 | no | 759 | -82 (HURTS) |
| `full` | 338 | 33.0 | 568 / 118 / 0 | 0.00852 | 0 | no | 868 | +127 (HELPS) |
| `full_agg` | 322 | 31.4 | 585 / 117 / 0 | 0.00857 | 0 | no | 875 | +111 (HELPS) |
| `gmm10` | 461 | 45.0 | 485 / 78 / 0 | 0.00806 | 6 | no | 926 | +250 (HELPS) |
| `gmm50` | 523 | 51.1 | 435 / 66 / 0 | 0.00773 | 30 | no | 952 | +312 (HELPS) |
| `agg_post` | 783 | 76.5 | 241 / 0 / 0 | 0.00198 | 706 | yes | 1024 | +572 (HELPS) |
| `recon_train` | 788 | 77.0 | 236 / 0 / 0 | 0.00185 | 758 | yes | 1024 | +577 (HELPS) |
| `recon_val` | 793 | 77.4 | 231 / 0 / 0 | 0.00757 | 52 | no | 988 | +582 (HELPS) |
| `real_heldout` | 1006 | 98.2 | 18 / 0 / 0 | 0.00953 | 38 | n/a (reference) | 977 | n/a |

### beta0.3 (N0 = 375; copy threshold nn_mse 0.00213753)

| Set | Valid / 1024 | % | Fail area / comp. / empty | nn_mse median | Copy count | COPYING | unique_nn | Gain vs N0 (2 sd) |
|---|---|---|---|---|---|---|---|---|
| `prior` | 375 | 36.6 | 311 / 338 / 0 | 0.00848 | 0 | no | 613 | n/a |
| `prior_t0.85` | 562 | 54.9 | 142 / 320 / 0 | 0.00749 | 0 | no | 469 | +187 (HELPS) |
| `prior_t0.7` | 634 | 61.9 | 157 / 233 / 0 | 0.00686 | 0 | no | 290 | +259 (HELPS) |
| `diag` | 228 | 22.3 | 666 / 130 / 0 | 0.00855 | 0 | no | 764 | -147 (HURTS) |
| `full` | 327 | 31.9 | 633 / 64 / 0 | 0.00817 | 0 | no | 881 | -48 (HURTS) |
| `full_agg` | 283 | 27.6 | 659 / 82 / 0 | 0.00820 | 0 | no | 899 | -92 (HURTS) |
| `gmm10` | 426 | 41.6 | 554 / 44 / 0 | 0.00758 | 9 | no | 941 | +51 (HELPS) |
| `gmm50` | 499 | 48.7 | 484 / 41 / 0 | 0.00737 | 27 | no | 960 | +124 (HELPS) |
| `agg_post` | 725 | 70.8 | 299 / 0 / 0 | 0.00239 | 399 | yes | 1022 | +350 (HELPS) |
| `recon_train` | 732 | 71.5 | 292 / 0 / 0 | 0.00212 | 518 | yes | 1024 | +357 (HELPS) |
| `recon_val` | 727 | 71.0 | 296 / 1 / 0 | 0.00723 | 52 | no | 976 | +352 (HELPS) |
| `real_heldout` | 1006 | 98.2 | 18 / 0 / 0 | 0.00953 | 33 | n/a (reference) | 977 | n/a |

Sample figures: `samples_beta0.1-seed0.png` and `samples_beta0.3.png` in the run folder.

## Rules, applied mechanically

- **H1 harness**: passed for both checkpoints at 2 threads, so the 4-thread fallback was not needed. beta0.1-seed0: `prior` 211 and `recon_val` 793 reproduced exactly, no mismatches; beta0.3: `prior` 375 and `recon_val` 727 reproduced exactly, no mismatches. Area bounds [2642.0, 4662.0].
- **G1 copy guard**: valid for both. beta0.1-seed0: `recon_train` copy count 758 (COPYING: True); beta0.3: `recon_train` copy count 518 (COPYING: True).
- **R1 prior holes**: candidates are `diag`, `full`, `full_agg`, `gmm10`, `gmm50` that are not COPYING. No fitted set was COPYING at either checkpoint, so all five were candidates. Bars: CONFIRMED needs gain >= 80 and 2 sd HELPS (best >= 291 at beta 0.1 seed 0, >= 455 at beta 0.3); NOT CONFIRMED needs gain <= 40 (best <= 251 / 415).
  - beta0.1-seed0: best `gmm50` 523, gain 312, 2 sd HELPS -> **CONFIRMED**.
  - beta0.3: best `gmm50` 499, gain 124, 2 sd HELPS -> **CONFIRMED**.
- **R2 readings** (clear = difference of at least 40 counts with the 2 sd test in the same direction):

| Reading | beta0.1-seed0 | beta0.3 |
|---|---|---|
| R2a shape: `full` - `diag` | +209: correlations help | +99: correlations help |
| R2b width: `full_agg` - `full` | -16: no clear difference | -44: posterior width hurts |
| R2c modes: max(`gmm10`, `gmm50`) - `full` | +185 (`gmm50`): modes help | +172 (`gmm50`): modes help |
| R2d shrinkage: best temperature set - N0 | +40 (`prior_t0.85` 251): shrinking does not help | +259 (`prior_t0.7` 634): shrinking N(0, I) closes the gap |
| R2e gap closed: (best - N0) / (`recon_train` - N0) | 312 / 577 = 0.541 | 124 / 357 = 0.347 |

  At beta 0.1 seed 0 the R2d difference is exactly +40, which sits on the "shrinking does not help" boundary (at most 40); the label is applied as written. R2d uses the count only; the 2 sd label in the table does not enter it.
- **R3 beta question** (both checkpoints passed H1): gain 312 - gain 124 = 188, at least 40 -> **higher β leaves less to gain**.

## Reading (interpretation, separate from the verdict above)

- At beta 0.1 the hole is shape, not scale. Shrinking N(0, I) does not help (251 at T 0.85 and 188 at T 0.7 against 211). The codes are in fact wider than N(0, I): mean var(mu) 1.42, mean norm of mu 13.7 against about 11.3 for N(0, I) in 128 dimensions (the second figure is sqrt(128), computed, not recorded). Correlations matter: `full` 338 against `diag` 129; `diag` is worse than N(0, I) itself. Several clumps matter on top: `gmm50` 523 and `gmm10` 461 against `full` 338. Posterior width makes no clear difference (-16). `gmm50` closes 0.54 of the gap to `recon_train` (788).
- Main surprise, beta 0.3: R1 is CONFIRMED by the letter (499 against 375, gain 124), but plain shrinking of N(0, I) does better than every fitted density: 562 at T 0.85 and 634 at T 0.7 against 499 for `gmm50`. R2d says shrinking closes the gap and R2b says posterior width hurts (-44), so under the lead review note this CONFIRMED is "mostly scale, not shape". This was not expected (the expectation did not mention temperature at beta 0.3).
- The temperature sets are not candidates under R1. The rule was fixed before the result and lists only the five fitted sets, so the label stays CONFIRMED and the temperature result is reported beside it.
- Low temperature may give less varied samples. To let the reader judge, the numbers for the temperature sets (no claim beyond them):

| Checkpoint | Set | Valid | unique_nn | nn_mse median | foreground_px_mean |
|---|---|---|---|---|---|
| beta0.1-seed0 | `prior` | 211 | 382 | 0.01002 | 3470 |
| beta0.1-seed0 | `prior_t0.85` | 251 | 267 | 0.00914 | 2907 |
| beta0.1-seed0 | `prior_t0.7` | 188 | 131 | 0.00896 | 2219 |
| beta0.1-seed0 | `gmm50` | 523 | 952 | 0.00773 | 4526 |
| beta0.1-seed0 | `recon_val` | 793 | 988 | 0.00757 | 4257 |
| beta0.1-seed0 | `real_heldout` | 1006 | 977 | 0.00953 | 3741 |
| beta0.3 | `prior` | 375 | 613 | 0.00848 | 4269 |
| beta0.3 | `prior_t0.85` | 562 | 469 | 0.00749 | 3877 |
| beta0.3 | `prior_t0.7` | 634 | 290 | 0.00686 | 3344 |
| beta0.3 | `gmm50` | 499 | 960 | 0.00737 | 4600 |
| beta0.3 | `recon_val` | 727 | 976 | 0.00723 | 4339 |
| beta0.3 | `real_heldout` | 1006 | 977 | 0.00953 | 3741 |

- Higher beta leaves less for a fitted prior to gain: the gain falls from 312 to 124. Part of the reason may be that beta 0.3 already has the higher N0 (375 against 211); `recon_train` is 788 against 732, so the room to gain also shrinks (577 against 357). R2e: 0.54 of the gap closed at beta 0.1, 0.35 at beta 0.3.
- The 021 goal stays PARTIAL final. These densities are second models fitted after training; none of this changes the N(0, I) validity of any checkpoint.

## Latent summary (train set, 51,200 images)

| Checkpoint | Dim | Active dims | mean var(mu) | max var(mu) | mean var(mu) + sigma2 (`agg_var_mean`) | mean sigma2 | mean norm of mu |
|---|---|---|---|---|---|---|---|
| beta0.1-seed0 | 128 | 128 | 1.420 | 2.327 | 1.474 | 0.0544 | 13.66 |
| beta0.3 | 128 | 128 | 0.863 | 1.703 | 1.217 | 0.3544 | 10.52 |

`mean var(mu)` is the population variance of mu per dimension, averaged over dimensions; `mean var(mu) + sigma2` is the variance of the aggregate posterior the decoder was trained on. For N(0, I) the per-dimension variance is 1 and the norm is about 11.3.

## Fit summary (GMMs, k-means++ start, EM, float64)

| Checkpoint | Fit | Converged | Iterations | Fit time (s) | Mean log-lik. per point | Weight min / max |
|---|---|---|---|---|---|---|
| beta0.1-seed0 | `gmm10` | True | 88 | 115.7 | -87.9512 | 0.0347 / 0.2059 |
| beta0.1-seed0 | `gmm50` | True | 58 | 435.4 | -59.5945 | 0.0089 / 0.0366 |
| beta0.3 | `gmm10` | True | 41 | 55.0 | -49.1597 | 0.0369 / 0.1784 |
| beta0.3 | `gmm50` | True | 62 | 447.7 | -21.2495 | 0.0114 / 0.0348 |

All four GMM fits converged inside the 100-iteration cap (tolerance 1e-3 nats per point). `diag`, `full` and `full_agg` are closed-form fits.

## Run log

| Item | Value |
|---|---|
| Command | `strike-a-pose-eval fitted-prior --config configs/smpl_proc_v3/fitted_prior_027.yaml` |
| Commit | `ad29f76`, dirty False |
| Status | complete, exit 0, one task, no rerun |
| Started / finished (UTC) | 2026-12-20T05:57:27 / 2026-12-20T06:36:23 |
| Wall | 2,339.3 s (39.0 min); per checkpoint 980.8 s (beta0.1-seed0) and 931.7 s (beta0.3), after a shared data pass of about 390 s (log line `[387s] train 51200 images`) |
| Peak RSS | 5,289.8 MB |
| Threads | 2 (torch threads 2) on 4 CPUs |
| Slice 026 | The 026 arm R training (`ae_l128_direct_ref026.yaml`, process started 05:57:52 local, 25 s after this run) ran for the whole of this run and was still running when it finished; its own timings are not in this record |
| Harness | PASS at 2 threads for both checkpoints (log lines `[508s]`, `[1490s]`); the 4-thread fallback was not used |
| Log | `runs/fitted_prior_027.log` (not committed). It shows one `SplitCommitWarning` (the dataset was generated by another code commit); the harness reproduced the recorded counts exactly, so no effect was seen |

## Limits (spec)

- 10-epoch checkpoints only: their prior validity is about half of the 60-epoch models'. No 60-epoch checkpoint exists; the answer may differ at 60 epochs.
- One sampling seed (0), one EM seed (0), one training seed per beta. Sampling noise is about 2 sd, about 38 counts; the 40-count seed range is a rough unit from three seeds at beta 0.1 only.
- Paired samplers (shared `eps`) make the 2 sd test conservative for differences between sets.
- Descriptive only: the 021 goal stays PARTIAL final; a fitted prior is a second model.
- Validity is a silhouette check (area band, one component), not pose realism. The copy guard is pixel MSE to the nearest train image; it can miss copies that differ by a small shift.
- `gmm50` has about 413,000 parameters fitted on 51,200 codes; overfitting toward memorization is possible, which is why it had to pass the copy guard to count. It did (30 and 27 against a flag at 103); its `unique_nn` is 952 and 960.
- The temperature sets were not rule candidates; their result at beta 0.3 is a post-hoc observation next to the rule outcome.

## Expectation vs outcome

Expectation (spec, recorded before the run): beta 0.1 seed 0 numbers below; R1 CONFIRMED (about 75 % confident); beta 0.3 gain smaller by at least 40 counts (about 60 % confident); D3's earlier guess GMM 50-65 %, Gaussian 35-50 %. Run guess: wall 45-60 min, peak RSS about 5.5 GB.

| beta 0.1 seed 0 quantity | Guessed | Measured | Reading |
|---|---|---|---|
| `recon_train` valid | 790-820 | 788 | miss (below) |
| `agg_post` valid | 600-750 | 783 | miss (above) |
| `prior_t0.85` valid | about 260 | 251 | close (within 10 of the guess) |
| `prior_t0.7` valid | about 320 | 188 | miss (below the guess) |
| `diag` valid | 300-400 | 129 | miss (below) |
| `full` valid | 400-550 | 338 | miss (below) |
| `full_agg` valid | 350-500 | 322 | miss (below) |
| `gmm10` valid | 450-600 | 461 | hit |
| `gmm50` valid | 500-650 | 523 | hit |

- R1 CONFIRMED at beta 0.1: guessed and measured. R3 "less to gain": guessed and measured (difference 188, bar 40).
- Hits: `gmm10`, `gmm50` (not COPYING), `agg_post` copying. `recon_train` is just under its range (788 against 790-820) and `agg_post` is above its range (783).
- Misses: all three single Gaussians came in below their ranges. `diag` is the largest miss (129 against 300-400) and is below N0 itself. `full` is 338 (guess 400-550) and `full_agg` 322 (guess 350-500). The temperature sets were close at T 0.85 (251, guess about 260) and missed at T 0.7 (188, guess about 320); T 0.7 fell below N0. So the GMM guess was good, the single Gaussian guess was too high.
- Also not in the guess: at beta 0.3 `diag`, `full` and `full_agg` (228, 327, 283) all fall below N0 = 375.
- Not expected at all: at beta 0.3 shrinking beats every fitted density (634 at T 0.7 against 499).
- Run: wall 39.0 min (below the 45-60 min guess), peak RSS 5.29 GB (guess about 5.5 GB).

## What the verdict means (spec outcome lines for the labels that fired)

- CONFIRMED: the decoder can draw valid bodies far more often when sampled where the encoder puts its codes, so a large part of the N(0, I) failure is a mismatch between N(0, I) and the codes (prior holes), not a weak decoder.
- R2d "shrinking closes the gap" together with CONFIRMED (beta 0.3): most of the hole is plain scale, not shape. This applies to beta 0.3 only; at beta 0.1 R2d did not fire.
- R2b "posterior width hurts" (beta 0.3): the core of the mu cloud is easier to decode than the region the decoder was trained on; part of any fitted gain is shrinkage.
- R3 "higher beta leaves less to gain": beta closes the same hole a fitted prior closes.
- H1 passed and G1 valid, so no caveat of those two applies.

## ELI5

The decoder learned to draw bodies from codes that live in certain neighbourhoods. Picking codes at random from the textbook bell shape (N(0, I)) lands outside those neighbourhoods most of the time: at beta 0.1 only 211 of 1024 draws gave a valid body, so about 79 in 100 did not (about 4 in 5). Picking codes from a map of where the codes really are does much better: the best map (50 blobs) gave a valid body 51 times in 100, about half the time, and it did not do it by copying training pictures. A single smooth blob did less well, and a blob that ignored how the codes move together (`diag`) did worse than the textbook shape. With the stronger squeeze (beta 0.3) the codes sit closer together, and simply picking closer to the centre works even better than the map (634 against 499). That may also mean the pictures are less varied, so we show the numbers and do not claim more. None of this fixes the model: a map of the codes is a second model, so the original goal stays as it was.
