# Results ledger — the numbers that matter (as of 2026-12-23, after 035)

Dataset `smpl_proc_v3`: 8,000 poses × 8 views = 64,000 shaded grey renders; split 51,200 / 6,400 / 6,400;
content hash `d3cc3594…b88f7`. Dataset `smpl_proc_v4` (029): 14,400 poses × 8 views = 115,200 shaded grey renders, a superset of v3 (poses 0–7999 are v3's, byte-identical for val and test); split `splits/smpl_proc_v4.json` 102,400 / 6,400 / 6,400 (12,800 / 800 / 800 poses), v3's val and test poses unchanged. Dataset `smpl_proc_v5` (032): 27,200 poses × 8 views = 217,600 silhouettes, a superset of v4 (poses 0–14399 are v4's, byte-identical for val and test); split `splits/smpl_proc_v5.json` 204,800 / 6,400 / 6,400 (25,600 / 800 / 800 poses), v4's val and test poses unchanged. All runs: training seed 0 unless named `seed1` / `seed2`.
"Prior valid" = share of 1,024 decoded N(0, I) samples (sampling seed 0) that pass the validity
criteria (non-empty, foreground area inside the real images' 1st–99th percentile band, one
connected component). Two-proportion sd at these rates ≈ 2 pts, so differences under ≈ 4 pts
are noise — and that covers sampling noise only; training-seed range at the 10-epoch control is
3.9 pts (slice 024).

## Validity ceilings (60-epoch models)

| Set | Valid | Source |
|---|---|---|
| Real test images | 98.4 % | `docs/results/021-generative-pose-vae/roundtrip-vae-beta0.1-smpl_proc_v3-20261103T152627Z/samples.json` (`real_test`) |
| Reconstructions of val, V1 / V2 / R2b-v3 | 89.6 % / 92.9 % / 92.2 % | `vae_recon_val` in the sample records of 021 / 015 |
| Plain-AE decoder on N(0, I) | 0 % | `docs/results/smpl-campaign-015/README.md` |

Reconstructions fail on area only (0 component failures); prior samples fail mostly on
components (fragmented bodies).

## 60-epoch models

| Model | Latent | β | Head λ | Prior valid | Head val / test | MSE val / test | RT margin | Final train KL | Record |
|---|---|---|---|---|---|---|---|---|---|
| R2-v3 | 64 | 0.01 | – | 32.4 % | – | – | – | 262 | `smpl-campaign-015/` |
| R2b-v3 | 64 | 0.1 | – | **59.0 %** | – | 0.001605 / 0.001580 | 24.9 pts | 171 | `smpl-campaign-015/`, round trip in `021-…/` |
| V2 | 128 | 0.1 | – | 46.0 % | – | 0.001168 / 0.001157 | 26.5 pts | 228 | `021-generative-pose-vae/` |
| **V1** | 128 | 0.1 | 0.03 (μ) | **41.6 %** | 66.8 / 64.8 mm | 0.001712 / 0.001692 | 15.1 pts | 237.5 | `021-generative-pose-vae/` |
| **K48v5**, 15 epochs on v5 (48,000 steps) (033) | 128 | 0.1 | 0.03 (μ) | 33.3 % (fall vs V1 MARGINAL); fresh 4 x 1,024 (034): 33.4 % | 52.8 / 51.9 mm | 0.001489 / 0.001469 | 9.2 pts | 233.7 | `033-kept-model-v5/` |
| **K48b2**, 15 epochs on v5 (48,000 steps) (034) | 128 | 0.2 | 0.03 (μ) | 41.1 %; fresh 4 x 1,024: 41.3 % (vs K48v5 UNCLEAR) | 52.0 / 50.8 mm | 0.001633 / 0.001609 | 10.5 pts | 158.7 | `034-beta-up-v5/` |
| L2 (plain AE, two seeds) | 128 | – | 0.03 | n/a | – | MSE bar reference (V1 = ×1.022 / ×1.023 of the mean) | – | – | `019-latent-capacity/` |

021 bars: head ≤ 80 mm PASS · MSE ≤ L2 mean × 1.05 PASS · prior valid ≥ 0.56 **FAIL** ·
round-trip margin ≥ 13 pts PASS → **PARTIAL (final)**. The 0.56 bar = R2b-v3's single run
(0.590) − 2 binomial sd. V2 vs V1 prior valid: +4.4 pts (2 sd ≈ 4.4).

## 10-epoch models (128-d, head λ 0.03; NOT comparable with the table above)

| Arm | β | Head reads | Prior valid | Fail comp. / area | Recon valid | Test head | Test MSE | Train KL | Record |
|---|---|---|---|---|---|---|---|---|---|
| V1-short (control) | 0.1 | μ | 211/1024 = 20.6 % | 599 / 214 | 77.4 % | 79.40 mm | 0.002086 | 264.2 | `022-head-on-z/` |
| V3-short | 0.1 | z | 109/1024 = 10.6 % | 701 / 214 | 79.0 % | 79.1 mm | 0.00205 | ≈ 318 | `022-head-on-z/` |
| B | 0.2 | μ | 362/1024 = 35.4 % | 457 / 205 | 73.4 % | 78.92 mm | 0.002239 (+7.4 %) | 178.4 | `023-beta-up/` |
| A | 0.3 | μ | 375/1024 = 36.6 % | 338 / 311 | 71.0 % | 79.77 mm | 0.002350 (+12.7 %) | 140.8 | `023-beta-up/` |
| V1-short seed 1 | 0.1 | μ | 251/1024 = 24.5 % | 485 / 288 | 76.3 % | 81.05 mm | 0.002115 | 258.6 | `024-seed-spread/` |
| V1-short seed 2 | 0.1 | μ | 221/1024 = 21.6 % | 335 / 468 | 72.9 % | 81.49 mm | 0.002198 | 261.2 | `024-seed-spread/` |
| D seed 0 (plain AE, λ 10,000) | n/a | μ | n/a | n/a | n/a | 79.06 mm | 0.004647 (decoder fitted to a pose-only latent) | n/a | `025-direct-regression/` |
| D seed 1 | n/a | μ | n/a | n/a | n/a | 79.55 mm | 0.004547 (same caveat) | n/a | `025-direct-regression/` |
| D seed 2 | n/a | μ | n/a | n/a | n/a | 78.28 mm | 0.004664 (same caveat) | n/a | `025-direct-regression/` |
| P (plain AE, λ 0.03) | n/a | μ | n/a | n/a | n/a | 80.39 mm | 0.002042 | n/a | `025-direct-regression/` |
| R (026 reference rerun, arm D recipe; 6,400 poses, 10 epochs, head 256 x 256) | n/a | μ | n/a | n/a | n/a | 79.06 mm (= D seed 0) | n/a | n/a | `026-pose-limit/` |
| Q50 (026; 3,200 poses, 20 epochs, head 256 x 256) | n/a | μ | n/a | n/a | n/a | 88.83 mm | n/a | n/a | `026-pose-limit/` |
| H (026; 6,400 poses, 10 epochs, head 1024 x 3) | n/a | μ | n/a | n/a | n/a | 88.24 mm | n/a | n/a | `026-pose-limit/` |
| Q25 (026; 1,600 poses, 40 epochs, head 256 x 256) | n/a | μ | n/a | n/a | n/a | 127.75 mm | n/a | n/a | `026-pose-limit/` |

Training-seed spread of the control (024, seeds 0 / 1 / 2): prior valid mean 22.2 %, range
40 counts = 3.9 pts; test head range 2.1 mm; test MSE range 5.4 % of seed 0; KL range 5.6. Rule
R1 (range ≥ 8 pts would re-label): not met, so the 022 / 023 verdicts stand; each of their
effects exceeds the range. Measured at β 0.1, head on μ, 10 epochs only.

Direct regression (025): pose-only plain AE (λ 10,000), seeds 0 / 1 / 2, test head mean 78.96 mm vs
control mean 80.65 mm (D − C = −1.68 mm, margin 4.2 mm) → R1 **TIE**. Arm P (plain AE, λ 0.03,
seed 0) 80.39 mm; R2: no seed-0 gap to split. Reconstruction and KL cost no measurable pose
accuracy at 10 epochs. Measured at 10 epochs, synthetic data, λ 10,000 (near pose-only).

Pose limit (026): arm D recipe, 8,000 steps each, seed 0. R reproduces D seed 0 exactly (79.06 mm;
ref = D mean 78.96 mm). Half the poses (Q50) 88.83 mm, delta50 +9.86 mm → S1 **POSES_MATTER**
(measures halving; "more poses help" is an inference). Head 1024 x 3 (H) 88.24 mm, deltaH
+9.28 mm → S2 **HEAD_DOES_NOT** (it under-fits at 8,000 steps: train fit 74.90 vs 68.88 mm).
Quarter of the poses (Q25) 127.75 mm, delta25 +48.79 mm; rho 0.253, predicted gain from doubling
to 12,800 poses about 2.5 mm. Train fit (own training images) R 68.88, Q50 61.27, H 74.90, Q25
42.11 mm; gap test minus train fit R 10.18, Q50 27.56, H 13.34, Q25 85.64 mm. Most of R's error
is present on training images too. One seed per arm, one subset draw, 8,000 steps, synthetic data.

Fitted latent prior (027, descriptive only; 021 stays PARTIAL final; a fitted prior is a second model): densities fitted to train mu, 1,024 draws decoded and scored like `sample` (n 1024, 10-epoch checkpoints, one seed). beta 0.1 seed 0: N0 211, diag 129, full 338, full_agg 322, gmm10 461, gmm50 523 (copy 30), T0.85 251, T0.7 188, ceiling recon_train 788, R1 CONFIRMED. beta 0.3: N0 375, diag 228, full 327, full_agg 283, gmm10 426, gmm50 499 (copy 27), T0.85 562, T0.7 634, ceiling recon_train 732, R1 CONFIRMED. At beta 0.3 shrinking N(0, I) beats every fitted density (R2d). R3: higher β leaves less to gain (gain 312 vs 124). Record `027-fitted-prior/`.

Fitted latent prior on the 48,000-step models (035, no training): F **PASS**. K48v5 with `gmm50` 680 of 1,024 valid (66.4 %) against 341 from N(0, I), pass mark 606, copy count 26 (flag 103); at foreground threshold 0.15, 874 against 405. K48b2 (descriptive) 655 against 421. 021 stays PARTIAL final: a fitted prior is a second part. One sampling seed. Record `035-fitted-prior-v5/`.

Schedule and ambiguity (028): arm D recipe at 30 epochs (24,000 steps, seed 0) against the 10-epoch record, plus a no-training error analysis (`pose-errors`) of R's and S30's checkpoints. A0 **REPRODUCED**, exact (R 79.0611 / 68.8784; S30 65.6568 / 43.8194). S **HORIZON_HELPS**: S30 test 65.66 mm, dS -13.31 mm vs the D mean (-13.40 mm vs R alone). Train fit 68.88 -> 43.82 mm (-25.06 mm), gap g 10.18 -> 21.84 mm (dg +11.65 mm, gap widened). R test: mirror gain 0.102 mm (A1 **MIRROR_MINOR**, flip fraction 0.61 %), view spread 8.456 mm (A2 **VIEW_DEPENDENT**; S30 test 6.906 mm UNCLEAR), depth excess 10.685 mm (A3 **DEPTH_MATERIAL**; new, uncalibrated metric) -> AMB **YES (depth metric only)**. Row fired: HELPS + AMB YES (long schedule plus an honest metric); the gap widening is the trigger of the neighbouring "more poses at the long horizon" row; the choice is the operator's. One seed, one 10-epoch checkpoint for the rules, synthetic data. Record `028-schedule-ambiguity/`.

More poses (029): arm P24 = arm D recipe on `smpl_proc_v4` (12,800 train poses, twice S30's), 15 epochs = 24,000 steps, seed 0, scored on the same test images as S30. The operator's card said 30 epochs; lead ruling 1 made the arm equal-step. C0 **COMMON** (SUPERSET yes); X0 **REPRODUCED**, exact on every own and cross run (S30 on v3 regression 65.6568 / 43.8194). V **POSES_HELP**: P24 test 58.18 mm, dV -7.48 mm vs S30 (65.66 mm), better than the 026 forecast of -2.5 mm. G **GAP_NARROWS**: gap 21.84 -> 9.18 mm (dg -12.65 mm). D1: P24 on S30's 51,200 images reads 49.02 mm against S30's 43.82 mm (+5.20 mm; seen half as often); on the new poses 48.97 mm. Test hands and wrists carry the gain (about -17 to -18.5 mm); mirror gain 0.013 mm; depth excess 8.99 mm (A3: new, uncalibrated metric). Row: POSES_HELP + GAP_NARROWS, long run on more poses (P48, 48,000 steps, against P24); the choice is the operator's. One seed, one draw of new poses, synthetic data. Record `029-more-poses/`.

Long run on more poses (030): arm P48 = arm D recipe on `smpl_proc_v4` (12,800 train poses), 30 epochs = 48,000 steps, seed 0, scored on the same test images as P24 and S30. C0 **COMMON** (SUPERSET yes); R0 **REPRODUCED**, exact (P24 re-scored 58.1753 / 59.9739); X0 **REPRODUCED**, exact on every run with a recorded value. H **HORIZON_HELPS**: P48 test 53.15 mm, dH -5.03 mm vs P24 (58.18 mm; margin 4.2 mm); val 54.65 mm. G **GAP_WIDENS**: train fit 48.99 -> 38.51 mm, gap 9.18 -> 14.64 mm (dg +5.45 mm). D1 (P48 - S30; 30 passes per pose each, twice the poses and twice the steps): test -12.51 mm, train fit -5.31 mm, gap -7.20 mm. D2: P48 on v3's 51,200 train images 38.54 mm (S30 43.82, P24 49.02); on the new poses 38.48 mm. Test hands and wrists still largest (hands 141 mm); mirror gain 0.012 mm; depth excess 8.24 mm (A3: new, uncalibrated metric). Row: HORIZON_HELPS + GAP_WIDENS, more poses again after a loader change (a v5 superset needs 10.1 GB of images in memory); the choice is the operator's. One seed, one draw of new poses, synthetic data. Record `030-long-run-v4/`.

Disk loader (031): not a new arm and not a new result row. Run L is a reproduction of P24 (arm D recipe on `smpl_proc_v4`, 12,800 train poses, 15 epochs = 24,000 steps, seed 0) with the train images read from disk (`train_images: disk`); it belongs to P24's 24,000-step horizon group and adds no number to the tables. R1 **DEFAULT_SAME**, L1 **E1_SAME**, E **LOADER_EXACT**: `metrics.json` byte-identical to P24's (test 58.1753, val 59.9739, train fit 48.9917 mm), history equal on 15 rows, weights equal (W WEIGHTS_EQUAL). S **SPEED_OK**: mean epoch 591.97 s against 722.11 s. M5 **MEM5_FITS**: peak RSS 6,216.9 MB against 7,436.6 MB (M5 6,626.9 MB; the peak is the scoring phase, a hypothesis). P1 (204,800 rows): cold read 14.5 s, warm 2.4 s. Row: 032 v5 superset with the disk loader; the training-code guard base moves from `d16a744` to `5020624` (`IMPL`) because R1 is DEFAULT_SAME and E is LOADER_EXACT. One recipe, one seed. Record `031-disk-loader/`.

More poses at the long horizon (032): arm P48v5 = arm D recipe on `smpl_proc_v5` (25,600 train poses, twice P48's), 15 epochs = 48,000 steps, seed 0, `train_images: disk`, scored on the same test images as P48, P24 and S30. R0 **REPRODUCED**, exact (P48 re-scored 53.1495 / 54.6460); C0 **COMMON** (SUPERSET yes); X0 **REPRODUCED**, exact on every run with a recorded value. V **POSES_HELP**: P48v5 test 48.79 mm, dV -4.36 mm vs P48 (53.15 mm; margin 4.2 mm, cleared by 0.16 mm, one seed, long-horizon seed spread unmeasured); val 49.91 mm. G **GAP_NARROWS**: train fit 38.51 -> 42.37 mm, gap 14.64 -> 6.42 mm (dg -8.22 mm). D1: P48v5 on P48's 102,400 training images 42.53 mm (+4.02 mm vs 38.51, "about the same" by 0.18 mm); on the new poses 42.21 mm. D2 (P48v5 - P24; 15 passes per pose each, twice the poses and twice the steps): test -9.39 mm, train fit -6.62 mm, gap -2.77 mm. D3: second doubling dV -4.36 mm, dg -8.22 mm against the first (029) -7.48 and -12.65 mm. Test hands and wrists still largest (hands 129 to 131 mm); mirror gain 0.006 mm; depth excess 7.98 mm (A3: new, uncalibrated metric). Row: POSES_HELP + GAP_NARROWS, variety still pays (proposal A the VAE control recipe on v5 at 48,000 steps; proposal B P48v5 at 96,000 steps); the choice is the operator's. One seed, one draw of new poses, synthetic data; no `pose-errors` breakdown on v5's own train split. Record `032-poses-v5/`.

Kept model on v5 (033): arm K48v5 = V1's recipe (128-d VAE, β 0.1, head 0.03 on μ, `best_val`, seed 0) on `smpl_proc_v5` (25,600 train poses, four times V1's), 15 epochs = 48,000 steps, `train_images: disk`, scored on V1's val and test images; prior samples, probe and round trip on `smpl_proc_v3`. C0 passed; H0 **REPRODUCED**; B0 **EXACT**. V **GAIN_CARRIES** (not marginal): test head 51.89 mm, dV -12.91 mm vs V1 (64.80 mm). S **VALID_DOWN, MARGINAL**: 341 of 1,024 prior samples valid vs 426 (-85; bar -82, 3 counts past it). Q **RAIL_HELD** (test MSE 0.00146938, ratio 0.8686). Reading P **UNCLEAR** (+3.11 mm vs P48v5). Train fit 45.71 mm, gap 6.18 mm. Round trip on prior samples: plausible 37.7 -> 18.7 %, margin 15.1 -> 9.2 pts (descriptive; probe and tau differ between the two). Row 2, the pose gain is paid for on the generative side (proposal A β 0.2 on v5; proposal B two models); it rests on the MARGINAL S; the choice is the operator's. One seed; the last two epochs and all of K48v5's sampling ran after a container restart on a different CPU, where H0 was run again and reproduced exactly. Synthetic data. Record `033-kept-model-v5/`.

Beta 0.2 on v5 (034): arm K48b2 = K48v5's config with β 0.2 in place of 0.1 (25,600 train poses, 15 epochs = 48,000 steps, seed 0, disk loader). Both models were sampled 4 x 1,024 times at sampling seeds 1 to 4 on `smpl_proc_v3`. C0 passed; H0 **REPRODUCED** on both machines. S **UNCLEAR**: K48b2 1,693 of 4,096 valid (41.33 %), K48v5 1,370 (33.45 %), dS +7.89 points (VALID_UP bar +9.0, VALID_SAME line 4.5); the difference is about 7 times the binomial spread of the draw, the training seed is open. Per seed K48b2 414 / 413 / 433 / 433, K48v5 324 / 321 / 376 / 349; pooled failures, components 1,886 -> 976, area 840 -> 1,427. P **POSE_HELD** (test head 50.82 mm, dP -1.07 mm). Q **SHARP_PAID** (test MSE 0.001609, 1.095 of K48v5's, 0.951 of V1's). Reading R **FALL_HOLDS** (K48v5 fresh 8.15 points below V1). Seed 0: 421 (K48v5 341, V1 426). Train fit 44.74 mm, gap 6.08 mm. Round-trip margin 9.2 -> 10.5 pts (descriptive). Row 4, the kept model stays K48v5 (proposal A a fitted prior on K48v5; proposal B seed 1 of K48b2); the choice is the operator's. One seed per arm, synthetic data. Record `034-beta-up-v5/`.

Verdicts: 022 head on z **HURTS** (−10.0 pts, −6.3 sd). 023: A **HELPS** (+16.0 pts, +8.1 sd),
B **HELPS** (+14.7 pts, +7.5 sd); MSE rail (≤ control × 1.05 = 0.002190) broken by both; head
rail (≤ 84.40 mm) held.

## Long horizon, arm D (24,000 and 48,000 steps; never compared with the 10-epoch table)

| Arm | Epochs / steps | Test head | Val head | Train fit | Gap g | Record |
|---|---|---|---|---|---|---|
| S30 (028; arm D recipe, 6,400 poses, head 256 x 256, seed 0) | 30 / 24,000 | 65.66 mm | 67.89 mm | 43.82 mm | 21.84 mm | `028-schedule-ambiguity/` |
| P24 (029; same recipe, 12,800 poses on `smpl_proc_v4`, seed 0) | 15 / 24,000 | 58.18 mm | 59.97 mm | 48.99 mm | 9.18 mm | `029-more-poses/` |
| P48 (030; same recipe and data as P24, seed 0) | 30 / 48,000 | 53.15 mm | 54.65 mm | 38.51 mm | 14.64 mm | `030-long-run-v4/` |
| P48v5 (032; same recipe as P48 on `smpl_proc_v5`, 25,600 poses, disk loader, seed 0) | 15 / 48,000 | 48.79 mm | 49.91 mm | 42.37 mm | 6.42 mm | `032-poses-v5/` |

S30 differs from R (10 epochs, 79.06 mm) only in `epochs` (and through it the cosine horizon, the
step count and the passes). It is a horizon comparison of one recipe and seed, not a model
comparison; no other model is compared with it. P24 differs from S30 only in the training images
(twice the distinct poses, half the passes per pose; same steps, learning rate at every step,
initialisation and test set). P48 differs from P24 only in `epochs` (30 against 15: the step count,
the cosine horizon and the passes per pose change together; 48,000 steps, 30 passes per pose, same
poses, seed and test set). Train fit is each model on its own training images (51,200 for S30,
102,400 for P24 and P48). P48 against S30 is descriptive only (twice the poses and twice the steps). P48v5 differs from P48 only in the training images (twice the distinct poses, 25,600 on `smpl_proc_v5`, each seen 15 times instead of 30; same 48,000 steps, learning rate at every step, initialisation and test set; images on disk instead of in memory, which 031 showed does not matter for this recipe); train fit for P48v5 is on its 204,800 images. P48v5 against P24 and S30 is descriptive only.

## Regularities worth remembering

- Prior valid falls monotonically as final train KL rises, across every recorded VAE (60-epoch:
  171 → 59.0 %, 228 → 46.0 %, 237.5 → 41.6 %, 262 → 32.4 %; slope ≈ −0.29 pts / nat).
- Latent size dominates: 64-d → 128-d costs ≈ 13 pts; the pose head ≈ 4.4 pts.
- β buys validity with sharpness: β 0.1 → 0.2 gives most of the gain; 0.2 → 0.3 adds ≈ 1 pt
  (noise) and costs 5 more points of MSE.
- 10 epochs ≈ half the 60-epoch prior validity (V1: 20.6 % vs 41.6 %); KL has not settled
  (264 vs 237.5). Short runs are good for direction, poor for absolute values; no rank agreement
  between short and full runs has been demonstrated.
- Older headline numbers (slices 003–020: AE test MSE / IoU, probes, PCA baselines) are in
  `README.md` "Results" and `docs/HANDOFF.md`.

- Distinct training poses (026, pose-only arm D, 8,000 steps): S1 is **MATTERS**. Halving the poses
  adds 9.9 mm of test head error and quartering adds 48.8 mm, while train fit improves. The curve's
  own extrapolation predicts only about 2.5 mm from doubling to 12,800 poses, and R still misses
  its own training images by 68.9 mm. A larger head did not help (S2 HEAD_DOES_NOT, under-fits at
  8,000 steps).
- Training seed (024, 10-epoch control): prior valid moves ≈ 4 pts, the failure mix much more
  (fragmented 599 / 485 / 335), test MSE ≈ 5 %. A "≤ one control × 1.05" MSE rail is inside
  seed noise; set future rails against a seed range.
- Prior holes (027, 10-epoch, beta 0.1 seed 0): sampling from a 50-component GMM fitted to train mu gives 523/1024 valid vs 211 for N(0, I), without copying; shrinking N(0, I) does not help there. At beta 0.3 shrinking does (634 at T 0.7).
- Schedule (028, arm D, seed 0): S is **HORIZON_HELPS**. 30 epochs (24,000 steps) read 65.66 mm against 78.96 mm at 10 epochs (-13.31 mm), but the train fit fell more (68.88 -> 43.82 mm), so the gap widened (10.18 -> 21.84 mm). A horizon comparison, not an equal-budget one; S30 is not in the 10-epoch table. The error is not a left-right mirror confusion (mirror gain 0.10 mm on R test); its depth-axis excess (10.7 mm, new uncalibrated metric) is what makes AMB YES.
- More poses (029, arm D, 24,000 steps, seed 0): V is **POSES_HELP**. Doubling the distinct train poses (6,400 -> 12,800) at equal steps read 58.18 mm against 65.66 mm (-7.48 mm, about three times the 026 forecast of -2.5 mm) and narrowed the gap from 21.84 to 9.18 mm, while the fit on its own images fell (43.82 -> 48.99 mm) because each pose is seen half as often. Variety is a lever at the long horizon; mirror gain stays about 0.01 mm. One seed, one draw of new poses.
- Long horizon on more poses (030, arm D, 12,800 poses, seed 0): H is **HORIZON_HELPS**. 30 epochs (48,000 steps) read 53.15 mm against 58.18 mm at 15 epochs (-5.03 mm), but the train fit fell more (48.99 -> 38.51 mm), so the gap reopened (9.18 -> 14.64 mm, dg +5.45 mm), as on v3 in 028. A horizon comparison (steps, cosine horizon and passes per pose change together), one seed; the 48,000-step values are not in the 10-epoch table.
- Kept model on more poses (033, VAE, 25,600 poses, 48,000 steps, seed 0): V is **GAIN_CARRIES** (test head 64.80 -> 51.89 mm) and test MSE fell (0.001692 -> 0.001469), while prior valid fell 41.6 -> 33.3 % (**MARGINAL**, 3 counts past the bar, one seed). Final KL fell too (237.5 -> 233.7), so the KL line above did not predict validity here (42.7 % predicted).
- Beta on the kept model at full length (034, VAE, 25,600 poses, 48,000 steps, seed 0): β 0.1 -> 0.2 read prior valid 33.4 -> 41.3 % on 4,096 fresh samples each (S **UNCLEAR**, +7.89 points, bar +9.0), test head 51.89 -> 50.82 mm (POSE_HELD) and test MSE 0.001469 -> 0.001609 (SHARP_PAID). Fragmented samples fell while area failures rose. Final KL fell 233.7 -> 158.7; the KL line above predicted 64.5 % from V1 and 41.3 % was measured, so it did not predict validity here. One training seed per arm.
- More poses at the long horizon (032, arm D, 25,600 poses, 48,000 steps, seed 0): V is **POSES_HELP**. Doubling the distinct train poses again (12,800 -> 25,600) at equal steps read 48.79 mm against 53.15 mm (-4.36 mm, 0.16 mm past the 4.2 mm bar, one seed; the long-horizon seed spread is unmeasured) and narrowed the gap from 14.64 to 6.42 mm (dg -8.22 mm, clear of the bar), while the fit on its own images fell (38.51 -> 42.37 mm) because each pose is seen half as often. The second doubling paid less than the first (-4.36 against -7.48 mm). One seed, one draw of new poses.

## Timings (4-core CPU container)

Epoch ≈ 5.3 min (fp32, batch as configured; 0.348 s/step); 10-epoch arm incl. eval ≈ 54–57 min;
60 epochs ≈ 5.5–6.4 h; prior sampling ≈ 2–3 min; round trip ≈ 6 min; probe ≈ 35 min; baseline
anchor ≈ 16 min; dataset generation ≈ 30 min (v3, 8,000 poses; v4, 14,400 poses, 33.3 min); dataset load per start ≈ 80–120 s; peak RSS
≈ 6.0 GB (limit 12 GB). P24 (102,400 train images, 24,000 steps): epoch ≈ 722 s mean (1,600 steps), train wall 10,833 s, peak RSS 7,436.6 MB (6,170 MB for the pose-errors analysis on its own train split). P48 (same data, 48,000 steps): epoch ≈ 697.8 s mean (602 to 801 s), train wall 20,935 s, run wall 21,796 s (6.05 h, four tracked tasks), peak RSS 7,593.2 MB (6,181 MB for the pose-errors analysis on its own train split). L (031, P24's recipe with `train_images: disk`): epoch ≈ 592.0 s mean (554.7 to 670.6 s), train wall 8,880.7 s, run wall 9,426.5 s (2.62 h, two tracked tasks), dataset load 121 to 128 s per session, peak RSS 6,216.9 MB (the scoring phase); probe of a 204,800-row file: cold read 14.5 s, warm 2.4 s. P48v5 (032, 204,800 train images on disk, 48,000 steps): epoch ≈ 1,162.8 s mean (1,087.8 to 1,271.3 s; 3,200 steps), train wall 17,442.8 s, run wall 18,918.4 s (5.26 h, four tracked tasks), dataset load (pack) 274 to 350 s per session, peak RSS 6,192.0 MB (6,407 MB for the pose-errors cross run on v4's 102,400 train images); v5 generation (27,200 poses) 50.2 min (3,013 s). K48v5 (033, VAE, 204,800 train images on disk, 48,000 steps): epoch ≈ 1,248.7 s mean (1,108.5 to 1,557.7 s), train wall 18,731.2 s, run wall 20,524.4 s (5.70 h, five tracked tasks, one container restart), dataset load 316 to 514 s per session, peak RSS 6,618.3 MB. K48b2 (034, same as K48v5 with β 0.2, 2.80 GHz machine): epoch ≈ 2,771.9 s mean (2,182.9 to 3,040.8 s), train wall 41,580.2 s, run wall 48,353.9 s (13.43 h), dataset load 713 to 939 s per session, peak RSS 6,278.8 MB; nine tracked tasks, one container restart.
