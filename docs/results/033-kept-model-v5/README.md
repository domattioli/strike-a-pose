# 033 kept model on v5: does the variety gain carry to the kept model?

Verdicts (rules C0, H0, B0, V, S, Q, the reading P and D1 to D7, fixed 2026-12-21 before any
result). Each is one seed.

- **V: GAIN_CARRIES** (not marginal). K48v5, the kept model's recipe on `smpl_proc_v5`, reads
  **51.8941 mm** on test against V1's 64.8024 mm: dV = **-12.9083 mm**, past the -4.2 mm bar.
- **S: VALID_DOWN, MARGINAL.** **341** of 1,024 prior samples are valid against V1's **426**: -85,
  where the bar is -82. **This is 3 counts past the bar**, less than the 40-count noise unit, so it
  is not a finding that stands on its own.
- **Q: RAIL_HELD.** Test image MSE 0.00146938, 0.8686 of V1's (the reconstructions are sharper, not
  worse).
- **P (fixed reading, no rule, decides no row): UNCLEAR.** K48v5 is 3.1071 mm above P48v5 (48.7870
  mm), the pose-only model trained on the same images. The 032 decision row named P48v5 as the
  comparison; this spec moved the rule to V1, so that comparison is now a reading only.
- **C0 passed**: v3 and v5 hold the recorded pixels.
- **H0 REPRODUCED**: the sampler gave the recorded 211 valid, every float equal. It ran before the
  container restart and again after it (05:40 UTC, on the machine that made K48v5's samples), with the
  same result.
- **B0 EXACT**: V1's first epoch through the disk loader equals V1's recorded row. No "provisional"
  or "not bit-reproducible" label applies.

Decision row 2: **the pose gain is paid for on the generative side.** It fires on the MARGINAL S.
It is a proposal for the operator; nothing is decided.

Spec: `specs/033-kept-model-v5/spec.md`. Plan and tasks in the same folder. Records in this folder:
the K48v5 training run, the one-epoch B0 run, the three sample runs (H0 twice, and K48v5), the probe and the
round trip. No `.pt` files and no pack file.

## What ran

- **Arm K48v5**, the only training run: `configs/smpl_proc_v5/ae_l128_vae_beta0.1_pose_l0.03_k48v5.yaml`.
  V1's recipe (128-d VAE, beta 0.1, pose head weight 0.03 on mu, `best_val`, seed 0) on
  `smpl_proc_v5`: 25,600 train poses, 15 epochs = 48,000 optimizer steps (V1: 6,400 poses, 60
  epochs, 48,000 steps), train images on disk. Val and test images are V1's.
- **Generative scoring on `smpl_proc_v3`**, V1's own yardstick: 1,024 prior samples, a frozen-latent
  probe and a probe round trip.
- **Checks before training**: C0, H0 (the 022 control's checkpoint sampled again) and B0 (V1's
  recipe for one epoch through the disk loader).
- **V1 was not retrained.** Its numbers come from its records in
  `docs/results/021-generative-pose-vae/`.
- No change under `src/`, `uv.lock` or `pyproject.toml`.

## Main table (head error, mm; lower is better)

| Quantity | V1 (021) | K48v5 (this slice) | P48v5 (032, pose-only) |
|---|---|---|---|
| Dataset | v3 | v5 | v5 |
| Train poses | 6,400 | 25,600 | 25,600 |
| Epochs | 60 | 15 | 15 |
| Steps | 48,000 | 48,000 | 48,000 |
| Passes per pose | 60 | 15 | 15 |
| Test head | 64.8024 | **51.8941** | 48.7870 |
| Val head | 66.7913 | 52.8225 | 49.9115 |
| Train fit | not recorded | 45.7106 | 42.3713 |
| Gap (test - train fit) | not recorded | 6.1835 | 6.4157 |
| Test image MSE | 0.00169166 | 0.00146938 | 0.00355583 (decoder fitted to a pose-only latent) |
| Prior valid (of 1,024) | 426 | 341 (MARGINAL fall) | n/a |
| Prior valid share | 41.6 % | 33.3 % | n/a |
| Final train KL | 237.52 | 233.73 | n/a |
| Round-trip margin, prior samples (pts) | 15.1 | 9.2 | n/a |

## D1: fit on its own training images (descriptive)

K48v5 reads 45.7106 mm on its 204,800 training images, a gap of 6.1835 mm to test. P48v5 reads
42.3713 mm, gap 6.4157 mm. V1 has no recorded train fit and its checkpoint is gone, so nothing is
said about how far the kept model's gap moved.

## D2: equal steps (descriptive)

K48v5 epoch k against V1 epoch 4k (both at step 3,200 k). The learning rates are equal at every one
of the 15 points (checked by the results script). Each cell is K48v5 / V1. `val_loss` is the val
image MSE.

| Epoch (K / V1) | train_pose | train_recon | train_kl | val_loss |
|---|---|---|---|---|
| 1 / 4 | 0.3766 / 0.2231 | 0.006089 / 0.003039 | 271.56 / 271.61 | 0.002879 / 0.002849 |
| 2 / 8 | 0.1839 / 0.1435 | 0.002649 / 0.002375 | 260.92 / 255.81 | 0.002344 / 0.002302 |
| 3 / 12 | 0.1410 / 0.1085 | 0.002276 / 0.002088 | 253.39 / 249.40 | 0.002125 / 0.002107 |
| 4 / 16 | 0.1190 / 0.0873 | 0.002079 / 0.001914 | 248.04 / 245.32 | 0.001985 / 0.001955 |
| 5 / 20 | 0.1039 / 0.0730 | 0.001947 / 0.001790 | 244.42 / 242.36 | 0.001873 / 0.001906 |
| 6 / 24 | 0.0928 / 0.0621 | 0.001848 / 0.001695 | 241.15 / 240.44 | 0.001763 / 0.001841 |
| 7 / 28 | 0.0837 / 0.0532 | 0.001771 / 0.001619 | 238.98 / 238.91 | 0.001704 / 0.001791 |
| 8 / 32 | 0.0758 / 0.0456 | 0.001708 / 0.001552 | 237.16 / 237.97 | 0.001665 / 0.001776 |
| 9 / 36 | 0.0690 / 0.0396 | 0.001655 / 0.001496 | 235.83 / 237.26 | 0.001587 / 0.001743 |
| 10 / 40 | 0.0634 / 0.0349 | 0.001610 / 0.001449 | 234.85 / 236.93 | 0.001607 / 0.001732 |
| 11 / 44 | 0.0587 / 0.0313 | 0.001572 / 0.001410 | 234.20 / 236.90 | 0.001528 / 0.001724 |
| 12 / 48 | 0.0551 / 0.0287 | 0.001543 / 0.001381 | 233.82 / 237.14 | 0.001507 / 0.001718 |
| 13 / 52 | 0.0523 / 0.0270 | 0.001522 / 0.001361 | 233.59 / 237.36 | 0.001495 / 0.001714 |
| 14 / 56 | 0.0505 / 0.0261 | 0.001508 / 0.001349 | 233.67 / 237.57 | 0.001490 / 0.001713 |
| 15 / 60 | 0.0496 / 0.0257 | 0.001502 / 0.001345 | 233.73 / 237.52 | 0.001489 / 0.001713 |

K48v5 has the higher training pose loss and training reconstruction loss at every point: it fits its
larger training set less tightly. Its val loss is higher for the first four points and lower from the
fifth on. Its final `train_pose` (0.0496) is near P48v5's 0.0447; the two objectives differ.

## D3: failure mix, reconstructions, neighbours (descriptive)

| Quantity | V1 | K48v5 |
|---|---|---|
| Prior: valid of 1,024 | 426 | 341 |
| Prior: fail empty / area / components | 0 / 154 / 444 | 0 / 216 / 467 |
| Prior: mean foreground (px) | 4,200.52 | 4,157.57 |
| Prior: nearest-train MSE, mean / median | 0.009261 / 0.00911275 | 0.00958621 / 0.00947236 |
| Val reconstructions: valid share | 89.6 % | 88.4 % |
| Val reconstructions: fail area / components | 106 / 0 | 119 / 0 |
| Val reconstructions: mean foreground (px) | 4,062.98 | 4,098.00 |
| Val reconstructions: nearest-train MSE, mean / median | 0.00807587 / 0.0080689 | 0.00797469 / 0.00795215 |

Most of the extra failures are area failures (+62) rather than broken bodies (+23). The neighbours
are V1's 51,200 v3 training images, a quarter of what K48v5 saw, so the distance cannot rule out
copying of a v4 or v5 pose.

## D4: KL (descriptive)

Final train KL fell from 237.52 to 233.73. The ledger's line across recorded VAEs (-0.29 points of
validity per nat) predicts 42.7 % valid from that; 33.3 % was measured. So a lower KL did not come
with higher validity here. The slice does not say why.

## D5: round trip and probe (descriptive)

| Set | V1 plausible / control / margin | K48v5 plausible / control / margin |
|---|---|---|
| Prior samples | 37.7 % / 22.6 % / 15.1 pts | 18.7 % / 9.5 % / 9.2 pts |
| Val reconstructions | 89.9 % / 31.8 % / 58.1 pts | 84.8 % / 26.2 % / 58.6 pts |
| Real test images | 95.0 % / 37.4 % / 57.6 pts | 95.0 % / 29.1 % / 65.9 pts |

The plausible share of prior samples fell by more than validity did (37.7 % to 18.7 %, margin over
the shuffled-pose control 15.1 to 9.2 points). That points the same way as the MARGINAL S. It is
**not a clean comparison**: each row uses its own model's probe and its own threshold `tau`
(recalibrated on real test images: 0.438941 for V1, 0.464069 for K48v5, so K48v5's is stricter), and
the controls fell too, the one on real test images included. Read it as descriptive support only.

The frozen-latent probe (MLP, `joints_world`) reads 55.8063 mm on test and 57.6149 mm on val from
K48v5's latent, against 66.1419 and 68.0341 mm for V1 (ridge: 160.838 and 167.534 against 164.88 and
171.378).

## D6: memory, time, loads (descriptive)

| Quantity | Estimate (plan) | Measured |
|---|---|---|
| K48v5 peak RSS | 6.2 to 6.6 GB; guard 9,728 MB | 6,618.3 MB (just above the range) |
| Mean epoch (3,200 steps) | 1,162.8 s (P48v5) | 1,248.7 s (1,108.5 to 1,557.7 s) |
| Load per session (pack) | 274 to 350 s | 349, 320, 316 and 514 s |
| Tracked tasks | four expected, at most six | five |

Train wall 18,731.2 s (5.20 h); run wall 20,524.4 s (5.70 h). Training sessions started at epochs
1, 5, 10 and 14. The slowest epochs (14 and 15) and the slowest load came after the container
restart.

## D7: the four 021 checks read again (descriptive; 021 stays PARTIAL final)

| Check | K48v5 |
|---|---|
| Head <= 80 mm (val and test) | pass |
| Test and val MSE <= 1.05 x L2 mean | pass |
| Prior valid >= 56 % | fail (33.3 %) |
| Round-trip margin >= 13 pts | fail (9.2; V1 passed with 15.1) |

## What the figures show

- `sample-k48v5-on-v3-.../samples.png` (32 prior samples, each beside its nearest training image):
  most show a recognisable trunk and head with blurred, branching or broken limbs and some detached
  patches. V1's figure
  (`../021-generative-pose-vae/sample-l128-vae-beta0.1-pose-l0.03-smpl_proc_v3-20261103T150937Z/samples.png`)
  looks much the same. By eye, neither is clearly better, and 32 pictures cannot show an 8-point
  difference reliably.
- `ae-...-k48v5-.../recon_val.png` (six val images): every pose is redrawn recognisably, slightly
  blurred, with hands and feet the weakest parts. Beside V1's figure, a few limbs in K48v5's look a
  little more complete. Six pictures are an illustration, not evidence.

## Decision-table row that fires

Copied from the spec (`specs/033-kept-model-v5/spec.md`):

| # | V | S and Q | Proposed next |
|---|---|---|---|
| 2 | GAIN_CARRIES, not marginal | S VALID_DOWN or Q RAIL_BROKEN | **The pose gain is paid for on the generative side.** Proposal A: beta 0.2 on v5 at 48,000 steps if S fell (023: beta buys validity) or lambda 0.01 if only Q broke. Proposal B: keep V1's recipe for generation and P48v5 for pose, two models. |

Here: V = GAIN_CARRIES, S = VALID_DOWN MARGINAL, Q = RAIL_HELD, no label. Since S fell, proposal A
is beta 0.2. The row is a proposal for the operator; nothing is decided. Two things to weigh: the S
that fires it is 3 counts past its bar on one seed, and neither V1's checkpoint (gone) nor K48v5's
and P48v5's (in `runs/`, which does not persist) can be counted on for proposal B without
retraining.

## What the outcome says

- Copied from the spec, GAIN_CARRIES: four times the poses at the same compute makes the kept model
  read pose better. It does **not** say that it gains as much as arm D: arm D was never run with
  6,400 poses at 48,000 steps, so there is no arm D number for the same move.
- Generative side: validity fell, but only MARGINALLY by the rule; the round trip leans the same way
  with the reservations in D5; image MSE improved. The reading P says nothing firm about what the
  kept model's extra jobs cost in pose accuracy (UNCLEAR, +3.1071 mm).

## Checks

- K48v5 `metrics.json`: `selection` `best_val` at epoch 15; `training.steps` 48,000, `train_poses`
  25,600, `train_samples` 204,800, `train_fit.samples` 204,800; no `stopped_early`.
  `split_file_sha256` equals the SHA-256 of `splits/smpl_proc_v5.json`.
- `history.csv`: 15 rows, last `lr` 1.07e-12; the learning rate equals V1's at every equal step.
- C0: dataset `checksums.json` SHA-256 in the run records are `df56a642...` (v3) and `79b3433a...`
  (v5), the recorded ones.
- Sample run: `area_bounds_px` [2642, 4662] from 51,200 train images, as V1's. Round trip: the
  probe refit `matches` true.
- Every session of every run: commit `44bfe83`, git dirty false.
- No `train_images.u8` left.
- Training-code guard: `git diff --quiet 5020624 HEAD -- src/strike_a_pose/train uv.lock
  pyproject.toml` exit 0.
- Tests at head (run by the lead at commit): 839 passed.

## Run log

| Task | What ran | How it ended |
|---|---|---|
| 1 | C0, H0, B0, K48v5 epochs 1 to 4 | cut at the 2 h limit |
| 2 | epochs 5 to 9 | cut at the 2 h limit |
| 3 | epochs 10 to 13 | lost to a container restart (container back up about 03:36 UTC on 2026-12-22) during epoch 14 |
| 4 (03:37 to 04:44) | epochs 14 and 15 (14 redone), scoring, prior samples | stopped by design: `QUEUE_INCOMPLETE ... too late to start the probe` |
| 5 (04:44 to 05:37) | probe, round trip | `QUEUE_DONE` |

Five tracked tasks of a cap of six. Three `resume` lines. One `QUEUE_INCOMPLETE` line (task 4,
expected). No `STALE` and no `MEMORY_STOP` line.

## Limits

- One seed for K48v5 and for V1. The spread of this recipe at 48,000 steps is unmeasured. The noise
  units come from 10 epochs, where the prior-valid level is half of V1's; a proportion near 42 %
  varies more than one near 22 %, so 40 counts may be too small a unit. That matters here: S is 3
  counts past its bar. The head unit may be too large.
- **Two boots.** Sessions 1 to 3 (with H0 and B0) ran before the restart; session 4 (epochs 14 and
  15, the scoring and the prior samples) and task 5 ran after it. The records after the restart show
  a different CPU model (2.10 GHz against 2.30 GHz) and kernel. The later tasks re-read the stored H0
  and B0 results. The lead therefore ran H0 once more after the queue, on the same boot as K48v5's
  samples: 211 valid, every float equal to the record. The sampler does not explain the 3-count margin
  of S. B0 was not repeated, and epochs 14 and 15 ran on the second CPU.
- Four times the poses at equal steps is also a quarter of the passes per pose; the two are not
  separated. The slice jumps two doublings at once and cannot say which one paid.
- V1 is a record from another CPU. B0 covers its first 800 steps, not the other 47,200.
- V1 has no train fit, so nothing is said about how far the kept model's generalisation gap closed.
- P compares two recipes that differ in several terms at once.
- Validity is a silhouette test with a band from v3's train masks; it does not test the pose. The
  round-trip threshold is recalibrated per model on real test images, as in 021.
- One draw of poses, synthetic data, mean body shape, eight ring cameras.

## Expectation vs outcome

| Quantity | Expected (designer, not a rule) | Measured | |
|---|---|---|---|
| Test head | 51 to 57 mm (dV -8 to -14) | 51.89 mm (-12.91) | inside |
| dP | +2 to +8 mm | +3.11 mm | inside |
| Train fit | 45 to 51 mm | 45.71 mm | inside |
| Test MSE | 0.00150 to 0.00170 | 0.001469 | **below** (better) |
| Final KL | 232 to 245 | 233.73 | inside |
| Prior valid | 390 to 490 (VALID_SAME or UNCLEAR) | 341 (VALID_DOWN, MARGINAL) | **below** |
| B0 / H0 | EXACT or NEAR / REPRODUCED | EXACT / REPRODUCED | as expected |
| Mean epoch | 1,100 to 1,300 s | 1,248.7 s | inside |
| Peak RSS | 6.1 to 6.6 GB | 6,618.3 MB | **just above** |
| Decision row | 1 | 2 | **differs** |

## ELI5

We keep one model that does three jobs: it reads a body's pose from a silhouette, redraws the
picture, and can invent new bodies. Earlier work with a simpler model showed that practising on more
different poses helps. Here we trained the keeper on four times as many different poses (25,600
instead of 6,400), for the same number of practice steps, and tested it on the same pictures.

It reads poses much better: the error fell from about 64.8 mm to about 51.9 mm, far past the line we
set (4.2 mm). Its redrawn pictures also got a little sharper. But when asked to invent 1,024 bodies,
it made 341 proper ones instead of 426. That is only 3 more lost than the line we set for "worse", so
we call it marginal: a warning sign, not a settled fact. A second test, asking whether a real body
could explain each invented picture, leans the same way, but it was not measured with the same ruler
for both models.

Everything was run once, and the computer restarted partway through, so treat the small effect with
care. By the rule written in advance, the next step is a proposal: try a setting that is known to
help invention (beta 0.2), or keep two separate models. The operator decides.
