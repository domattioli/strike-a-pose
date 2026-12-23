# 034 beta up on v5: does beta 0.2 buy back prior validity, and at what price?

Verdicts (rules C0, H0, S, P, Q, the reading R and D1 to D8, fixed 2026-12-22 before any result).
Each model is one training seed. No label applies and no verdict is marginal.

- **S: UNCLEAR.** Over 4,096 fresh prior samples each (sampling seeds 1 to 4), K48b2 (beta 0.2) has
  **1,693** valid (41.33 %) and K48v5 (beta 0.1) has **1,370** (33.45 %): dS = **+7.89 points**. The
  bar for VALID_UP is +9.0 and the line for VALID_SAME is 4.5. So this is neither a gain by the rule
  nor "no effect".
- **P: POSE_HELD.** Test head **50.8206 mm** against 51.8941: dP = **-1.0735 mm**.
- **Q: SHARP_PAID.** Test image MSE 0.001609, which is **1.095** of K48v5's (**9.50 % higher**) and
  0.951 of V1's: a price, still sharper than V1.
- **R (reading, no rule): FALL_HOLDS.** K48v5's fresh share, 33.45 %, is 8.15 points below V1's
  41.60 %. 033's marginal fall (S VALID_DOWN, MARGINAL) was not a matter of which latents were
  drawn; that verdict stands as recorded.
- **C0 passed**: v3 and v5 hold the recorded pixels.
- **H0 REPRODUCED** on both machines that drew samples (2.80 GHz at 11:04 UTC on 2026-12-22,
  2.10 GHz at 03:08 UTC on 2026-12-23): 211 valid as recorded, every float equal.

Decision row 4: **beta 0.2 does not clearly buy it back. The kept model stays K48v5.** It is a
proposal for the operator; nothing is decided.

Spec: `specs/034-beta-up-v5/spec.md`. Plan and tasks in the same folder. Records in this folder: the
K48b2 training run, the H0, fresh and seed-0 sample runs, the probe, the round trip and
`beta034_steps.tsv`. No `.pt` files and no pack file.

## What ran

- **Arm K48b2**, the only training run:
  `configs/smpl_proc_v5/ae_l128_vae_beta0.2_pose_l0.03_k48b2.yaml`. It is K48v5's config with beta
  0.2 in place of 0.1: 128-d VAE, pose head weight 0.03 on mu, `smpl_proc_v5` (25,600 train poses),
  15 epochs = 48,000 optimizer steps, `best_val`, seed 0, train images on disk.
- **K48v5 sampled again** before any training: 4 x 1,024 prior samples at sampling seeds 1 to 4.
- **K48b2 sampled the same way**, so both models decoded the same 4,096 latents. Then K48b2's seed-0
  samples, a latent probe and a probe round trip.
- All generative scoring is on `smpl_proc_v3`, V1's yardstick.
- V1 and K48v5 were not retrained. V1's numbers come from `docs/results/021-generative-pose-vae/`,
  K48v5's from `docs/results/033-kept-model-v5/` and, for the fresh samples, from this folder.
- No change under `src/`, `uv.lock` or `pyproject.toml`.

## Main table

| Quantity | V1 (021) | K48v5 (033) | K48b2 (this slice) |
|---|---|---|---|
| Dataset | v3 | v5 | v5 |
| Train poses | 6,400 | 25,600 | 25,600 |
| Beta | 0.1 | 0.1 | 0.2 |
| Steps | 48,000 | 48,000 | 48,000 |
| Fresh valid share, of 4,096 | not possible, checkpoint gone | 33.45 % | 41.33 % |
| Seed-0 valid, of 1,024 | 426 | 341 | 421 |
| Test head (mm) | 64.8024 | 51.8941 | **50.8206** |
| Val head (mm) | 66.7913 | 52.8225 | 51.9622 |
| Train fit (mm) | not recorded | 45.7106 | 44.7401 |
| Gap, test - train fit (mm) | not recorded | 6.1835 | 6.0805 |
| Test image MSE | 0.00169166 | 0.00146938 | 0.001609 |
| Test MSE, ratio to K48v5 | 1.151 | 1 | 1.095 |
| Test MSE, ratio to V1 | 1 | 0.869 | 0.951 |
| Final train KL | 237.52 | 233.73 | 158.67 |
| Round-trip margin, prior samples (pts) | 15.1 | 9.2 | 10.5 |

## The guard against a low K48v5

K48v5 was picked for this slice because its seed-0 count was low, so it was sampled again on latents
nobody had looked at: it gave 33.45 %, the same as at seed 0 (33.30 %), so the draw of z did not make
it look low. The difference of 7.89 points is about **7 times the binomial spread of the difference**
(about 1.07 points for two draws of 4,096; this counts the draw of samples only and ignores the
shared latents), so the K48b2 **checkpoint** does produce more valid samples than the K48v5
checkpoint. What one training seed per arm leaves open is how much of that another seed would give,
and the rule puts +7.89 short of the size it asks for.

## D1: fit on its own training images (descriptive)

K48b2 reads 44.7401 mm on its 204,800 training images, a gap of 6.0805 mm to test. K48v5 reads
45.7106 mm, gap 6.1835 mm.

## D2: epoch by epoch against K48v5 (descriptive)

Same steps at every epoch; the learning rates are equal at all 15 (checked by the results script).
Each cell is K48b2 / K48v5. `val_loss` is the val image MSE.

| Epoch | train_pose | train_recon | train_kl | val_loss |
|---|---|---|---|---|
| 1 | 0.3743 / 0.3766 | 0.006296 / 0.006089 | 189.75 / 271.56 | 0.003045 / 0.002879 |
| 2 | 0.1826 / 0.1839 | 0.002863 / 0.002649 | 178.24 / 260.92 | 0.002564 / 0.002344 |
| 3 | 0.1411 / 0.1410 | 0.002491 / 0.002276 | 171.49 / 253.39 | 0.002267 / 0.002125 |
| 4 | 0.1192 / 0.1190 | 0.002291 / 0.002079 | 167.78 / 248.04 | 0.002119 / 0.001985 |
| 5 | 0.1037 / 0.1039 | 0.002160 / 0.001947 | 165.11 / 244.42 | 0.002057 / 0.001873 |
| 6 | 0.0919 / 0.0928 | 0.002063 / 0.001848 | 163.11 / 241.15 | 0.001910 / 0.001763 |
| 7 | 0.0823 / 0.0837 | 0.001983 / 0.001771 | 161.62 / 238.98 | 0.001842 / 0.001704 |
| 8 | 0.0743 / 0.0758 | 0.001917 / 0.001708 | 160.48 / 237.16 | 0.001797 / 0.001665 |
| 9 | 0.0673 / 0.0690 | 0.001860 / 0.001655 | 159.54 / 235.83 | 0.001738 / 0.001587 |
| 10 | 0.0617 / 0.0634 | 0.001812 / 0.001610 | 159.04 / 234.85 | 0.001705 / 0.001607 |
| 11 | 0.0571 / 0.0587 | 0.001773 / 0.001572 | 158.67 / 234.20 | 0.001672 / 0.001528 |
| 12 | 0.0534 / 0.0551 | 0.001741 / 0.001543 | 158.50 / 233.82 | 0.001653 / 0.001507 |
| 13 | 0.0507 / 0.0523 | 0.001718 / 0.001522 | 158.54 / 233.59 | 0.001640 / 0.001495 |
| 14 | 0.0489 / 0.0505 | 0.001704 / 0.001508 | 158.62 / 233.67 | 0.001634 / 0.001490 |
| 15 | 0.0480 / 0.0496 | 0.001697 / 0.001502 | 158.67 / 233.73 | 0.001633 / 0.001489 |

K48b2 has the lower KL and the higher reconstruction loss and val loss at all 15 epochs. The
training pose loss is close: K48b2 is lower at 13 epochs and higher at epochs 3 and 4.

## D3: samples, failure mix, reconstructions (descriptive)

Prior samples per sampling seed (each of 1,024; no sample of either model was empty). Seeds 1 to 4
are the ones rule S uses.

| Seed | K48v5 valid | K48v5 fail area / components | K48v5 mean foreground (px) | K48b2 valid | K48b2 fail area / components | K48b2 mean foreground (px) |
|---|---|---|---|---|---|---|
| 1 | 324 | 211 / 489 | 4,175.78 | 414 | 352 / 258 | 4,449.15 |
| 2 | 321 | 218 / 485 | 4,164.67 | 413 | 358 / 253 | 4,464.44 |
| 3 | 376 | 216 / 432 | 4,162.14 | 433 | 348 / 243 | 4,463.68 |
| 4 | 349 | 195 / 480 | 4,160.18 | 433 | 369 / 222 | 4,469.18 |
| **1 to 4** | **1,370** | **840 / 1,886** | | **1,693** | **1,427 / 976** | |
| 0 (not judged) | 341 | 216 / 467 | 4,157.57 | 421 | 361 / 242 | 4,470.98 |

The two failure kinds moved in opposite directions. Fragmented samples (component failures) fell
from 1,886 to 976; area failures rose from 840 to 1,427. The mean foreground of the seed-0 samples
rose from 4,158 to 4,471 px (V1: 4,200.52). The slice does not say why.

The standard deviation of the valid count over the four seeds is 25.6 for K48v5 and 11.3 for K48b2;
a binomial draw of 1,024 would give 15.1 and 15.8.

Val reconstructions (equal in every run of a model, K48v5's also to its 033 record):

| Quantity | V1 | K48v5 | K48b2 |
|---|---|---|---|
| Valid share | 89.6 % | 88.4 % | 87.1 % |
| Fail area / components | 106 / 0 | 119 / 0 | 132 / 0 |
| Mean foreground (px) | 4,062.98 | 4,098.00 | 4,142.20 |

Seed-0 prior samples, distance to the nearest training image (MSE, mean / median): K48b2 0.0093838 /
0.00918014, K48v5 0.00958621 / 0.00947236, V1 0.009261 / 0.00911275. The neighbours are V1's 51,200
v3 images, so this cannot rule out copying of a v4 or v5 pose.

## D4: KL (descriptive)

Final train KL is 158.67 against K48v5's 233.73 and V1's 237.52. The ledger's line across recorded
VAEs (-0.29 points of validity per nat) predicts 64.5 % valid from V1's level; **41.3 %** was
measured on the fresh samples (41.1 % at seed 0). The line did not predict validity here.

## D5: round trip and probe (descriptive)

| Set | V1 plausible / control / margin | K48v5 plausible / control / margin | K48b2 plausible / control / margin |
|---|---|---|---|
| Prior samples | 37.7 % / 22.6 % / 15.1 pts | 18.7 % / 9.5 % / 9.2 pts | 22.9 % / 12.3 % / 10.5 pts |
| Val reconstructions | 89.9 % / 31.8 % / 58.1 pts | 84.8 % / 26.2 % / 58.6 pts | 84.2 % / 25.5 % / 58.7 pts |
| Real test images | 95.0 % / 37.4 % / 57.6 pts | 95.0 % / 29.1 % / 65.9 pts | 95.0 % / 28.7 % / 66.3 pts |

The margin on prior samples barely moved (9.2 to 10.5 points; V1 15.1). Each model is measured with
its own probe and its own threshold `tau` (0.438941, 0.464069 and 0.465772), so this is not one
ruler.

The frozen-latent probe (MLP, `joints_world`) reads 55.398 mm on test and 56.8539 mm on val from
K48b2's latent, against 55.8063 and 57.6149 mm for K48v5 (ridge: 157.662 and 163.546 against 160.838
and 167.534).

## D6: memory, time, loads (descriptive)

| Quantity | Expected | Measured |
|---|---|---|
| K48b2 peak RSS | 6.2 to 6.7 GB; guard 9,728 MB | 6,278.8 MB |
| Mean epoch (3,200 steps) | 1,100 to 1,400 s | 2,771.9 s (2,182.9 to 3,040.8 s) |
| Load per session (pack) | 316 to 514 s (033) | 939, 743, 771, 855, 713, 753, 805 and 850 s |
| Tracked tasks | four or five, at most six | nine (cap raised to eleven) |

Train wall 41,580.2 s (11.55 h); run wall 48,353.9 s (13.43 h). Training sessions started at epochs
1, 2, 4, 6, 8, 10, 12 and 14.

## D7: the four 021 checks read again (descriptive; 021 stays PARTIAL final)

| Check | K48b2 |
|---|---|
| Head <= 80 mm (val and test) | pass |
| Test and val MSE <= 1.05 x L2 mean | pass |
| Prior valid >= 56 % | fail (41.3 %) |
| Round-trip margin >= 13 pts | fail (10.5) |

## D8: seed 0, the same latents for all three

Valid of 1,024: K48b2 421, K48v5 341, V1 426.

## What the figures show

- `sample-k48b2-on-v3-.../samples.png` (32 prior samples, each beside its nearest training image),
  beside K48v5's
  (`../033-kept-model-v5/sample-k48v5-on-v3-20261222T044056Z/samples.png`): both show mostly a
  recognisable trunk with blurred, branching or broken limbs and some detached patches. By eye I see
  no clear difference, and 32 pictures cannot show one of this size reliably.
- `ae-...-k48b2-.../recon_val.png` (six val images): every pose is redrawn recognisably, slightly
  blurred, with hands and feet the weakest parts. Beside K48v5's figure it looks almost the same.
  Six pictures are an illustration, not evidence.

## Decision-table row that fires

Copied from the spec (`specs/034-beta-up-v5/spec.md`):

| # | S | P and Q | Kept model | Proposed next |
|---|---|---|---|---|
| 4 | VALID_SAME, UNCLEAR or VALID_DOWN | any | **K48v5** | **Beta 0.2 does not clearly buy it back at this scale.** Proposal A: the fitted prior on K48v5 (as in row 3); at 10 epochs it more than doubled validity at beta 0.1. Proposal B: if dS lies between +4.5 and +9.0, seed 1 of K48b2; otherwise accept K48v5's level and choose the new goal. |

Here: S = UNCLEAR, P = POSE_HELD, Q = SHARP_PAID, no label. dS = +7.89 lies between +4.5 and +9.0, so
proposal B reads **seed 1 of K48b2**. The row is a proposal; nothing is decided. Both checkpoints
live only in `runs/`, which does not persist, and proposal A needs K48v5's.

## What the outcome says

- The spec states no reading for UNCLEAR. K48b2's checkpoint invents more valid bodies than K48v5's,
  by less than the rule's bar; whether beta 0.2 reliably does so needs another training seed.
- Pose was not lost. Sharpness was paid for, and the model is still sharper than V1.

## Checks

- K48b2 `metrics.json`: `selection` `best_val` at epoch 15; `training.steps` 48,000, `train_poses`
  25,600, `train_samples` 204,800, `train_fit.samples` 204,800; no `stopped_early`.
  `split_file_sha256` equals the SHA-256 of `splits/smpl_proc_v5.json`.
- `history.csv`: 15 rows; the learning rate equals K48v5's at every epoch.
- C0: dataset `checksums.json` SHA-256 in the run records are `df56a642...` (v3) and `79b3433a...`
  (v5), the recorded ones.
- Every sample run: `area_bounds_px` [2642, 4662] from 51,200 train images. Val reconstructions equal
  across each model's runs. Round trip: the probe refit `matches` true.
- H0 machines that drew samples: 2; without an H0 run: 0.
- Every session of every run: git dirty false. Training started at commit `9f851d8` and went on at
  `3c5f8d6`; the only file changed between the two is the spec (the task-cap ruling).
- No `train_images.u8` left.
- Training-code guard: `git diff --quiet 5020624 HEAD -- src/strike_a_pose/train uv.lock
  pyproject.toml` exit 0.
- Tests at head: 848 passed

## Run log

| Task | Launched (UTC) | What ran | How it ended |
|---|---|---|---|
| 1 | 12-22 11:04 | C0, H0, K48v5's four fresh runs, K48b2 epoch 1 | no end line; 2 h limit |
| 2 | 12-22 13:05 | epochs 2 and 3 | no end line; 2 h limit |
| 3 | 12-22 15:05 | epochs 4 and 5 | no end line; 2 h limit |
| 4 | 12-22 17:05 | epochs 6 and 7 | no end line; 2 h limit |
| 5 | 12-22 19:06 | epochs 8 and 9 | no end line; 2 h limit |
| 6 | 12-22 21:06 | epochs 10 and 11 | no end line; 2 h limit |
| 7 | 12-22 23:06 | epochs 12 and 13 | no end line; 2 h limit |
| 8 | 12-23 01:06 | epochs 14 and 15, scoring, K48b2 fresh seed 1, start of seed 2 | stopped during seed 2, near its 2 h limit; container restart |
| 9 | 12-23 03:08 | H0 again, fresh seeds 2 to 4, seed 0, probe, round trip | `QUEUE_DONE` at 04:11:48 |

The log has no line for how tasks 1 to 8 were stopped; "2 h limit" rests on each next launch coming
about two hours after the one before. For task 8 the restart and the limit fall in the same few
minutes (the next launch, 03:08:16, was on a new boot id), and the log cannot separate them. The
interrupted seed-2 run left no result and no record; seed 2 was drawn again in task 9, after H0 on
the new machine.

Nine tracked tasks of a cap raised from six to eleven at 14:06 UTC on 2026-12-22 (lead ruling 7),
after epoch 2 and before any K48b2 result, because the first machine trained about 2.2 times slower
than 033's. Seven `resume` lines. No `STALE`, no `QUEUE_INCOMPLETE` and no `MEMORY_STOP` line.

| Step | Machine | Boot |
|---|---|---|
| H0 (first) | 2.80 GHz | `d27eb58e` |
| K48v5 fresh, seeds 1 to 4 | 2.80 GHz | `d27eb58e` |
| K48b2 training, all sessions | 2.80 GHz | `d27eb58e` |
| K48b2 fresh, seed 1 (seed 2 started, not finished) | 2.80 GHz | `d27eb58e` |
| H0 (second) | 2.10 GHz | `ec612824` |
| K48b2 fresh, seeds 2 to 4 | 2.10 GHz | `ec612824` |
| K48b2 seed 0, probe, round trip | 2.10 GHz | `ec612824` |

## Limits

- One training seed per arm. The seed spread at 48,000 steps is unmeasured. The units are scaled from
  three seeds at 10 epochs, and a standard deviation from three values is itself rough.
- The scaling with p(1 - p) is an assumption. The two fresh sets share z; the noise figures ignore
  that.
- V1 has 1,024 samples from one sampling seed and cannot be sampled again (standard deviation 1.5
  points).
- K48v5's epochs 14 and 15 ran on another CPU than the rest (033). K48b2 trained on one machine and
  was sampled on two; H0 reproduced on both.
- One dose of beta. Nothing is said about 0.15 or 0.3 at this scale.
- Validity is a silhouette test with v3's band; it does not test the pose. The round-trip threshold
  is recalibrated per model, so margins of different models are not measured with one ruler.
- One draw of poses, synthetic data, mean body shape, eight ring cameras.

## Expectation vs outcome

| Quantity | Expected (designer, not a rule) | Measured | |
|---|---|---|---|
| K48v5 fresh share | 31 to 36 % (FALL_HOLDS) | 33.45 % | inside |
| K48b2 fresh share | 41 to 53 % | 41.33 % | inside, at the low end |
| dS | +8 to +20 pts (VALID_UP) | +7.89 (UNCLEAR) | **below** |
| Test head | 50.5 to 54 mm (POSE_HELD) | 50.82 mm | inside |
| Test MSE | 0.00153 to 0.00160 | 0.001609 | **above** |
| Final KL | 150 to 170 | 158.67 | inside |
| Train fit | 44 to 48 mm | 44.74 mm | inside |
| Mean epoch | 1,100 to 1,400 s | 2,771.9 s | **above** |
| Peak RSS | 6.2 to 6.7 GB | 6,278.8 MB | inside |
| Decision row | 1 or 2 | 4 | **differs** |

## ELI5

Our model reads a body's pose from a silhouette, redraws the picture, and can invent new bodies.
Trained on four times as many poses it read much better, but seemed to invent fewer proper bodies (a narrow, marginal result at the time). There is a
knob, beta, that makes the model keep its inner code tidy. In short practice runs, turning it up gave
more proper bodies. Here we turned it up in a full-length run.

To be fair, we first asked the old model to invent 4,096 new bodies and gave the new one the very
same task. The old one made 1,370 proper ones, the new one 1,693. That gap is too big to be luck in
which bodies we asked for. But we had written in advance how big a gap must be to count, because
training the same recipe twice can also give different results, and this one falls a little short. So
the answer is "not settled", not "it worked" and not "it did nothing".

The new model reads poses slightly better and draws a bit blurrier, though still sharper than the
oldest model. It also makes fewer broken bodies but more bodies of the wrong size. By the rule, we
keep the old model for now. One proposed next step is to train the new recipe a second time; another
is to try a smarter way of picking the inner codes. The operator decides.
