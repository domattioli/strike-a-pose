# Feature Specification: Does beta 0.2 buy back prior validity on v5, and at what price?

**Feature Branch**: `034-beta-up-v5` (stacked on `033-kept-model-v5` at `3d52b79`)
**Created**: 2026-12-22
**Status**: Design by the slice designer; scope chosen by the operator 2026-12-22 (proposal A of the
033 decision row, "beta 0.2"). Lead rulings below. Every rule is fixed before any result.
**Input**: 033 put the kept model's recipe (128-d VAE, beta 0.1, pose head 0.03 on mu) on 25,600 poses.
Test head 64.80 to 51.89 mm, test image MSE 0.8686 of V1's, but valid prior samples 426 to 341 of 1,024
(VALID_DOWN, MARGINAL: 3 counts past the bar, one seed) and round-trip margin 15.1 to 9.2 points.

## Question

Does a higher beta on v5 buy back prior validity, and what does it cost in pose and image quality?

## What is measured

1. **Arm K48b2**, the only training run: K48v5's config with beta 0.2 in place of 0.1. Same data
   (`smpl_proc_v5`), 15 epochs = 48,000 steps, seed 0, disk loader, `best_val`.
2. **K0: K48v5 sampled again**, 4 x 1,024 fresh prior samples at sampling seeds 1 to 4, before any training.
3. **K48b2 sampled the same way**, seeds 1 to 4, so both models decode the same 4,096 latents.
4. K48b2's seed-0 samples, latent probe and round trip, as V1 and K48v5 have them (descriptive).
5. **Checks**: C0 (pixels), H0 (sampler, once per boot and CPU).

## Allowed comparisons (fixed now)

- **K48b2 vs K48v5: the rule comparison.** One config key differs (`beta`). Same initialisation, batch
  order, learning rate at every step, images.
- **V1 (021): the older reference.** It enters the rules in two places only: the level that a clean
  validity gain must pass (rule S) and the sharpness that must not be given back (rule Q).
- **023 informs direction only.** Its arms ran 10 epochs. No 10-epoch number is compared with a
  48,000-step number as a level.
- Fitted priors (027) and 021's bars: descriptive or background.

## Findings (2026-12-22; read-only)

1. **One lever.** `beta` is constant from step 1 and enters only the loss, `loss + beta * kl / (H * W)`
   (`src/strike_a_pose/train/trainer.py:193-195`). It touches neither the initial weights nor the
   random streams nor the memory use.
2. **What 023 says about direction** (`docs/results/023-beta-up/README.md`; 10 epochs, v3, seed 0). Beta
   0.1 to 0.2: valid 211 to 362 (+14.7 points), test head -0.48 mm, test MSE +7.4 %, final KL 264 to 178.
   Beta 0.3 added 1.3 points and 5 more points of MSE. So 0.2 is the right dose to try, pose should be
   safe, and **some loss of sharpness is expected**.
3. **The KL line did not hold in 033**: a fall of 3.8 nats came with 8.3 points *less* validity
   (`docs/reference/results-ledger.md`, regularities). It is not used as a rule here.
4. **The old noise units mix two things.** 024's three training seeds gave 211, 251 and 221: standard
   deviation 20.8 counts (2.03 points), of which a binomial draw of 1,024 at 22 % explains 1.30 points,
   leaving about **1.56 points for the training seed**. Both parts grow with the level, as p(1 - p) for the
   training part if the seeds move the log-odds, and as its square root for the binomial part:

   | Share | p(1 - p) against 22 % | Binomial sd, n 1,024 | Binomial sd, n 4,096 |
   |---|---|---|---|
   | 22 % | 1.00 | 1.30 pts | 0.65 pts |
   | 33 % | 1.29 | 1.47 pts | 0.74 pts |
   | 42 % | 1.41 | 1.54 pts | 0.77 pts |
   | 48 % | 1.45 | 1.56 pts | 0.78 pts |

   At 48 % the training part is about 2.3 points (2.9 if none of 024's spread is credited to the
   draw). The difference of two runs then has a standard deviation of **3.4 points (up to 4.3)** with n
   4,096, against 2.9 points under 024's conditions: a factor of 1.17.
5. **Cheap extra samples are possible without code.** `strike-a-pose-eval sample` takes `--seed` and
   `--checkpoint` (`src/strike_a_pose/eval/cli.py:32-34`); the seed only draws z
   (`src/strike_a_pose/eval/sample.py`, `run_sample`). One run took 219.9 s and 5,329 MB in 033. Raising
   `n_samples` in one run instead would raise memory (float64 distance step), so the design uses four
   runs of 1,024.
6. **K48v5's `best.pt` is present** and its SHA-256 equals the one in its sample record
   (`a69f2f08...`). It lives only in `runs/`. V1's checkpoint is gone, so V1 stays at 426 of 1,024.
7. **The machine changed again.** The container booted at about 10:41 UTC today on a 2.80 GHz CPU; 033 used 2.30
   and 2.10 GHz. 033's queue re-read a stored H0 result after its restart; this one must not.
8. **B0 is not needed again.** V1's first epoch, recorded on a 2.80 GHz machine, was reproduced
   exactly on a 2.30 GHz one in 033 (B0 EXACT), and the training code and the lock file are guarded against `5020624`.
9. **No evaluation step loads v5's train split** (033 finding 7). All generative scoring stays on v3:
   area band [2642, 4662] px and the same 51,200 neighbour images.

## Pre-registered rules (fixed 2026-12-22, before any result)

References, unrounded: K48v5 test head **51.8941** mm, test MSE **0.00146938**; V1 test head 64.8024 mm,
test MSE **0.00169166**, valid **426 / 1,024 = 41.60 %**.

**Checks.**

- **C0 (data)**: as 033 (`df56a642...` for v3, `79b3433a...` for v5). Otherwise the queue stops.
- **H0 (sampler)**: 022 V1-short's checkpoint sampled again gives its recorded counts (211 valid, 793
  valid reconstructions), area band and hash: **REPRODUCED**. It is **tied to the boot id, the CPU
  model and the kernel**: a stored result counts only on the machine state that produced it, and a new
  one is made before the first prior samples on any other. NOT_REPRODUCED stops the queue; only the
  lead writes `data/repro034.override`, which must name the boot id, and every verdict then carries
  "provisional (sampler not reproduced)". Checkpoint gone: "sampler not checked on every machine".

**S (prior samples; the primary rule).** Shares over the **4,096 fresh samples** (seeds 1 to 4) of each
model. dS = K48b2 - K48v5, in points. Bar **9.0**, noise unit **4.5** (369 and 184 counts of 4,096).

- **VALID_UP** if dS >= +9.0. It is **MARGINAL** if dS < +13.5, **or** if K48b2's share is below 46.1 % (V1's
  41.60 % plus one unit).
- **VALID_DOWN** if dS <= -9.0; MARGINAL if dS > -13.5.
- **VALID_SAME** if |dS| <= 4.5; **UNCLEAR** otherwise.

*Why these numbers.* 024's units are 8.0 points and 3.9 points. Finding 4's factor of 1.17 makes them 9.4
and 4.6, rounded to 9.0 and 4.5 so that the unit is half the bar. The bar is 2.7 standard deviations of the
difference (2.1 with the cautious estimate). More samples would not help: at n 4,096 the draw
adds only 1.1 points to that difference; the rest is the training seed.

*How the rule guards against a low K48v5 being read as a gain.* K48v5 was singled out **because** its
count was low, so part of its deficit may be luck. The luck has two sources:

1. **The draw of z.** The rule never uses the 341. It uses four sampling seeds that nobody has looked
   at, so this source is removed, not just reduced. The seed-0 counts are reported (D8), not judged.
2. **The training seed.** More samples cannot remove this. The worst case is that beta does nothing,
   the recipe's true level on v5 is V1's 41.6 %, and K48v5's 33 % is a low run. A new run would then
   reach the +9.0 bar with a chance of about **40 %**. That is why a gain of 9.0 to 13.5 points is only
   MARGINAL, and why a clean gain must also land above 46.1 %: in the same worst case that happens
   with a chance of about 3 % (7 % with the cautious estimate).

**R (reading, no rule, decides no row).** K48v5's fresh share against V1's 41.60 %: **FALL_HOLDS** if lower by
4.5 points or more, else **FALL_SHRINKS**. It says how much of 033's fall was the draw. It does not change
033's verdict, which stands as recorded.

**P (pose rail)**, dP = K48b2 test head - 51.8941 mm; the project's 4.2 and 2.09 mm:

- **POSE_HELD** if dP <= +2.09; **POSE_LOST** if dP >= +4.2 (MARGINAL below 6.29); **UNCLEAR** otherwise.

(In 033 the letter P was a reading against the pose-only model. Here it is a rule.)

**Q (sharpness)**, on test image MSE:

- **SHARP_HELD** if at most 1.05 of K48v5's (0.00154285);
- **SHARP_PAID** if above that but at most V1's 0.00169166 (1.151 of K48v5's): a price, still sharper than V1;
- **SHARP_LOST** if above V1's; MARGINAL up to 1.05 of V1's (0.00177624), 033's rail.

*Why not a plain +5 % rail against K48v5.* 023 predicts about +7 %, and the seed range of MSE is 5.4 %
(024), so a +5 % rail would fail on the expected price and on noise. What must not happen is that the arm
gives back the whole sharpness gain that v5 bought. V1's value is that line, and it lies about three
noise units above K48v5's.

**INCOMPLETE**: K48b2 missing or aborted, or either model lacking one of its four fresh runs.
Exception: if K48v5's `best.pt` is lost before K0, the queue stops. If the lead then writes
`data/nofresh034.override`, S is computed from the seed-0 counts (K48b2 against 341 of 1,024) with the
same cut points, and can never be better than MARGINAL.

**What counts as worth keeping.** A kept model must read pose about as well as K48v5, draw no less sharply
than V1, and invent clearly more valid bodies than K48v5. **V1's recipe is not a candidate**: it loses to K48v5
by 12.9 mm and by 15 % in MSE, against 8 points of validity. It returns only if the operator
ranks inventing bodies above reading them.

### Decision table (fixed now; every row is a proposal to the operator)

First match from the top, row 5 first of all.

| # | S | P and Q | Kept model | Proposed next |
|---|---|---|---|---|
| 1 | VALID_UP, not marginal | neither POSE_LOST nor SHARP_LOST | **K48b2** | Proposal A: seed 1 of K48b2 (about 7 h), because the project's base would rest on one seed. Proposal B: stop tuning and choose the new goal (`docs/reference/next-directions.md`, D4: real photographs). |
| 2 | VALID_UP MARGINAL | neither POSE_LOST nor SHARP_LOST | **K48b2, provisional** | **Beta or luck is open.** Proposal A: seed 1 of K48v5 (about 7 h): if it lands 4.5 points or more above seed 0 on the same z, the claim about beta is withdrawn. Proposal B: seed 1 of K48b2. |
| 3 | VALID_UP, marginal or not | POSE_LOST or SHARP_LOST, marginal or not | **K48v5** | **The price is too high.** Proposal A: a fitted prior on K48v5 and K48b2 (027's tool on v3, no training, about 40 min, while both checkpoints exist). Proposal B: two models, K48b2 to invent and K48v5 to read. |
| 4 | VALID_SAME, UNCLEAR or VALID_DOWN | any | **K48v5** | **Beta 0.2 does not clearly buy it back at this scale.** Proposal A: the fitted prior on K48v5 (as in row 3); at 10 epochs it more than doubled validity at beta 0.1. Proposal B: if dS lies between +4.5 and +9.0, seed 1 of K48b2; otherwise accept K48v5's level and choose the new goal. |
| 5 | any of S, P, Q INCOMPLETE | any | undecided | Relaunch the queue (it resumes). If K48b2 aborted (diverged), relaunching does nothing: the lead reads `aborted.json`, and K48v5 stays. |

P UNCLEAR counts as "not lost" in rows 1 and 2, but the README must then say that the pose cost is
unresolved. A fitted prior is a second model: it changes nothing about 021, which stays PARTIAL final.

### What each outcome says (stated now)

- VALID_UP, clean: with this recipe, data and seed, beta 0.2 gives clearly more valid bodies than beta
  0.1, by more than a low K48v5 would explain. One seed: strong evidence, not proof.
- VALID_UP, MARGINAL: the K48b2 **checkpoint** does invent more valid bodies than the K48v5 checkpoint (9 points
  is about 8 standard deviations of the draw). Whether **beta** did it is open.
- VALID_SAME: 023's gain does not carry to 48,000 steps on v5. It does not say that beta never helps.
- SHARP_PAID: the price that 023 foretold, and the model is still sharper than V1.

**Descriptive (no rule).** D1 train fit and gap. D2 losses, KL and val MSE epoch by epoch against K48v5 (same
steps). D3 failure mix, pooled and per seed, and val reconstructions. D4 final KL and the
ledger's line. D5 round trip (V1 15.1, K48v5 9.2 points) and probe. D6 memory, time, loads, sessions, machine
per step. D7 021's four checks (021 stays closed). D8 seed-0 counts of all three models on one z (426, 341, new).

**A free extra check.** Each fresh run also redraws the 1,024 val reconstructions, which do not depend on the
sampling seed. They must equal K48v5's seed-0 record in all four runs, and agree among K48b2's five.

### Expectation (designer, before any result; not a rule)

K48v5 fresh 31 to 36 % (R FALL_HOLDS). K48b2 fresh 41 to 53 %, dS +8 to +20 points: VALID_UP, about even
odds that it is not marginal. Test head 50.5 to 54 mm (POSE_HELD). Test MSE 0.00153 to 0.00160
(SHARP_PAID or SHARP_HELD). Final KL 150 to 170. Train fit 44 to 48 mm. Mean epoch 1,100 to 1,400 s;
peak RSS 6.2 to 6.7 GB. Likely row: 1 or 2.

## Design decisions (designer, with reasons)

1. **Fresh samples of both models are in**: about 30 minutes in all, no code. They remove the draw
   of z from the question and halve the binomial noise. K0 runs first, because its checkpoint could vanish.
2. **More than 4,096 samples: no.** The training seed dominates from there.
3. **A fitted prior is out of this slice.** It answers another question (is the hole in the prior or the
   decoder?) and changes no rule. It is the first proposal of rows 3 and 4.
4. **No B0 equivalent** (finding 8). K48v5's own first epoch would cost about 26 minutes, and a last-digit
   difference between machines cannot matter against a bar of 9 points.
5. **A second training seed now: no.** It doubles the cost, and row 1 or 2 asks for it only if needed.
6. **Probe and round trip stay, last.** They test plausibility, which validity does not. They carry no
   rule and are dropped if the task cap is reached.
7. **No change under `src/`**; guard base `5020624`.

## Limits (stated in the results README)

- One training seed per arm. The seed spread at 48,000 steps is unmeasured. The units are scaled from
  three seeds at 10 epochs, and a standard deviation from three values is itself rough.
- The scaling with p(1 - p) is an assumption. The two fresh sets share z; the noise figures ignore that.
- V1 has 1,024 samples from one sampling seed and cannot be sampled again (standard deviation 1.5 points).
- K48v5's epochs 14 and 15 ran on another CPU than the rest; K48b2 may run on yet another.
- One dose of beta. Nothing is said about 0.15 or 0.3 at this scale.
- Validity is a silhouette test with v3's band; it does not test the pose. The round-trip threshold is
  recalibrated per model, so margins of different models are not measured with one ruler.
- One draw of poses, synthetic data, mean body shape, eight ring cameras.

## Designer doubts (for the lead to rule on)

1. **If K0 finds K48v5 near V1's level** (R FALL_SHRINKS), the reason for this slice weakens before the
   six-hour run starts. As written the queue goes on, since the operator chose the run and dS still
   has a meaning. Alternative: stop after K0 and ask the operator. Accept "go on, and tell the operator"?
2. **V1's level inside rule S.** A gain of 13.5 points that ends below 46.1 % is called MARGINAL. This is
   strict: a true level of 46 % would earn a clean verdict only half the time. Accept?
3. **Q's line is V1's MSE, not +5 % on K48v5.** The arm may cost up to 15 % of sharpness and still be kept.
   Too lenient?
4. **Row 2 names K48b2 as kept, provisionally.** The alternative is to keep K48v5 until a seed settles it.
   I chose the checkpoint that demonstrably does better, with the label.
5. **V1's recipe is ruled out as a kept model** unless the operator ranks inventing first. This is a value
   judgement; the operator should see it stated.
6. **The task cap is six**, as in 033, with four or five expected. At the cap, the probe and the round
   trip are dropped.

## Lead rulings (2026-12-22, before any file or result)

1. Accepted: after K0 the queue goes on whatever R says. The operator chose the run, and dS is measured
   against the fresh samples in either case. The reading R goes to the operator with the verdict.
2. Accepted: a clean VALID_UP also needs 46.1 %. Strict is right when the comparison model was picked for
   its low count.
3. Accepted: Q's line is V1's MSE. A +5 % rail would sit inside the seed range. The README states the
   price against K48v5 in percent next to the verdict.
4. Accepted: row 2 names K48b2, always with the word "provisional".
5. Accepted: V1's recipe is not a candidate. The operator is told that this ranks reading above inventing.
6. Accepted: cap six; at the cap the probe and the round trip are dropped, and S, P and Q stand without them.

7. **Task cap raised from six to eleven** (2026-12-22, 14:06 UTC, after epoch 2 of 15 and before any K48b2
   result). The machine runs this training about 2.2 times slower than 033's (epochs 2,775 and 2,867 s
   against 1,249 s; load 743 to 939 s), so one 2 h task holds two epochs. The cap protects
   against a run that never ends, not against a slow one. No rule, cut point or config changes. The
   probe and the round trip stay last and are dropped if the new cap is reached.

## Functional requirements

- FR-001 Seven configs (plan.md "Configs").
- FR-002 Queue `docs/campaign-scripts/beta034_queue.sh` (plan.md, full text).
- FR-003 No change under `src/`, `uv.lock`, `pyproject.toml`, `splits/`, existing configs, tests or campaign
  scripts; training code identical to `5020624`.
- FR-004 Test `tests/test_beta034_files.py` (tasks.md).
- FR-005 Results `docs/results/034-beta-up-v5/` (records only, no `.pt`, no pack): README with C0, H0, S,
  P, Q, the reading R, D1 to D8, the decision row, limits, expectation vs outcome and an **ELI5**; roadmap
  bullet, ledger rows, handoff note.

## ELI5

Our model reads a body's pose from a silhouette, redraws the picture, and can invent new bodies.
Practising on four times as many poses made it read much better, but it seemed to invent fewer proper
bodies: 341 out of 1,024 instead of 426. There is a knob, beta, that makes the model keep its inner code
tidy. In short practice runs, turning it up gave many more proper bodies and slightly blurrier pictures.
Now we turn it up in a full-length run.

There is a trap. We picked this model for a second look because its score was low, and a low score is
partly bad luck. Any new try would then look better, even if the knob did nothing. So we first ask the
old model to invent 4,096 new bodies, give the new model the very same task, and compare
those. A small improvement gets the label "could still be luck"; only a large one that also beats the
older model counts as clear. The new model must also still read poses well and draw no blurrier than
that older model. It is one run, so the answer is a strong hint, and the operator decides.
