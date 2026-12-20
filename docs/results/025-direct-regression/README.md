# 025 direct regression — pose-only training against the 10-epoch VAE control

Verdict (rule R1): **TIE.** Arm D (plain AE, pose weight 10,000, three seeds) reads pose at a
mean test head error of 78.96 mm; the recorded control (128-d VAE, beta 0.1, lambda 0.03, three
seeds) reads 80.65 mm. D minus control = -1.68 mm, inside the pre-registered margin of 4.2 mm
(DIRECT_BETTER needed D mean <= 76.4466 mm). R2: no seed-0 gap to split.

Spec: `specs/025-direct-regression/spec.md` (rules R1, R2 fixed 2026-12-19 before any result).
All runs: `configs/smpl_proc_v3/`, 10 epochs, batch 64, lr 1e-3 cosine, AdamW weight decay 0,
128-d latent, pose head on mu. Control records are reused (`git diff --quiet c5d962c HEAD --
src/ uv.lock pyproject.toml` exits 0; the queue preflight checked it).

## Main table (test head error, mm; lower is better)

| Arm | Seed | Test head | Val head | Final train_pose | Scored epoch | Record |
|---|---|---|---|---|---|---|
| Control (VAE, beta 0.1, lambda 0.03) | 0 | 79.4009 | 81.8733 | 0.10722 | 10 | `docs/results/022-head-on-z/` |
| Control | 1 | 81.0527 | 83.5880 | 0.11352 | 10 | `docs/results/024-seed-spread/` |
| Control | 2 | 81.4862 | 83.8008 | 0.11692 | 10 | `docs/results/024-seed-spread/` |
| **Control mean** | | **80.6466** | 83.0874 | 0.11255 | | |
| D (plain AE, lambda 10,000, final weights) | 0 | 79.0611 | 81.5546 | 0.10974 | 10 | this folder |
| D | 1 | 79.5512 | 81.6725 | 0.11007 | 10 | this folder |
| D | 2 | 78.2811 | 80.3653 | 0.10784 | 10 | this folder |
| **D mean** | | **78.9645** | 81.1975 | 0.10922 | | |
| P (plain AE, lambda 0.03, best_val) | 0 | 80.3869 | 82.8654 | 0.11231 | 10 | this folder |

Ranges: control 2.0853 mm (79.4009 to 81.4862); D 1.2701 mm (78.2811 to 79.5512).

## R1 and R2, applied mechanically

- **R1**: control mean C = 80.6466 mm (matches the pre-registered value). D mean = 78.9645 mm
  over 3 seeds. D - C = -1.6821 mm. Thresholds: DIRECT_BETTER if D <= 76.4466; VAE_BETTER if D
  >= 84.8466. Neither holds, so **TIE**.
- **R2** (arm P, seed 0, descriptive): C0 = 79.4009, P0 = 80.3869, D0 = 79.0611. Total gap
  G = C0 - D0 = 0.3398 mm. |G| < 2.09 mm, so **no seed-0 gap to split**. For the record, the
  KL share K = C0 - P0 = -0.9860 mm and the reconstruction share R = P0 - D0 = 1.3258 mm
  (G = K + R). One seed per arm cannot be separated from seed noise (about 2 mm).

## Reading (interpretation, separate from the verdict above)

- Training on pose alone reads pose no better than the VAE that also reconstructs: 1.7 mm
  apart, inside the pre-set margin and under the control's own 2.1 mm seed range. The
  reconstruction and KL terms cost pose accuracy nothing measurable at 10 epochs.
- So the roughly 80 mm error at 10 epochs is not caused by sharing the latent with
  reconstruction. The limit is elsewhere. Candidates: encoder and head capacity, the short
  schedule, the number of distinct training poses (6,400), or the ambiguity of a silhouette
  itself. None of these was tested here.

## Descriptive extras (no rule)

| Run | Test image MSE |
|---|---|
| Control mean (seeds 0 / 1 / 2) | 0.0021327 (0.0020855 / 0.00211463 / 0.00219787) |
| P (plain AE, lambda 0.03) | 0.00204166 |

- Decoder fitted to a pose-only latent (not a reconstruction result): arm D test image MSE
  0.00464693 / 0.00454737 / 0.00466434 (seeds 0 / 1 / 2).

## Checks

- Every D `metrics.json`: `selection.weights` final, epoch 10, `model.variational` false,
  `pose_head.pose_weight` 10000.0. P: `model.variational` false, `pose_weight` 0.03, scored
  epoch 10 (best_val picked the final epoch).
- Each `config.yaml` has the intended seed (D: 0 / 1 / 2; P: 0).
- Each `run_info.json`: git commit `23a33b0`, dirty false; `git diff --quiet c5d962c 23a33b0 --
  src/ uv.lock pyproject.toml` exits 0 for all four runs.
- The control mean recomputed from the three `metrics.json` files equals 80.6466 mm.

## Run log

| Run | Epoch time (mean `epoch_s`) | Train wall | Run wall | Peak RSS |
|---|---|---|---|---|
| D seed 0 | 325.1 s | 3,252 s | 3,469 s | 6,121 MB |
| D seed 1 | 329.5 s | 3,296 s | 3,454 s | 6,097 MB |
| D seed 2 | 333.4 s | 3,334 s | 3,498 s | 6,013 MB |
| P seed 0 | 326.4 s | 3,265 s | 3,428 s | 6,108 MB |

Deviations. Three tracked tasks were needed (the plan allowed at most three).
- Pass 1 hit the 2-hour cap about 4 minutes into seed 2, before that run's first checkpoint.
- Pass 2's resume of seed 2 failed with "no checkpoint.pt". The queue then ran arm P, then
  stopped with `MEMORY_STOP` on seed 2. That was a false out-of-memory reading: the peak RSS of
  the other runs was about 6.1 GB of 15 GB.
- The lead removed the empty seed-2 run folder, and pass 3 trained seed 2 from scratch to
  `QUEUE_DONE`.
- Queue defect for future slices: a run killed before its first checkpoint cannot resume, and the
  queue misreads it as out of memory.

## Limits (spec)

- 10 epochs, not 60. 10-epoch head errors (about 80 mm) are not 60-epoch ones (V1: 64.8 mm); the
  gap between arms may change with training length.
- Lambda 0.03 gives the control's pose loss a small share of its objective. This compares "pose
  as a side task" with "pose as the only task", not "VAE vs no VAE at a tuned lambda".
- Arm D is pose-only up to a 1e-4 relative weight on reconstruction (lambda 10,000, not an exact
  zero): near pose-only, not exact.
- Synthetic silhouettes only (`smpl_proc_v3`).
- The direct model cannot generate, and its reconstruction is not a goal.
- Arm D has no `logvar` layer and scores its final epoch; the control scored its final epoch too.
- Arm P is one seed. R2 is a reading, not a test.

Expectation vs outcome: expected D mean about 70 to 77 mm and P about 76 to 80 mm. Outcome: D
78.96 mm (above the expected band) and P 80.39 mm (just above it). The direct arm did not
gain what was expected.

## What the verdict means for the roadmap (TIE, fixed before the run)

Reconstruction and KL cost no pose accuracy beyond 4.2 mm at 10 epochs. Keep the joint model as
the pose base (it also reconstructs and generates); no direct-regression branch.

## ELI5

We asked: does the picture-drawing part of our model get in the way of reading the pose? To
find out, we trained a copy that only cares about the pose and ignores drawing, and compared it
with the usual model that does both. The pose-only copy was off by about 79 mm on average; the
usual model by about 81 mm. That 2 mm difference is smaller than the wobble you get just from
re-running the same model with a different random start, so the two are effectively tied.
Learning to draw the picture does not hurt pose reading, at least in this short 10-epoch
training. The roughly 80 mm error must come from somewhere else: maybe the model is too small,
maybe 10 epochs is too short, maybe 6,400 different poses is too few, or maybe a flat silhouette
simply does not show enough to tell the pose. We did not test those.
