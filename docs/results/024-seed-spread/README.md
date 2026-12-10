# 024 seed spread — the 10-epoch control at training seeds 0, 1, 2

Verdict (rule R1): **the 022 and 023 verdicts stand.** Prior valid ranges over **40 counts =
3.9 pts** across the three training seeds (211, 251, 221 of 1,024), below the pre-registered
8.0 pts (82 counts). R2: each recorded effect (022 −102, 023 A +164, 023 B +151 counts) exceeds
that range.

Spec: `specs/024-seed-spread/spec.md` (rules P1, R1, R2 fixed 2026-12-10 before any result).
All three runs: `configs/smpl_proc_v3/ae_l128_vae_beta0.1_pose_l0.03_e10*.yaml` (128-d VAE,
β 0.1, pose head λ 0.03 on μ, 10 epochs); prior samples n 1,024, sampling seed 0 (the same z
for every model).

## P1 table

| training seed | prior valid | test head | test MSE | final train KL | record |
|---|---|---|---|---|---|
| 0 (recorded, 022) | 211/1024 = 20.6 % | 79.40 mm | 0.0020855 | 264.2 | `docs/results/022-head-on-z/` |
| 1 | 251/1024 = 24.5 % | 81.05 mm | 0.0021146 | 258.6 | this folder |
| 2 | 221/1024 = 21.6 % | 81.49 mm | 0.0021979 | 261.2 | this folder |
| **mean** | 227.7/1024 = 22.2 % | 80.65 mm | 0.0021327 | 261.3 | |
| **range** (max − min) | 40 counts = 3.9 pts | 2.09 mm | 0.0001124 (5.4 % of seed 0) | 5.6 | |

Descriptive extras (no rule):

| seed | fail components / area | recon valid (val) | val head | val MSE |
|---|---|---|---|---|
| 0 | 599 / 214 | 77.4 % | 81.87 mm | 0.0021055 |
| 1 | 485 / 288 | 76.3 % | 83.59 mm | 0.0021351 |
| 2 | 335 / 468 | 72.9 % | 83.80 mm | 0.0022194 |

## R1 and R2, applied mechanically

- **R1**: count range 40 < 82 (range_pts 3.91 < 8.0) → the 022 and 023 verdicts **stand**
  (022 head on z HURTS; 023 A and B HELPS on prior valid).
- **R2** (|effect| vs count range 40):
  - 022 head on z, −102 counts (−10.0 pts): **exceeds** (2.6 × the range).
  - 023 A β 0.3, +164 counts (+16.0 pts): **exceeds** (4.1 ×).
  - 023 B β 0.2, +151 counts (+14.7 pts): **exceeds** (3.8 ×).

## Other observations (descriptive, not rules)

- Seed 0 has the lowest prior valid of the three; the seed mean (22.2 %) is 1.6 pts above it.
- The failure mix moves much more than the valid count: fragmented bodies 599 → 485 → 335 while
  area failures rise 214 → 288 → 468. Single-seed readings of the failure mix (as in the 023
  README) are weaker than readings of the valid count.
- Test MSE varies by 5.4 % across seeds (seed 2 is +5.4 % over seed 0). The 023 MSE rail was
  "≤ seed-0 control × 1.05"; seed 2 of the **control itself** would have failed that rail. The
  023 β 0.2 breach (+7.4 %) is therefore only slightly larger than the seed spread; the β 0.3
  breach (+12.7 %) is clearly larger. This does not change the 023 decision (the goal is closed
  and 024 reopens nothing), but a future rail should be set against a seed range, not one run.
- Test head varies by 2.1 mm; seeds 1 and 2 are above the 021 bar of 80 mm at 10 epochs (the
  bar applies to 60-epoch models, where V1 scored 64.8 mm).
- Final train KL varies by 5.6 nats, small next to the β effect (264 → 178 → 141 in 023).

## Checks

- Seed-0 reuse: queue preflight logged "seed 0 reused: no diff in src/ uv.lock pyproject.toml
  since c5d962c…". Both new runs trained at commit `53a656b` (dirty false), whose `src/`,
  `uv.lock` and `pyproject.toml` equal `c5d962c`'s.
- Seeds: train `config.yaml` has `seed: 1` / `seed: 2`; both sample configs have `seed: 0`.
- Data: manifest content hash equal to the pin `d3cc3594…` (queue preflight); anchor marker of
  2026-12-02 reused (warm container).
- Run log: the first 2 h tracked task finished S1 (train 59 min, sample 2.5 min) and S2's 10
  epochs, then hit the time cap during S2's final evaluation. A second tracked task resumed S2
  from its epoch-10 checkpoint (evaluation only, 3 min), then sampled it; `QUEUE_DONE`. Peak RSS
  6.0 GB / 5.8 GB (limit 12 GB).

## Limits (spec)

- Three seeds give a rough range, not a variance estimate.
- The spread is measured at 10 epochs; the 60-epoch spread (the 021 bar, the V1-vs-V2 4.4 pts
  reading) may differ.
- The spread is measured at β 0.1 with the head on μ only. Applying it to the head-on-z and
  β 0.2 / 0.3 arms assumes their seed spread is similar, which is unmeasured.
- Nothing here reopens the closed 021 goal (PARTIAL final).

Expectation vs outcome: expected a range of about 3–6 pts (R1 does not fire), head within
about ±2 mm, MSE within about ±3 %. Outcome: 3.9 pts and 2.1 mm as expected; MSE spread 5.4 %,
wider than expected.

## ELI5

We trained the same model three times, changing only the dice roll used at the start (which
random numbers it begins with and the order it sees the pictures). Then we asked each copy to
draw 1,024 random bodies. The copies drew 211, 251 and 221 good bodies — about 4 points apart.
The earlier experiments moved that number by 10 to 16 points, much more than the dice roll does,
so their conclusions still hold. One warning: picture sharpness also wobbled by about 5 % between
dice rolls, which is as big as the 5 % limit we used before. So that limit was stricter than the
noise allows, and future limits should allow for it.
