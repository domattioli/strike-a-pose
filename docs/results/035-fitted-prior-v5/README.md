# 035 fitted prior: can the kept model invent valid bodies after all?

**Verdict F: PASS.** With latents drawn from a 50-part mixture fitted to the encoder's codes (`gmm50`), K48v5 gives
**680 of 1,024** valid bodies (66.4 %), against 341 (33.3 %) from plain N(0, I). The pass mark, fixed before the
run, was 606. The set is not copying: 26 samples are very close to a training image, the flag is at 103.

No model was trained. The 021 goal stays **PARTIAL final**: it asks for N(0, I) samples, and a fitted density is a
second part next to the model. K48v5 stays the kept model.

Spec, rules and amendment: `specs/035-fitted-prior-v5/spec.md`. Tool and definitions of the sets: slice 027.

![K48v5 samples by set; each row shares its noise across the columns from prior to gmm50](fitted-prior-035-on-v3-20261223T214623Z/samples_K48v5.png)

## Rules applied

- **H1 harness: passed** at 4 threads for both models, on the last of three starts (see the run log).
- **G1 copy guard: valid** for both; `recon_train` is COPYING, as it must be.
- **F: PASS**, 680 against 606, not COPYING.
- **T (description, run because F passed):** at the stricter foreground threshold 0.15, `gmm50` gives 874 of 1,024
  (85.4 %) and N(0, I) 405 (39.6 %). So faint halo joining broken pieces does not explain the pass.

## K48v5 (judged on `gmm50` only)

| Set | Valid / 1,024 | % | Fail area / pieces | Copy count | COPYING | Valid at 0.15 |
|---|---|---|---|---|---|---|
| `prior` | 341 | 33.3 | 216 / 467 | 0 | no | 405 |
| `prior_t0.85` | 544 | 53.1 | 104 / 376 | 0 | no | 489 |
| `prior_t0.7` | 536 | 52.3 | 307 / 181 | 0 | no | 367 |
| `diag` | 368 | 35.9 | 424 / 232 | 0 | no | 576 |
| `full` | 498 | 48.6 | 364 / 162 | 0 | no | 729 |
| `full_agg` | 479 | 46.8 | 379 / 166 | 0 | no | 695 |
| `gmm10` | 594 | 58.0 | 328 / 102 | 0 | no | 800 |
| `gmm50` | 680 | 66.4 | 270 / 74 | 26 | no | 874 |
| `agg_post` | 896 | 87.5 | 128 / 0 | 920 | yes | 977 |
| `recon_train` | 902 | 88.1 | 122 / 0 | 947 | yes | 979 |
| `recon_val` | 905 | 88.4 | 119 / 0 | 52 | no | 989 |
| `real_heldout` | 1006 | 98.2 | 18 / 0 | 36 | n/a (reference) | 1006 |

## K48b2 (beta 0.2, descriptive)

| Set | Valid / 1,024 | % | Fail area / pieces | Copy count | COPYING | Valid at 0.15 |
|---|---|---|---|---|---|---|
| `prior` | 421 | 41.1 | 361 / 242 | 0 | no | 587 |
| `prior_t0.85` | 650 | 63.5 | 147 / 227 | 0 | no | 707 |
| `prior_t0.7` | 777 | 75.9 | 101 / 146 | 0 | no | 653 |
| `diag` | 401 | 39.2 | 474 / 149 | 0 | no | 663 |
| `full` | 451 | 44.0 | 441 / 132 | 0 | no | 719 |
| `full_agg` | 458 | 44.7 | 441 / 125 | 0 | no | 736 |
| `gmm10` | 576 | 56.2 | 375 / 73 | 6 | no | 827 |
| `gmm50` | 655 | 64.0 | 306 / 63 | 29 | no | 873 |
| `agg_post` | 876 | 85.5 | 148 / 0 | 827 | yes | 970 |
| `recon_train` | 875 | 85.4 | 149 / 0 | 893 | yes | 973 |
| `recon_val` | 892 | 87.1 | 132 / 0 | 52 | no | 986 |
| `real_heldout` | 1006 | 98.2 | 18 / 0 | 36 | n/a (reference) | 1006 |

`Fail area / pieces` counts samples of implausible size, then samples in more than one piece. The last column is
check T. The tool also prints slice 027's R1 to R3 labels; they are not verdicts here.

## Reading

- The low validity of K48v5 comes largely from where latents are drawn, not from the decoder. The mixture closes 0.60
  of the gap between N(0, I) and decoded training codes.
- Correlations between the 128 numbers help (`full` 498 against `diag` 368), and separate clusters help more
  (`gmm50` 680).
- With the mixture, the two models no longer differ clearly: K48v5 680, K48b2 655.
- Shrinking N(0, I) to temperature 0.7 gives K48b2 777 valid samples at the usual threshold and 653 at 0.15. It
  also draws on fewer distinct neighbours: 405 nearest training images against 946 for `gmm50`. This was not a
  candidate, so it is an observation only.
- By eye, `gmm50` bodies are cleaner than N(0, I) ones, but stray limbs and loose pieces remain in the four shown.

## Limits

- One sampling seed, one EM seed, one training seed per model. Two standard deviations of a draw are about 32 counts.
- The density is fitted on v3's 51,200 training images, a quarter of those K48v5 was trained on. The copy guard sees only those.
- "Valid" means an outline of plausible size in one piece, not a proper human body.
- The tool does not save the fitted density, so using it as a generator needs a small extra step.
- This gap between a VAE's prior and its codes is a known weakness (the "prior hole"). A stronger learned prior, such as
  latent diffusion, was not tried.

## Run log

| Start | Outcome |
|---|---|
| 2026-12-23, 2 threads | Stopped at the harness before any fit: all counts equal, one mean 4098.01 against 4098.0 px. Its record was lost with the container; the spec's amendment, written the same hour, describes it |
| 2026-12-23, 4 threads | Lost when the container was replaced, before reporting anything |
| 2026-12-23 21:46 to 22:15 UTC, 4 threads | The judged run. Complete, 1,751.5 s, peak 5,363.0 MB, commit `eb2bef3`, clean tree |
| 2026-12-23 22:20 to 22:51 UTC, 4 threads | Check T. Complete, 1,908.0 s, peak 5,362.7 MB |

`smpl_proc_v3` was generated again in the new container and its content hash equals the committed split's. The
checkpoints came from private copies with the recorded SHA-256. The amendment's fallback was not needed.

## Expectation against outcome

Expected 537 to 646 for `gmm50`; measured 680, above the range.

## ELI5

The model turns a body into 128 numbers and can draw a body from 128 numbers. To invent one, we used to pick the
numbers at random, and two out of three drawings came out broken. But real bodies use only some regions of number
space. When we first learn where those regions are and pick from them, two out of three drawings pass the check. The
drawing skill was there; we were asking for the wrong numbers. Some drawings still have an extra limb.
