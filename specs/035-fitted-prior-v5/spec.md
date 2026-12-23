# Feature Specification: does a fitted prior make the kept model invent valid bodies?

**Feature Branch**: `035-fitted-prior-v5` (stacked on `034-beta-up-v5`, with `main` merged in)
**Created**: 2026-12-23
**Status**: Rules fixed before any result. Approved by the operator on 2026-12-23 as the last test
of this model line, with the pass mark of 606.

**Why**: "Generate" is the only part of the goal line the kept model K48v5 fails: 341 of 1,024
N(0, I) samples are valid at seed 0 (1,370 of 4,096 fresh ones, 33.45 %). Row 4 of slice 034 names
this test as proposal A. It asks whether the low share comes from where latents are drawn or from
the decoder. At 10 epochs and beta 0.1, slice 027 raised 211 to 523 of 1,024 the same way.

## What runs

`strike-a-pose-eval fitted-prior --config configs/smpl_proc_v3/fitted_prior_035.yaml`, unchanged
tool, unchanged settings (spec 027), on `smpl_proc_v3`, V1's yardstick. Two checkpoints: K48v5
(judged) and K48b2 (descriptive). No training, no change under `src/`.

## Rules (all counts out of 1,024)

- **H1 harness**: the tool must reproduce the recorded seed-0 counts exactly (K48v5 341 valid prior
  samples, K48b2 421). If it fails at 2 threads, one rerun at 4 threads is allowed, as in 027. If that
  fails too, nothing counts.
- **G1 copy guard**: `recon_train` must be COPYING, else the guard is void and a PASS is labelled so.
- **F, the one judged number**: the valid count of `gmm50` on K48v5. `gmm50` is named now, so there is
  no choice among fitted sets after the result.
  - **PASS**: 606 or more, and not COPYING.
  - **FAIL**: 542 or less, or COPYING.
  - **UNRESOLVED**: 543 to 605. No rerun.
  - The bar is the 021 goal line's 56 % (574 of 1,024), plus or minus 2 standard deviations of a draw of
    1,024 (about 32). 606 is also the best recorded share from plain N(0, I) (R2b-v3, 59.0 %).
- **T, only after a PASS (description, no rule)**: both checkpoints sampled and fitted again with the
  foreground threshold 0.15 in place of 0.075, because faint halo can join broken pieces and
  inflate a pass.
- Everything else (K48b2, the other fitted sets, temperatures) is descriptive. The tool prints 027's R1 to
  R3 labels; they are not verdicts of this slice.

## What each outcome means

- **PASS**: K48v5's decoder can draw valid bodies when its latents come from where the encoder puts them.
  Whether such a sampler, a second fitted part, may be presented as the generator is the operator's choice.
- **FAIL**: generation is recorded as unsolved for this model line.
- **UNRESOLVED**: reported as such, and the line closes.

In every case: no further training of this recipe, K48v5 stays the kept model, and the 021 goal stays
PARTIAL final (it asks for N(0, I) samples).

## Limits, stated now

- One sampling seed, one EM seed, one training seed per model.
- The density is fitted on v3's 51,200 train images, a quarter of the images K48v5 was trained on, and the
  copy guard sees only those.
- Valid means a silhouette of plausible size in one piece. It does not mean a proper human pose; pictures
  are shown beside every count.

## Expectation (a guess, not a rule)

537 to 646, carried over from the share of the gap that slice 027 closed at 10 epochs. Any of the three
outcomes is plausible. Time: 40 to 90 minutes, one tracked task, about 5.3 GB.

## Amendment, 2026-12-23, after the first harness check and before any judged number

The first run (2 threads) stopped at the harness for K48v5, before any density was fitted. Every count
matched the record (341 valid prior samples, 905 valid reconstructions, every failure count), but the
mean foreground of the reconstructions read 4098.01 px against the recorded 4098.0. The tool compares
that mean at 6 digits, which is stricter than H1 above, which names counts. The record was made on
another machine.

1. The one 4-thread rerun H1 allows is used now.
2. If it stops again with every count equal and only a mean different, H1 as written (counts) is met and
   only the tool's stricter check blocks. Both reference samples are then drawn again on this machine with
   the unchanged `sample` command and their recorded configs. If their counts equal the committed
   ones, they serve as the expected records for one last run. If any count differs, nothing counts.
3. The judged number, its bars and its meaning do not change.
4. The 4-thread rerun was lost when the container was replaced, before it reported anything. `smpl_proc_v3`
   is generated again from its config, its content hash checked against the committed split, and the
   checkpoints restored from the private copies with matching SHA-256. The rerun then starts afresh.
