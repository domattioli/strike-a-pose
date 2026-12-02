# Research: Head on z (slice 022)

## R1 Why head on z, and why now

021 fixed the order before its run (operator ruling 2026-11-03): if generation fails, "head on
z" first, then "beta 0.03". V1 failed only on validity (41.6 % < 56 %). The V2 control says the
head costs 4.4 points of validity (46.0 % vs 41.6 %, 2.0 sd, HURTS). A head on μ is trained on
points the prior never draws exactly (μ, not μ + σ·ε); a head on z sees the same noisy codes
the decoder sees, so whatever pose structure it imposes is imposed on the region the posterior
(and, through the KL, the prior) covers. That is the one change this slice tests.

## R2 Mechanics (D1)

`z = reparameterize(mu, logvar)` (then dropout when on) is already computed for the decoder;
the head reads that tensor. No extra `randn`, so the RNG stream, the decoder input and the
history columns are unchanged; only the pose term's operand changes. Gradients of
λ·pose(head(z)) reach μ (∂z/∂μ = I) and logvar (∂z/∂logvar = ½·σ·ε). With dropout > 0 the head
sees the dropped-out z (literally the decoder's input); V3 has dropout 0, so z = μ + σ·ε.
`pose_input: "mu"` leaves the operand `mu`: same tensor, same float ops as 021, hence the
frozen-loop `torch.equal` test (tasks T010).

## R3 Records (D1, Q3)

`metrics.json.training.objective` is `{"weight_decay": …, **asdict(objective)}`: every
`Objective` field is listed for every run (020 added `gradient_weight: 0.0` to every new
record this way; 021 added no field). Following that pattern, `pose_input` appears in every
new record (`"mu"` by default). Special-casing "only when z" would need a filter on `asdict`
and would make the record depend on a value, unlike every other field. Old record copies under
`docs/results/` are never rewritten; the only tests touching the exact objective dict
(`tests/test_train_variants.py::test_regularized_run_repeats_and_records`) gain one key. The
`pose_head` block (spec 018 FR-005) gains `"pose_input"` next to `"pose_weight"`.

## R4 Pre-registered expectation (D5; honest prior)

- Units: n 1024 each. V1 426 / 1024 = 0.416016, V2 471 / 1024 = 0.459961. V3 vs V1 at 2 sd:
  HELPS iff V3 ≥ 471 / 1024 (sd ≈ 0.0219), HURTS iff V3 ≤ 381 / 1024. V3 vs V2: HELPS iff
  ≥ 517 / 1024, HURTS iff ≤ 426 / 1024. GOAL bar 0.56 = 574 / 1024 (0.5605).
- The head costs 4.4 points (V2 − V1) and going from 64-d to 128-d costs 13.0 points (R2b-v3
  59.0 % − V2 46.0 %). Even if head on z removed the head's whole cost, V3 ≈ 46 %, ten points
  under the bar. **GOAL-MET is unlikely** (it needs V3 to beat the no-head control by 10
  points). The informative outcome is the comparison: does head placement move validity at
  all (HELPS = the head's cost is removed; NO-DIFFERENCE = placement does not matter at this
  resolution; HURTS = worse).
- Direction is genuinely open. For: the head's structure lands on the sampled region. Against:
  the pose loss on z is lowered by shrinking σ in the pose-carrying dimensions, which raises
  the KL (V1 237.5 nats, V2 227.9) and leaves holes between posteriors that prior samples fall
  into. The per-pixel KL weight β/(H·W) = 0.1 / 49152 is small next to λ = 0.03, so the second
  effect can be strong. Lead's prior: NO-DIFFERENCE or HURTS more likely than HELPS.
- Pose and pixel: the head trains on noisy inputs and is scored on μ; V1 had 13 mm of slack
  (66.8 / 64.8 vs 80) and 2.8 % of pixel slack (×1.022 vs ×1.05). Expect both to hold; a pixel
  failure would be informative (the noise-robust head pulling the encoder harder).
- Round-trip margin: V1 15.1 points (bar 13). Not predicted.

## R5 Sample run without a reference (D3)

`SampleConfig.reference_checkpoint` defaults to None (`eval/sample_config.py`); `run_sample`
draws `z = randn(n, latent, generator=manual_seed(seed))` before any reference decode, decodes
the reference only when present (`ae_prior` set), and scores each set on its own
(`score_set`); area bounds come from the train masks. So `sets.vae_prior` (valid fraction, n)
is the same with or without the reference. The round trip (`rebuild_sets`) mirrors this, the
control RNG is keyed per set (`SET_ORDER.index(name)`) and τ comes from `real_test`, so the
`vae_prior` round trip is also independent of the reference. V1's sample run had L1 as
reference; its `ae_prior` (0 % valid) is never used by the report.

## R6 Diagnostics (reported, never gated)

From V3's `history.csv` last row vs V1's: `train_kl` (V1 237.52 nats) and `train_pose` (V1
0.02571). A clearly higher KL with V3 supports the σ-shrinking reading of R4; printed in the
results README beside the verdict.

## R7 Data identity on a fresh machine (D4, D8)

The split pins the manifest content hash (generating code excluded, spec 007); the raw
`manifest_sha256` will differ from 021's 05e13c86… because the code commit differs, so the
queue checks the content hash (= the loader's check, `check_split_for`) and the pinned literal.
Pixels are not covered by the manifest; the anchor (tasks C001) re-runs the baselines
(≈ 2 min, 3.8 GB) and requires the committed `splits` block exactly; it also records whether
`checksums_sha256` equals df56a642… (pixel-identical regeneration; informational, the baseline
match is the gate).

## R8 Budget and memory

V1 (same architecture and data): train 22,925 s (6.4 h, 60 epochs, no early stop), peak RSS
6.2 GB; probe 2,024 s; sample 161 s, 5.5 GB; round trip 356 s, 2.8 GB. V3 ≈ 7.1 h (D7 envelope
6.5 + 0.5 + 0.3 + 0.3 = 7.6 h). One train run, so no memory gate between runs; peak RSS is
logged.

## R9 Rejected

A second seed of V3 (budget; one-seed comparison as 021), β 0.03 now (second step, after this
verdict), head on z with a σ floor or a stop-gradient into logvar (a different method, not the
named step), re-running V1 / V2 on the regenerated data (their records are the references; the
anchor checks the data is the same).
