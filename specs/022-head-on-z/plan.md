# Implementation Plan: Head on z

**Branch**: `022-head-on-z` | **Date**: 2026-12-02 | **Spec**: [spec.md](spec.md)

## Summary

One new train key `pose_input: "mu" | "z"` (default `"mu"`, bitwise today's loop): with `"z"`
the VAE's pose head reads the reparameterized z the decoder gets. Evaluation unchanged (μ). The
021 report gains `--names`, `--versus`, `--tried` (byte-identical without them). Campaign on
the regenerated `smpl_proc_v3`: V3 = V1 + `pose_input: z`, probe, prior samples, round trip;
≈ 7.1 h. Verdict and V3-vs-V1 comparison fixed in spec.md before the run.

## Technical Context

Python ≥ 3.11, PyTorch CPU, pytest, ruff (line 100). No new dependency. 4 vCPU, 12 GB memory.
Fresh container: `runs/` empty, all checkpoints gone; every reference comes from a committed
record copy under `docs/results/` (list below). Dataset regenerated from seed 0 in `data/`
(background job; do not touch).

## Constitution Check

- I Library-first: next-step logic in `eval/generative.py`; script thin. PASS.
- II CLI / config: one new key, default = old behaviour, legacy value for resume; three
  committed configs; queue script. PASS.
- III Reproducibility: no new RNG draw; 021 loop bitwise (frozen-copy test); head-on-z run
  repeats and resumes equal; data identity checked by content hash + baseline anchor. PASS.
- IV Test-first: B1–B3 red first. PASS.
- V Honest evaluation: thresholds, comparison and expectation (GOAL-MET unlikely, research R4)
  fixed before the run; head scored on μ as V1; selection unchanged (val pixel MSE); test scored
  once. PASS.
- VI Simplicity: one key, one changed line in the loop, three optional report flags. PASS.

## Files

- B1: `src/strike_a_pose/train/config.py`, `src/strike_a_pose/train/objective.py`,
  `src/strike_a_pose/train/trainer.py`, `tests/test_train_head_on_z.py` (new),
  `tests/test_train_variants.py` (one dict literal gains `"pose_input": "mu"`),
  `tests/test_train_config.py` (one parametrize entry).
- B2: `src/strike_a_pose/eval/generative.py`, `scripts/generative.py`,
  `tests/test_generative.py` (new tests appended; existing tests unchanged).
- B3: `tests/test_headz022_files.py` (new).
- Lead (committed with this design): `configs/smpl_proc_v3/ae_l128_vae_beta0.1_pose_l0.03_headz.yaml`,
  `configs/smpl_proc_v3/sample_l128_vae_beta0.1_pose_l0.03_headz.yaml`,
  `configs/smpl_proc_v3/roundtrip_l128_vae_beta0.1_pose_l0.03_headz.yaml`,
  `docs/campaign-scripts/headz022_queue.sh`, roadmap bullet. Implementer only validates (B3).

Tests that enumerate files (checked 2026-12-02): `tests/test_train_config.py::
test_shipped_configs_load` (explicit list; add the V3 file, B1 T012);
`tests/test_latent_capacity.py::test_shipped_l128_configs` (explicit list; not extended, B3
covers V3); `tests/test_capsule.py` globs only `configs/capsule_proc_*/*.yaml` (unaffected). No
test enumerates `docs/campaign-scripts/` or sample / round-trip configs by glob.

## Reference records (all verified to exist and load with `load_gen_entry` / `mean_mse`, 2026-12-02)

`R=docs/results/021-generative-pose-vae`, `L=docs/results/019-latent-capacity`,
`C=docs/results/smpl-campaign-015`:

- V1 train `$R/ae-l128-vae-beta0.1-pose-l0.03-smpl_proc_v3-20261103T023050Z`, sample
  `$R/sample-l128-vae-beta0.1-pose-l0.03-smpl_proc_v3-20261103T150937Z`, round trip
  `$R/roundtrip-l128-vae-beta0.1-pose-l0.03-smpl_proc_v3-20261103T151454Z`.
- V2 train `$R/ae-l128-vae-beta0.1-smpl_proc_v3-20261103T094030Z`, sample
  `$R/sample-l128-vae-beta0.1-smpl_proc_v3-20261103T151220Z`, round trip
  `$R/roundtrip-l128-vae-beta0.1-smpl_proc_v3-20261103T152053Z`.
- L2 seeds `$L/ae-l128-pose-l0.03-smpl_proc_v3-20261028T101221Z`,
  `$L/ae-l128-pose-l0.03-seed1-smpl_proc_v3-20261029T055258Z`.
- R0-v3 seeds `$C/ae-smpl_proc_v3-20261023T004930Z`, `$C/ae-seed1-smpl_proc_v3-20261023T065844Z`,
  `$C/ae-seed2-smpl_proc_v3-20261024T041446Z`.
- R2b-v3 train `$C/ae-vae-beta0.1-smpl_proc_v3-20261024T065708Z`, sample
  `$C/sample-vae-beta0.1-smpl_proc_v3-20261024T143458Z`, round trip
  `$R/roundtrip-vae-beta0.1-smpl_proc_v3-20261103T152627Z`.
- Anchor `$C/baselines-smpl_proc_v3-20261023T004719Z/metrics.json` (`splits` block) and its
  `run_info.json` (`dataset.checksums_sha256` df56a642…).

Check: the 021 report command with these paths in place of `runs/…` prints
`$R/generative.md` and writes `$R/verdict.json` byte for byte (run 2026-12-02). No fallback
constants are needed; if a copy goes missing, the fallback is the numbers of `$R/verdict.json`
`entries` and research R4 (L2 mean val 0.001675765, test 0.001653395).

## Conflict section

`specs/roadmap.md` may be edited elsewhere: 022 only appends one bullet; on rebase keep both.
022 never edits README.md or HANDOFF. If another branch changed `train_epoch`, re-apply the
data-model.md two-line change and re-run T010.

## Campaign

Prerequisites: B1–B3 merged green; the background regeneration finished (`"complete": true`);
C001 anchor passed; no other queue holds `data/smpl_queue.lock`.

    cp docs/campaign-scripts/headz022_queue.sh data/headz022_queue.sh && chmod +x data/headz022_queue.sh
    cp docs/campaign-scripts/watchdog.sh data/watchdog.sh && chmod +x data/watchdog.sh
    LOG=data/headz022_queue.log QUEUE=data/headz022_queue.sh data/watchdog.sh

Order: preflight → V3 train (≈ 6.4 h) → probe (≈ 0.6 h) → sample (≈ 3 min) → round trip
(≈ 6 min) → `QUEUE_DONE`. After its done line the lead copies the V3 records to
`docs/results/022-head-on-z/` (train: `config.yaml history.csv metrics.json recon_val.png
run_info.json`; probe: `config.yaml metrics.json run_info.json skeleton_val.png
yaw_confusion_val.png`; sample: `config.yaml run_info.json samples.json samples.png`; round
trip: `config.yaml round_trip.png round_trip_iou.png round_trip_per_image.json run_info.json
samples.json`), then runs, from the copies (`D=docs/results/022-head-on-z`):

    uv run --locked python scripts/generative.py report \
      --v1 $D/<V3 train> $D/<V3 sample> $D/<V3 round trip> \
      --v2 $R/ae-l128-vae-beta0.1-smpl_proc_v3-20261103T094030Z \
           $R/sample-l128-vae-beta0.1-smpl_proc_v3-20261103T151220Z \
           $R/roundtrip-l128-vae-beta0.1-smpl_proc_v3-20261103T152053Z \
      --names V3 V2 \
      --l2 $L/ae-l128-pose-l0.03-smpl_proc_v3-20261028T101221Z \
      --l2 $L/ae-l128-pose-l0.03-seed1-smpl_proc_v3-20261029T055258Z \
      --r0 $C/ae-smpl_proc_v3-20261023T004930Z --r0 $C/ae-seed1-smpl_proc_v3-20261023T065844Z \
      --r0 $C/ae-seed2-smpl_proc_v3-20261024T041446Z \
      --extra V1 $R/ae-l128-vae-beta0.1-pose-l0.03-smpl_proc_v3-20261103T023050Z \
           $R/sample-l128-vae-beta0.1-pose-l0.03-smpl_proc_v3-20261103T150937Z \
           $R/roundtrip-l128-vae-beta0.1-pose-l0.03-smpl_proc_v3-20261103T151454Z \
      --extra R2b-v3 $C/ae-vae-beta0.1-smpl_proc_v3-20261024T065708Z \
           $C/sample-vae-beta0.1-smpl_proc_v3-20261024T143458Z \
           $R/roundtrip-vae-beta0.1-smpl_proc_v3-20261103T152627Z \
      --versus V1 --tried "head on z" --split both --json $D/verdict.json | tee $D/generative.md

and writes `docs/results/022-head-on-z/README.md` (verdict line, table, V3 vs V1 / V2, the
diagnostic of research R6) plus the roadmap bullet.

## Complexity Tracking

None.
