# Feature Specification: Head on z

**Feature Branch**: `022-head-on-z` (slice `022-head-on-z`, stacked on `021-generative-pose-vae`)
**Created**: 2026-12-02
**Status**: Approved at operator scope 2026-12-02 (operator: "do the next phase"; the phase is
021's pre-fixed next step "head on z", then "beta 0.03"). Design decisions D1–D8 by the lead
2026-12-02 (below); the operator may overrule.
**Input**: 021 verdict PARTIAL, failing axis valid: V1 (128-d VAE β 0.1 + pose head λ 0.03 on
μ) 41.6 % of N(0,I) samples valid (bar 56 %); V2 (no head) 46.0 %; 64-d R2b-v3 59.0 %. Goal
line unchanged (spec 021): one latent ≤ 128 numbers, head ≤ 80 mm, MSE ≤ L2 + 5 %, prior valid
≥ 56 %, round-trip margin ≥ 13 points.

Settled context (committed records only: this is a fresh container, `runs/` is empty, every
earlier checkpoint is gone; references are the copies under `docs/results/`, plan.md lists the
paths, all verified 2026-12-02):

- V1 `ae-l128-vae-beta0.1-pose-l0.03-smpl_proc_v3-20261103T023050Z`: head 66.8 / 64.8 mm, MSE
  val 0.00171248 / test 0.00169166, prior valid 0.416016 (426 / 1024), round trip 0.376953 vs
  control 0.225586 (15.1 points); train_kl last epoch 237.5 nats, train_pose 0.0257.
- V2 `ae-l128-vae-beta0.1-smpl_proc_v3-20261103T094030Z`: MSE 0.00116767 / 0.00115654, prior
  valid 0.459961 (471 / 1024), margin 26.5 points; train_kl 227.9 nats.
- R2b-v3 (64-d VAE β 0.1): prior valid 0.589844, margin 24.9 points.
- L2 two-seed MSE mean val 0.001675765, test 0.001653395 (pixel bar ×1.05: 0.00175955 /
  0.00173606).
- Dataset smpl_proc_v3 is being regenerated from seed 0 (`data/`, background); the split file
  pins `manifest_content_sha256` d3cc3594061d300552d9050f250bbd1c3bdbe5fc113033160d42d0c4a27b88f7
  and `PoseImageDataset` refuses a dataset whose content hash differs (`data/split.py::
  check_split_for`).
- Code today: `train_epoch` feeds the head `mu` (spec 021 FR-002); evaluation
  (`pose_head_scores`, the probe) encodes with `model.encode` = μ.

## Clarifications

### Session 2026-12-02 (lead design decisions D1–D8; operator may overrule)

- Q1 What "head on z" means: **the head reads the same reparameterized `z` the decoder gets**
  (after bottleneck dropout when that is on; V3 has dropout 0), no extra RNG draw; gradients of
  the pose term flow into μ and logvar. New train key `pose_input: "mu" | "z"`, default `"mu"`
  (D1).
- Q2 Validity of the key: `"z"` requires `variational: true` and `pose_weight > 0`, else
  `ConfigError` (a plain AE's z is μ; without a head the key means nothing) (D1).
- Q3 Records: `metrics.json.training.objective` is `{"weight_decay", **asdict(Objective)}`, i.e.
  it already lists every objective field (spec 020 added `gradient_weight` to every new run the
  same way). **Ruling: follow the existing pattern** — `pose_input` is an `Objective` field, so
  every new run records it (`"mu"` by default); the `pose_head` block gains `"pose_input"` next
  to `pose_weight` for every run with a head. Old records on disk are untouched; new default
  records gain exactly one key per block (D1, see research R3).
- Q4 Evaluation unchanged: `pose_head_scores` and the probe read μ, so V3's head number is
  comparable with V1's (D2).
- Q5 One run, seed 0: V3 = V1's config with `pose_input: z`; its sample run (n 1024, seed 0,
  **no reference_checkpoint**: L1 is gone, the key is optional and the `vae_prior` set does not
  depend on it, research R5), its probe and round trip (D3).
- Q6 Verdict, fixed before the run, same four bars as 021 applied to V3, both splits:
  head ≤ 80 mm; MSE ≤ L2 two-seed mean × 1.05; prior valid ≥ 0.56; round-trip margin ≥ 13
  points → GOAL-MET / PARTIAL / INCOMPLETE (D5).
- Q7 Pre-registered comparison V3 vs V1 on prior valid, two-proportion, 2 sd (`compare_prior`):
  HELPS / NO-DIFFERENCE / HURTS. At V1's 426 / 1024 this is: HELPS iff V3 ≥ 471 / 1024
  (0.459961, exactly V2's count), HURTS iff V3 ≤ 381 / 1024 (0.372070). V3 vs V2 is reported
  too (the report's standard line): HELPS iff ≥ 517 / 1024, HURTS iff ≤ 426 / 1024 (D5,
  research R4).
- Q8 Next step after this slice: per failing axis the first untried candidate — valid / margin:
  "head on z", then "capacity or beta (operator)"; pose / pixel: "beta 0.03". With
  `--tried "head on z"` and valid failing the report says `capacity or beta (operator)`
  (D6).
- Q9 Report: `scripts/generative.py report` gains `--names`, `--versus`, `--tried`;
  `GENERATIVE_VERSION` 2. **Ruling: the version bump is conditional** — a report without the
  new flags prints and writes byte-identical 021 output (JSON `"generative_version": 1`); a
  report with any new flag writes 2 and the new keys (D6). Verified 2026-12-02: the 021
  command run on the `docs/results/` copies reproduces `generative.md` and `verdict.json`
  byte for byte today; that becomes a test.
- Q10 Environment anchor before the run: `strike-a-pose-eval baseline --config
  configs/smpl_proc_v3/baselines.yaml` on the regenerated data must reproduce the committed
  `splits` block of `docs/results/smpl-campaign-015/baselines-smpl_proc_v3-20261023T004719Z/
  metrics.json` exactly (6 significant digits as written); mismatch → stop (D8).

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Train the pose head on z (Priority: P1)

The researcher sets `pose_input: z` on a VAE with a pose head; the run trains with
recon + β·KL/(H·W) + λ·pose(head(z)), records `pose_input: "z"`, and scores the head on μ.

**Independent Test**: fixture runs; every 021 combination (VAE + head on μ included) bitwise
equals a frozen copy of today's loop; the head-on-z run's head input is the decoder's z; pose
gradients reach `model.logvar`; repeats and resumes equal.

**Acceptance Scenarios**:

1. **Given** any shipped config (no `pose_input` key), **When** it trains, **Then** losses and
   weights are bitwise today's; records gain only `pose_input: "mu"`.
2. **Given** a fixture config with `variational, beta 0.1, pose_weight 0.03, pose_input z`,
   **Then** `train_loss == train_recon + 0.1·train_kl/(H·W) + 0.03·train_pose` per row
   (1e-6 rel), `metrics.json.training.objective.pose_input == "z"`,
   `metrics.json.pose_head.pose_input == "z"`, val head score finite.

### User Story 2 - Report with names, versus and tried steps (Priority: P1)

`scripts/generative.py report --names V3 V2 --extra V1 … --versus V1 --tried "head on z"`
prints the 021 tables with V3 / V2 labels, `V2 vs V3 prior: …`, `V3 vs V1 prior: …` and a
verdict whose next step skips tried steps.

### User Story 3 - Campaign queue (Priority: P2)

`docs/campaign-scripts/headz022_queue.sh`: preflight (data complete, manifest content hash =
split pin, anchor passed, code present, SMPL file) → train V3 → probe → sample → round trip →
`QUEUE_DONE`; idempotent, resumable, shared lock, OOM guard.

### Edge Cases

- V3 aborted or an artifact missing → verdict `INCOMPLETE` naming the axis.
- `--versus NAME` not an `--extra` name, or two entries with one name → exit 2, nothing on
  stdout.
- `--tried` with an unknown step → argparse error, exit 2.
- Every candidate of a failing axis tried → that axis contributes `operator decision`.
- Resume of a pre-022 run dir: `pose_input` absent → legacy value `"mu"`.
- Regenerated manifest content ≠ pin, or anchor not passed → queue `QUEUE_INCOMPLETE`, no
  compute.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001** `train/config.py`: field `pose_input: str = "mu"`, `POSE_INPUTS = ("mu", "z")`,
  `LEGACY_VALUES["pose_input"] = "mu"`, string check, three refusals (data-model.md).
  `train/objective.py`: `Objective.pose_input: str = "mu"`, carried by `from_config`.
- **FR-002** `train/trainer.py::train_epoch`: the head reads `z` (the decoder's input) when
  `obj.pose_input == "z"`, else `mu` exactly as today; no other change to the loop. Docstring
  cites spec 022 FR-002.
- **FR-003** Defaults and every 021 combination bitwise unchanged (frozen-loop test with
  `torch.equal`, as 021 T010).
- **FR-004** Records: `pose_input` in `training.objective` (via `asdict`) and in the
  `pose_head` block (Q3). No history column, no `METRICS_VERSION` / `TRAIN_VERSION` bump.
- **FR-005** Config `configs/smpl_proc_v3/ae_l128_vae_beta0.1_pose_l0.03_headz.yaml` (V3):
  V1's file with `run_name: ae-l128-vae-beta0.1-pose-l0.03-headz-smpl_proc_v3` and
  `pose_input: z`; nothing else differs.
- **FR-006** `sample_l128_vae_beta0.1_pose_l0.03_headz.yaml` (n 1024, seed 0, no
  `reference_checkpoint`), `roundtrip_l128_vae_beta0.1_pose_l0.03_headz.yaml` (placeholders
  overridden by the queue); probe uses the existing `configs/smpl_proc_v3/probe.yaml`.
- **FR-007** `eval/generative.py` + `scripts/generative.py` (data-model.md): `--names`,
  `--versus`, `--tried`, `GENERATIVE_VERSION` 2 (conditional, Q9), next-step candidates (Q8).
  021 invocation byte-identical (stdout and JSON).
- **FR-008** Queue `docs/campaign-scripts/headz022_queue.sh` (lead, committed with the design).
- **FR-009** Environment anchor (tasks C001) before the queue; marker
  `data/headz022_anchor.ok` read by the queue preflight.
- **FR-010** Docs: roadmap bullet (lead); results README after the campaign.

### Key Entities

`pose_input`, `Objective.pose_input`, next-step candidates, versus comparisons
(data-model.md).

## Success Criteria *(mandatory)*

- **SC-001** Full suite green; 021 combinations bitwise unchanged; 021 report reproduced byte
  for byte from `docs/results/`.
- **SC-002** Campaign ≈ 7.1 h (≤ 9 h), peak RSS < 12 GB.
- **SC-003** Verdict line for V3 on both splits under the 021 thresholds, the V3-vs-V1 and
  V3-vs-V2 prior comparisons, and the next step with "head on z" marked tried.
