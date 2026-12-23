# Usage: every command and option

Moved out of the README on 2026-12-23, unchanged except for link paths. `K48v5` is the final model; see the
[README](../README.md).

Generating a dataset needs the licensed SMPL body model (never downloaded or
committed; see [`docs/data-assets.md`](data-assets.md)). Validating does not.

```bash
# render 2000 procedural poses x 8 cameras into data/generated/smpl_proc_v1
uv run strike-a-pose-data generate --config configs/default.yaml --seed 0

# check a dataset directory against the layout contract (exit 0 = OK)
uv run strike-a-pose-data validate data/generated/smpl_proc_v1
uv run strike-a-pose-data validate tests/fixtures/smpl_fixture   # committed 16-sample fixture
```

Realism options (slice [010](../specs/010-dataset-realism/spec.md); each off by default and then
left out of the manifest, so `smpl_proc_v1` is expected to regenerate byte for byte, verified by
F1):
`ranges_version: armsdown-v1` lowers the arms (∓65° at the shoulders after sparsification,
shoulder z narrowed to ±20° and collar z to ±10°; every other angle drawn as with the default
table), `body_shape: {std, clip}`
gives each pose random SMPL betas N(0, std²) clipped at ±clip (shared by its 8 views), and
`camera_jitter` renders each sample from a camera near its ring camera (height ±0.3 m,
0–0.5 m farther, aimed at the ring's look-at point and tilted 0–5° down), kept only if every
mesh vertex projects 2 px inside the image, else the ring camera; labels record the deltas in
`camera.jitter`, while `camera_name` / `yaw_deg` stay the ring camera's. More poses is
`num_poses`. The committed configs `configs/smpl_proc_v2a` … `v2d` are independent
single-change datasets, each `smpl_proc_v1` plus one option and each compared with
`smpl_proc_v1` (slice [014](../specs/014-realism-ablations/spec.md); v2a arms-down, v2b shape, v2c
jitter, v2d 4,000 poses); each directory holds the `generate`, `baselines`, `ae` and `probe`
configs. v2a changes pose variety too (the narrowed shoulder and collar ranges), so its effect
is not the arms' position alone. The runs (needs SMPL; after F1 and the `smpl_proc_v1`
re-baseline) are steps of the campaign procedure in [`docs/HANDOFF.md`](HANDOFF.md);
dataset-specific checks in [`specs/010-dataset-realism/tasks.md`](../specs/010-dataset-realism/tasks.md).
For 4,000 poses the 003 image PCA would need an estimated 25–30 GB (≥ 32 GB machine), so
`smpl_proc_v2d` runs its baselines with `image_pca_ks: []` (mean image and pose baselines only)
and its AE with `context_pca_k: null`.

Limb–torso intersection count (slice 014): poses a generation config's procedural poses with
the body model and reports the share of poses with an arm vertex (dominant skinning weight on
joints 16–23) inside the torso (joints 0 / 3 / 6 / 9, per-segment elliptic cylinders, 1 cm
margin); exit 1 above `--threshold` (default 5 %), 2 for an invalid check, 3 without the model.

```bash
uv run --locked python scripts/intersection_check.py \
    --config configs/smpl_proc_v2a/generate.yaml --seed 0     # [--num-poses N] [--json]
```

Freeze a train/val/test split once per dataset (whole poses, all 8 camera views
together; refuses to overwrite) and commit the file under `splits/`. `val` is for
tuning; `test` is never tuned on.

```bash
uv run strike-a-pose-data split data/generated/smpl_proc_v1 --seed 0 \
    --out splits/smpl_proc_v1.json      # default fractions 0.8 0.1 0.1; split_version 2
```

A split file records the SHA-256 of the dataset's manifest *content*: `manifest.json`
without its generating `code` commit (spec
[007](../specs/007-split-content-hash/spec.md)). The loader refuses a dataset with other
content (config, seed, labels, …) and accepts the same dataset regenerated at another
commit with a `SplitCommitWarning` naming both commits; the split keeps the generating
commit for information (`manifest_code`; rewriting the split with `--overwrite`
refreshes it). The 004 `--resume` check and the 006 latent cache still key on the raw
manifest bytes (the manifest does not hash the images), so a regenerated dataset does
not resume an older run or reuse its cached latents.

The committed `splits/smpl_proc_v1.json` (1600 / 200 / 200 poses) is a `split_version` 2
file (migrated 2026-10-22, follow-up F1; same pose lists as the original). It fits
`smpl_proc_v1` generated with `configs/default.yaml`, seed 0, from the current SMPL file
(≈ 5 min on 4 CPU cores, 16,000 samples). That dataset reproduces every published 003
baseline number to ≤ 1e-5 but not the original manifest bytes (labels differ at the 1e-6
level after the SMPL file was re-converted; see `docs/HANDOFF.md`, "F1 outcome").

Load samples in PyTorch (sample dict, units and normalization:
[`specs/002-data-pipeline/contracts/sample-contract.md`](../specs/002-data-pipeline/contracts/sample-contract.md)):

```python
from torch.utils.data import DataLoader
from strike_a_pose.data import PoseImageDataset

ds = PoseImageDataset(
    "tests/fixtures/smpl_fixture", split="train", split_file="splits/smpl_fixture.json"
)
batch = next(iter(DataLoader(ds, batch_size=4)))
batch["image"].shape  # [4, 1, 256, 192], float32 in [0, 1]
```

Score trivial baselines (mean image, PCA images; mean pose, PCA joints) fitted on
`train` only, on `val` and `test`. Each run writes a directory under `runs/`
(git-ignored) with the resolved config, `run_info.json` (git commit, seed,
environment, dataset + split hashes), `metrics.json` and a reconstruction figure
(contract: [`specs/003-baselines-and-metrics/contracts/eval-run.md`](../specs/003-baselines-and-metrics/contracts/eval-run.md)):

```bash
uv run strike-a-pose-eval baseline --config configs/baselines.yaml           # full dataset
uv run strike-a-pose-eval baseline --config configs/baselines_fixture.yaml   # 16-sample fixture
```

Besides the whole-image MSE, PSNR and silhouette IoU, every image model (here the mean
image and each PCA k; in a training run also the autoencoder) is scored by its MSE in
three regions built from the true 2D keypoints (spec
[009](../specs/009-region-metrics/spec.md)): `hands` (21-px squares on both hand joints),
`feet` (17-px squares on both ankle and both foot joints) and `head` (a 29-px square on
the head joint; SMPL-24 has no face joint). A region is the union of its visible joints'
squares, clipped to the image, and every pixel in it counts, body and background; joints
outside the image are dropped, and `samples` counts the images whose region is
non-empty. Each region holds its own mix of body and background pixels, so compare
models within a region, not regions with each other or with the whole-image MSE
(`metrics.json`: `regions` in every image entry, the definitions at the top level).

The metric functions (`image_mse`, `psnr`, `silhouette_iou`, `mpjpe`,
`keypoint_error_2d`, and the region helpers `region_mask` and `masked_mse`) live in
`strike_a_pose.eval` and accept NumPy arrays or torch tensors. Baseline numbers for
`smpl_proc_v1` are under [Results](#results).

Train the convolutional autoencoder (latent 64) from a config: it fits on `train`,
logs train/val loss per epoch to `history.csv`, checkpoints after every epoch, then
scores the selected weights next to the mean image and PCA k=64 (refit on train in the
same run) on `val` and `test`, whole-image and per region (hands, feet, head, as for the
baselines), and writes a reconstruction figure with them. Which
weights are scored is set by `select_weights` (spec
[008](../specs/008-best-val-selection/spec.md)): `best_val` (default) scores the epoch with
the lowest val loss, kept as `best.pt`, and falls back to the final weights when val is
empty (as in the fixture) or never finite; `final` scores the last epoch. Training is
the same either way; `metrics.json` names the scored weights in `selection`
(contract: [`specs/004-autoencoder-mvp/contracts/train-run.md`](../specs/004-autoencoder-mvp/contracts/train-run.md)):

```bash
uv run strike-a-pose-train --config configs/ae.yaml           # full dataset (~85 min, 4 vCPU)
uv run strike-a-pose-train --config configs/ae_fixture.yaml   # 16-sample fixture smoke (seconds)
uv run strike-a-pose-train --resume runs/<run-dir>            # continue an interrupted run
```

`--resume` restores model, optimizer, lr schedule, RNG states and history from the
last end-of-epoch `checkpoint.pt`; the finished run equals an uninterrupted one on
the same machine and thread count. Long runs can be killed (e.g. a container
restart): launch them detached and resume the same run dir rather than starting
over:

```bash
mkdir -p runs
setsid nohup uv run --locked strike-a-pose-train --config configs/ae.yaml \
    > runs/ae.log 2>&1 < /dev/null &        # prints the run dir + resume command
tail -3 runs/ae.log                          # progress, one line per epoch
setsid nohup uv run --locked strike-a-pose-train --resume runs/<run-dir> \
    > runs/ae-resume.log 2>&1 < /dev/null &  # after a kill (no metrics.json yet)
```

Each process holds `RUN_DIR/lock` while it runs (slice 012): a second `--resume` (or a
start) on a run dir whose process is alive exits 2 (`strike-a-pose-train` or
`python -m strike_a_pose.train.cli`); a lock left by a killed process is replaced.

Run guards (slice [012](../specs/012-run-guards/spec.md); off by default, so every existing
config trains as before): `early_stop: {patience, min_epochs, min_delta}` ends a run after
`patience` epochs without a val loss below the last improvement by more than `min_delta`
(from epoch `min_epochs` on); the lr schedule stays planned for all `epochs` and the scored
weights stay the best-val epoch's, so a stopped run is a prefix of the full one
(`metrics.json` `training.stopped_early`). `abort_on_divergence: true` ends a run whose train
loss is non-finite or, after epoch 3, above `divergence_ratio` (10) × epoch 1's, or whose val
loss is non-finite 3 epochs in a row: it writes `aborted.json` instead of `metrics.json` and
exits 5, and `--resume` refuses it (exit 5). The campaign configs (`configs/ae.yaml`,
`ae_mask`, `ae_vae`, `ae_reg`, `ae_seed1`, `ae_vae_beta0.1`, `ae_vae_beta0.001`) set
`patience: 10, min_epochs: 20` and the divergence guard; the fixture config sets neither.
Check a run (read-only; also for the campaign's check-ins):

```bash
uv run --locked python scripts/run_status.py runs/<run-dir>          # add --json for scripts
```

It prints epochs done / planned, epoch times, minutes since the last write, best and current val
loss, the guards' state, `train_kl` for a VAE, the lock, and a state (`running`, `stalled`,
`looks dead`, `not running`, `finished`, `stopped early`, `aborted`). The campaign (F1 → R0 →
R0b → realism datasets v2a–v2d → R1–R3, with decision rules and a re-armable check-in) is the
"Campaign procedure" in [`docs/HANDOFF.md`](HANDOFF.md).

Runs that have a non-empty val split keep `best.pt` (weights at the lowest val loss,
epoch logged as `best_val_epoch`) next to `checkpoint.pt` (the resume state of the last
epoch); under `select_weights: best_val` it is the scored file. A resume rewrites
`best.pt` from the checkpoint after a kill between the two writes and refuses (exit 2)
when the selected epoch's weights are lost; run directories started before slice 008
resume with `final`, the rule they were started under.

Training variants (slice [011](../specs/011-training-variants/spec.md)): each key is off by
default, which is today's run bit for bit, and `configs/ae.yaml` lists them at their
defaults. `mask_weight` α (body pixels, the non-zero pixels of the render, weigh 1 + α),
`variational` + `beta` (a VAE: `logvar` head, sampled latent in training, `beta·KL/(H·W)`;
`encode` and every evaluation use the mean), `weight_decay` (AdamW), `shift_px` (per-sample
integer shifts of the train images) and `dropout` (on the latent, training only). Val loss,
`best.pt` selection and every metric stay the plain MSE of the deterministic reconstruction,
so a variant compares with the plain run; `history.csv` adds `train_recon` and `train_kl`;
run directories started before slice 011 resume with the defaults.

```bash
uv run strike-a-pose-train --config configs/ae_mask.yaml   # R1: mask_weight 4
uv run strike-a-pose-train --config configs/ae_vae.yaml    # R2: VAE, beta 0.01 (012)
uv run strike-a-pose-train --config configs/ae_reg.yaml    # R3: weight decay + shifts + dropout
```

Each takes ~1.5 h on 4 vCPU (run it detached and resumable as above). The runs, their order,
the VAE follow-ups (`ae_vae_beta0.001.yaml` after a KL collapse, `ae_vae_beta0.1.yaml` after a
healthy run) and the promotion rules are in the campaign procedure
([`docs/HANDOFF.md`](HANDOFF.md)); 011's own procedure is in
[`specs/011-training-variants/spec.md`](../specs/011-training-variants/spec.md).

Probe what the frozen encoder of a trained AE knows (spec 006): every image is encoded
once (latents cached under `runs/probe-cache/`, keyed by checkpoint, manifest and split
hashes), then closed-form ridge and small MLP probes are fit on train latents to
predict root-relative 3D joints (world and camera frame), the camera (8 ring yaws) and
the SMPL pose; one hyper-parameter per probe is chosen on val, test is scored once.
Mean-pose / majority / pose-PCA baselines and an untrained-encoder control sit next to
them in `metrics.json` (contract:
[`specs/006-latent-probe/contracts/probe-run.md`](../specs/006-latent-probe/contracts/probe-run.md)):

```bash
uv run strike-a-pose-eval probe --config configs/probe.yaml \
    --checkpoint runs/<ae-run>/best.pt                             # full dataset (~7 min, 4 vCPU)
uv run strike-a-pose-eval probe --config configs/probe_fixture.yaml \
    --checkpoint runs/<ae-fixture-run>/checkpoint.pt               # fixture smoke (seconds)
```

Probe the scored weights of the train run, the file its `metrics.json` names in
`selection.checkpoint`: `best.pt` for a full run, `checkpoint.pt` for the fixture
(empty val). `configs/probe.yaml` names a placeholder run directory until the next full
AE run exists; set it to that run's `best.pt` or pass `--checkpoint`.

Exit codes and the on-disk layout are specified in
[`specs/001-dataset-generation/contracts/dataset-layout.md`](../specs/001-dataset-generation/contracts/dataset-layout.md).

## Development checks

CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)) runs these on
Python 3.11 and 3.13 for every push and pull request; run the same locally:

```bash
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
uv run --locked strike-a-pose-data validate tests/fixtures/smpl_fixture
uv run --locked strike-a-pose-eval baseline --config configs/baselines_fixture.yaml --run-root /tmp/runs
uv run --locked strike-a-pose-train --config configs/ae_fixture.yaml --run-root /tmp/runs
uv run --locked strike-a-pose-eval probe --config configs/probe_fixture.yaml --run-root /tmp/runs \
    --checkpoint "$(ls -d /tmp/runs/ae-fixture-* | tail -1)/checkpoint.pt"
```

No SMPL/AMASS files are needed: tests use synthetic SMPL-format assets and the
committed fixture.

Work follows spec-kit (specify, clarify, plan, tasks, analyze, implement);
per-slice docs live in [`specs/`](../specs/), project rules in
[`.specify/memory/constitution.md`](../.specify/memory/constitution.md).
