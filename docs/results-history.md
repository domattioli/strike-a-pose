# Results of the earlier slices

Moved out of the README on 2026-12-23, unchanged except for link paths. It covers slices 001 to 021. For later
slices see the [results ledger](reference/results-ledger.md).

## State at slice 020

**Goal** (operator-approved 2026-11-03): Encode, reconstruct and generate: one latent ≤ 128 numbers whose pose head/probe is ≤ 80 mm MPJPE, whose reconstructions are within +5 % MSE of the 64-d plain-AE seed mean, and whose N(0,I) samples are valid bodies ≥ 59 % of the time.

Latent cap 128 through slice 021; 256 only by its own slice with a pre-fixed rule.

**Goal status:** pose met (L2); reconstruction +5.7 % (just misses +5 %); generation not yet combined with pose (slice 021).

Best models so far, all on `smpl_proc_v3` (val / test; seeds = three plain 64-d AEs):

| Model | Run | Result | Results |
|---|---|---|---|
| L1 128-d plain AE | `ae-l128-smpl_proc_v3-20261028T022732Z` | MSE 0.00112 (−29 %), IoU 0.930; probe 120.5 / 117.3 mm | [`docs/results/019-latent-capacity/`](results/019-latent-capacity/) |
| L2 128-d + pose head λ 0.03 | `ae-l128-pose-l0.03-smpl_proc_v3-20261028T101221Z` (second seed `…seed1-…20261029T055258Z`) | pose head 67.0 / 64.7 mm (second seed 66.8 / 65.0); MSE +5.7 %; IoU 0.896 | [`docs/results/019-latent-capacity/`](results/019-latent-capacity/) |
| R2b-v3 64-d VAE β 0.1 | `ae-vae-beta0.1-smpl_proc_v3-20261024T065708Z` | 59 % valid prior samples; MSE +1.7 %; probe 137.3 / 133.0 mm | [`docs/results/smpl-campaign-015/`](results/smpl-campaign-015/) |
| F2 64-d pose head + gradient loss | `ae-pose-l0.03-grad-smpl_proc_v3-20261028T234943Z` | bF1 0.850 (SHARPER); pose head 68.7 / 67.1 mm | [`docs/results/020-sharp-reconstructions/`](results/020-sharp-reconstructions/) |

Slices 001–020 (roadmap: [`specs/roadmap.md`](../specs/roadmap.md); older numbers under [Results](#results)):

| Slice | What | State | Spec | Results |
|---|---|---|---|---|
| 001 `dataset-generation` | Synthetic SMPL renders + labels + manifest (`strike-a-pose-data`) | implemented | [spec](../specs/001-dataset-generation/) | none |
| 002 `data-pipeline` | Dataset loader, transforms, frozen split (`strike_a_pose.data`) | implemented | [spec](../specs/002-data-pipeline/) | none |
| 003 `baselines-and-metrics` | Metrics, mean / PCA baselines, eval CLI (`strike_a_pose.eval`) | implemented | [spec](../specs/003-baselines-and-metrics/) | [`docs/results/003-baselines-smpl_proc_v1/`](results/003-baselines-smpl_proc_v1/) |
| 004 `autoencoder-mvp` | Config-driven AE train/eval (`strike_a_pose.models`, `strike_a_pose.train`), CI smoke train | implemented | [spec](../specs/004-autoencoder-mvp/) | [`docs/results/004-ae-smpl_proc_v1/`](results/004-ae-smpl_proc_v1/) |
| 005 `repo-foundation` | CI, README, packaging metadata | implemented | [spec](../specs/005-repo-foundation/) | none |
| 006 `latent-probe` | Linear + MLP probes on the frozen AE latent: 3D joints, camera yaw, SMPL pose (`strike-a-pose-eval probe`) | implemented (post-MVP; surrogate-approved, operator signed off 2026-10-21) | [spec](../specs/006-latent-probe/) | [`docs/results/006-probe-smpl_proc_v1/`](results/006-probe-smpl_proc_v1/) |
| 007 `split-content-hash` | Split files pin the manifest content, not the generating commit (`split_version` 2) | implemented, operator signed off 2026-10-28 | [spec](../specs/007-split-content-hash/) | [`docs/results/007-f1-baselines-smpl_proc_v1/`](results/007-f1-baselines-smpl_proc_v1/) |
| 008 `best-val-selection` | Runs score the lowest-val-loss weights (`best.pt`) by default | implemented, operator signed off 2026-10-28 | [spec](../specs/008-best-val-selection/) | none |
| 009 `region-metrics` | Image models also report MSE in hands / feet / head regions | implemented, operator signed off 2026-10-28 | [spec](../specs/009-region-metrics/) | none |
| 010 `dataset-realism` | Opt-in generator options: arms-down table, random body shape, camera jitter | implemented, operator signed off 2026-10-28 | [spec](../specs/010-dataset-realism/) | none |
| 011 `training-variants` | Config-selectable variants: weight decay, shifts, latent dropout, mask-weighted MSE, VAE | implemented, operator signed off 2026-10-28 | [spec](../specs/011-training-variants/) | [`docs/results/smpl-campaign/`](results/smpl-campaign/) |
| 012 `run-guards` | Early stop, divergence abort, run-dir lock, campaign procedure and configs | implemented, operator signed off 2026-10-28 | [spec](../specs/012-run-guards/) | [`docs/results/smpl-campaign/`](results/smpl-campaign/) |
| 013 `capsule-body` | Interim license-free capsule body and twin configs | implemented, operator signed off 2026-10-28 | [spec](../specs/013-capsule-body/) | [`docs/results/013-capsule/`](results/013-capsule/) |
| 014 `realism-ablations` | Independent single-change datasets `smpl_proc_v2a`–`v2d`, intersection check | implemented, operator signed off 2026-10-28 | [spec](../specs/014-realism-ablations/) | [`docs/results/smpl-campaign/`](results/smpl-campaign/) |
| 015 `pose-scale-and-sampling` | 8,000-pose `smpl_proc_v3`, VAE β 0.1, N(0, I) sampling | implemented, operator signed off 2026-10-28 | [spec](../specs/015-pose-scale-and-sampling/) | [`docs/results/smpl-campaign-015/`](results/smpl-campaign-015/) |
| 016 `probe-round-trip` | Probe round trip through the VAE (encode, decode, re-probe) | implemented, operator signed off 2026-10-28 | [spec](../specs/016-probe-round-trip/) | [`docs/results/smpl-campaign-015/`](results/smpl-campaign-015/) |
| 017 `intersection-recalibration` | Recalibrated limb–torso intersection check | implemented, operator signed off 2026-10-28 | [spec](../specs/017-intersection-recalibration/) | none |
| 018 `pose-supervised-ae` | AE with a pose head on the latent (λ sweep) | implemented, operator signed off 2026-10-28 | [spec](../specs/018-pose-supervised-ae/) | [`docs/results/018-pose-supervised/`](results/018-pose-supervised/) |
| 019 `latent-capacity` | 128-d latent: plain (L1) and with pose head (L2) | implemented, operator signed off 2026-10-28 | [spec](../specs/019-latent-capacity/) | [`docs/results/019-latent-capacity/`](results/019-latent-capacity/) |
| 020 `sharp-reconstructions` | Gradient (outline) loss for sharper reconstructions | implemented, operator signed off 2026-10-28 | [spec](../specs/020-sharp-reconstructions/) | [`docs/results/020-sharp-reconstructions/`](results/020-sharp-reconstructions/) |

## Results

The published 003 / 004 / 006 runs below predate the per-region image metrics (slice
009); per-region numbers come with the next full run. The slice 011 training variants have no
runs yet: their numbers come with its experiment procedure (needs SMPL).
Infrastructure runs on the interim capsule body (slice 013) are recorded in
[`docs/results/013-capsule/`](results/013-capsule/README.md), not here.

Baselines on `smpl_proc_v1` (fit on train, 12,800 images; val / test 1,600 images
each; images in [0, 1]; MPJPE root-relative). Context for the autoencoder (004),
not a bar to beat. Source: run `runs/baselines-smpl_proc_v1-20261020T022918Z` at
commit `aded3a4`, config [`configs/baselines.yaml`](../configs/baselines.yaml); copy of
its [`metrics.json`](results/003-baselines-smpl_proc_v1/metrics.json) and
[`run_info.json`](results/003-baselines-smpl_proc_v1/run_info.json) committed.

| Baseline | val MSE | test MSE | val / test PSNR (dB) | val / test silhouette IoU |
|---|---|---|---|---|
| mean image | 0.01403 | 0.01385 | 18.65 / 18.71 | 0.416 / 0.420 |
| PCA k=64 (= AE latent size) | 0.00459 | 0.00452 | 23.73 / 23.79 | 0.644 / 0.646 |
| PCA k=128 | 0.00327 | 0.00321 | 25.19 / 25.25 | 0.701 / 0.704 |

| Baseline (3D joints) | val / test MPJPE (mm) | val / test 2D error (px) |
|---|---|---|
| mean pose | 253.4 / 250.3 | 18.35 / 18.17 |
| PCA k=8 | 94.0 / 93.6 | 6.83 / 6.78 |
| PCA k=16 | 34.2 / 34.6 | 2.50 / 2.52 |

All k values (image 8–128, pose 4–32) are in `metrics.json` and
[`specs/003-baselines-and-metrics/tasks.md`](../specs/003-baselines-and-metrics/tasks.md).

Autoencoder (004) on `smpl_proc_v1`: `ConvAutoencoder` (latent 64, 3.1 M
parameters) trained 60 epochs on train with config
[`config.yaml`](results/004-ae-smpl_proc_v1/config.yaml) (the run's resolved config;
`configs/ae.yaml` has since gained `select_weights`); final-epoch weights scored on val
and test, with the mean image and PCA k=64 refit on train in the same run (identical to
the 003 numbers above). Source: run `runs/ae-smpl_proc_v1-20261020T030038Z` at commit
`f9619c6`; per its `run_info.json` the run had five sessions: started at `f9619c6` (clean),
resumed twice at epoch 3, 19 s apart, at `570f1df` with a dirty tree, then at epochs 10 and 11
at `693b385` (clean). The training code did not change between those commits (docs-only
diffs), but two sessions ran with uncommitted changes whose content is not recorded; copies of
[`metrics.json`](results/004-ae-smpl_proc_v1/metrics.json),
[`run_info.json`](results/004-ae-smpl_proc_v1/run_info.json),
[`history.csv`](results/004-ae-smpl_proc_v1/history.csv) and the figures in
[`docs/results/004-ae-smpl_proc_v1/`](results/004-ae-smpl_proc_v1/).

| Model | val MSE | test MSE | val / test PSNR (dB) | val / test silhouette IoU |
|---|---|---|---|---|
| **autoencoder (latent 64)** | **0.00221** | **0.00219** | **27.15 / 27.13** | **0.879 / 0.881** |
| mean image | 0.01403 | 0.01385 | 18.65 / 18.71 | 0.416 / 0.420 |
| PCA k=64 | 0.00459 | 0.00452 | 23.73 / 23.79 | 0.644 / 0.646 |

Training took 84 min of compute on 4 vCPU (78 s/epoch + data loading and
evaluation). Train MSE fell 0.0352 → 0.00106; val MSE fell 0.0100 → its minimum
0.00217 at epoch 34 and ended at 0.00221: val flattens from about epoch 30 while
train keeps falling, i.e. mild overfitting
([loss curve](results/004-ae-smpl_proc_v1/loss_curve.png)). These published 004
numbers, and the 006 probe numbers below, come from the final-epoch weights of a run made
before slice 008; runs from 008 on report the best-val weights (`select_weights:
best_val`; here the val minimum was epoch 34, 1.8 % below the final val MSE, ≈ 0.08 dB).
That gain is known on val only, the split that selects the epoch, so best-val numbers of
a later run and the final-weight numbers here are compared with that caveat. In the
[val reconstructions](results/004-ae-smpl_proc_v1/recon_val.png) all six
poses shown are recognizable (body orientation, arm and leg angles), but the images are
blurred: faces and hands lose all detail (fingers vanish), feet and wrists are
soft, and crossing or touching limbs merge.

Latent probe (006) on `smpl_proc_v1`: the frozen 004 encoder (final-epoch weights,
latent 64) encodes every image once; probes are fit on the 12,800 train latents, one
hyper-parameter (ridge λ, MLP weight decay) is chosen on val, test is scored once.
The control is the same probe on an **untrained** encoder of the same architecture
(seeded random weights). Source: run `runs/probe-smpl_proc_v1-20261020T060632Z` at
commit `ae32db9` (clean; 450 s on 4 vCPU, encoding 80 s), config
[`config.yaml`](results/006-probe-smpl_proc_v1/config.yaml) (the run's resolved
config; `configs/probe.yaml` now points at the next AE run's `best.pt`); copies of
[`metrics.json`](results/006-probe-smpl_proc_v1/metrics.json),
[`run_info.json`](results/006-probe-smpl_proc_v1/run_info.json) and the figures in
[`docs/results/006-probe-smpl_proc_v1/`](results/006-probe-smpl_proc_v1/).

| Root-relative 3D joints, MPJPE mm (val / test) | world frame (as 003) | camera frame |
|---|---|---|
| **MLP probe** (64 → 256 → 256) | **172.0 / 172.8** | **161.1 / 159.6** |
| ridge (linear) probe | 214.5 / 212.5 | 234.3 / 231.8 |
| MLP probe, untrained encoder | 214.6 / 214.5 | 235.4 / 234.5 |
| ridge probe, untrained encoder | 228.4 / 226.7 | 268.3 / 266.7 |
| mean pose (fit on train) | 253.4 / 250.3 | 313.1 / 308.6 |
| *oracle:* pose PCA k=8 of the **true** joints | *94.0 / 93.6* | *143.3 / 139.8* |
| *oracle:* pose PCA k=16 of the **true** joints | *34.2 / 34.6* | *44.1 / 45.2* |

The PCA rows are not image-based: they compress the true joints themselves (an upper
bound on what a k-dimensional linear code of the joints can reach); the probes see only
the image latent. World-frame mean-pose and PCA numbers equal the 003 run exactly.
2D error of the projected prediction (true root and camera): MLP 11.5 px, ridge 14.8 px,
mean pose 18.4 px (val, world frame).

| Camera (8 ring yaws), accuracy (val / test) | accuracy | val errors by offset 45° / 90° / 135° / 180° |
|---|---|---|
| **MLP probe** | **0.965 / 0.959** | 17 / 11 / 6 / 22 |
| ridge (linear) probe | 0.826 / 0.819 | 142 / 29 / 48 / 60 |
| MLP probe, untrained encoder | 0.685 / 0.670 | 161 / 133 / 105 / 105 |
| ridge probe, untrained encoder | 0.602 / 0.599 | 209 / 187 / 135 / 106 |
| majority class | 0.125 / 0.125 | — |

SMPL pose (geodesic joint-rotation error, joints 1–21, val / test): MLP 23.4° / 24.1°,
ridge 24.9° / 25.5°, untrained-encoder MLP 25.0° / 25.7°, mean pose 26.9° / 27.5°.

What the latent encodes (lead's reading of this one run): the **view** is in it and
almost fully recoverable — 96 % camera accuracy with an MLP; the remaining errors are
mostly front ↔ back flips (`Front_0` → `Back_180` 9, `Back_180` → `Front_0` 12 of 200
each on val; [confusion](results/006-probe-smpl_proc_v1/yaw_confusion_val.png)),
which a grey silhouette-like render barely distinguishes. Much of that is linear
(ridge 83 %, its errors mostly 45° neighbours). **Body configuration is only coarsely
present:** the best probe removes ≈ 32 % (world) / 48 % (camera frame) of the mean-pose
error, about as good as a 4-component PCA of the true joints (170 mm in 003), far from
the 8-component code (94 mm). The
[skeleton figure](results/006-probe-smpl_proc_v1/skeleton_val.png) shows the
pattern: torso orientation and outstretched arms are right, bent or raised legs and
bent arms are pulled toward the mean pose. Training the encoder clearly adds pose
information over random conv features (MLP 172 vs 215 mm; yaw 96 % vs 69 %), but a
pixel-MSE autoencoder spends its 64 numbers on what dominates pixel error (silhouette
extent and orientation), not on limb angles, and what joint information there is is
mostly non-linear (ridge 214 mm). Caveat: the MLP weight-decay grid picked its largest
value (1e-3) for most targets, so slightly stronger regularization might help; the grid
was fixed a priori and not widened after test was seen.

**SMPL campaign (2026-10-22).** Full results: [`docs/results/smpl-campaign/`](results/smpl-campaign/README.md).
The re-baseline (R0, best-val weights) reproduces the published 004 run (test MSE 0.00216 vs
0.00219; IoU 0.871). Of the realism datasets, doubling the distinct poses (v2d, 4,000) helped
most: val MSE −18 % and probe MPJPE 150 vs 175 mm, so the autoencoder is data-limited. Body
shape (+10 % MSE) and camera jitter (−20 mm probe) make the task harder; the arms-down dataset
is easier. Of the training variants, a VAE with β 0.01 matches the plain AE (+0.2 % MSE, same
probe) while giving a sampleable latent; mask-weighted MSE gives worse pixels (+8 %) but a
clearly better pose latent (162 mm); the regularization bundle did not help. Under the
promotion rule of slice 015 (pixel or latent win; operator decision 2026-10-22) R1 is
dropped (it misses the +5 % MSE bound of a latent win, probe gain 4.4× the noise), R2 and R3
are reported, not carried. Slice 015 (8,000 poses, VAE β 0.1, prior sampling) ran next.

**Slice 015 campaign (2026-10-24).** Full results: [`docs/results/smpl-campaign-015/`](results/smpl-campaign-015/README.md).
With 8,000 poses (v3) the plain AE reaches val MSE 0.00158 (−27 % vs v1) and probe MPJPE 131 mm
(v1 175), still improving with pose count. Seed noise on v3: 0.6 % MSE, 3.3 mm probe. A VAE
with β 0.01 on v3 costs about one seed gap (+0.7 % MSE; probe 132 mm, inside noise; reported) and its prior samples are
32 % valid silhouettes (5.7 % on v1); β 0.1 on v1 gave 33 %. Mask-weighted MSE gives the lowest
probe error (124.5 mm; 8.4 mm below the mean of three plain-AE seeds = 5 seed sd, a real gain) at
+14.5 % MSE and is dropped by the promotion rule. Three seeds put the v3 noise at 0.5 % MSE and 1.7 mm
probe (sd); the VAE at β 0.01 is indistinguishable from the plain AE, β 0.1 costs +1.7 % / +4.5 mm
for 59 % valid prior samples (vs 32 %).

**Distance to usable (grill point 8, 2026-10-24).** The best probe error, 124–131 mm, halves the
mean-pose error (258 mm; a random-encoder control already reaches 212 mm, so training adds ≈ 81 mm) but is far from usable pose estimation (target ≤ 80 mm world MPJPE).
Levers seen so far: more distinct poses (175 → 131 mm over 4× data; a step-matched v1 run
confirmed this is pose count, not training length) and mask-weighted loss (−8 mm, real, at +14 % MSE). Neither
reaches 80 mm practically (fit: 16k poses ≈ 117 mm, floor ≈ 71 mm only after ~10⁵–10⁶ poses). Reaching it needed a direction change: see slice 018.

**Slice 018 pose-supervised AE (2026-10-26).** Full results: [`docs/results/018-pose-supervised/`](results/018-pose-supervised/README.md).
A small pose head on the latent, trained jointly with reconstruction, reaches **68.6 / 66.5 mm**
world MPJPE (val / test, two seeds agreeing within 0.3 mm) at pose weight 0.03, under the 80 mm
target; the frozen-latent probe matches, so the encoder itself now carries the pose (plain AE
133 mm). The cost is +36 % pixel MSE (IoU 0.905 → 0.870); a lighter weight (0.003) gives 91 mm
for +6 %. Mask weighting does not add to pose supervision. All pose variants are dropped by the
015 pixel-gate promotion rule; a pose-track promotion rule is an open operator decision.

**Slice 019 latent capacity (2026-10-28).** Full results: [`docs/results/019-latent-capacity/`](results/019-latent-capacity/README.md).
Doubling the latent to 128 numbers cuts reconstruction MSE by 29 % (IoU 0.930; hands / feet /
head 23–36 % better) and improves the pose probe by 12 mm (L1: pixel win and pose-track
promotion). With 128 numbers plus the pose head (L2), pose reaches 67.0 / 64.7 mm while the pixel
cost of the head falls from +36 % to +5.7 % (vs the 64-d plain AE). Pose and pictures in one model
is half met: pose ≤ 80 mm yes, pictures at the old plain level rather than L1's.

**Slice 020 sharper reconstructions (2026-10-29).** Full results: [`docs/results/020-sharp-reconstructions/`](results/020-sharp-reconstructions/README.md).
An image-gradient (edge) loss leaves the plain 64-d AE unchanged (NO-GAIN) but makes the pose model's
outlines measurably sharper (boundary F1 0.839 → 0.850, +11 seed sd; IoU 0.870 → 0.876; MSE −2 %)
at no pose cost (69.2 mm): SHARPER under the pre-fixed rule. Capacity (slice 019) stays the bigger lever.

**Slice 021 generative pose VAE (2026-11-03).** Full results: [`docs/results/021-generative-pose-vae/`](results/021-generative-pose-vae/README.md).
One 128-d VAE latent with a pose head (V1) keeps L2's pose (head 66.8 / 64.8 mm, probe 68.0 / 66.1 mm)
and pixels (MSE ×1.02 of L2) and passes the sample round trip (margin 15.1 points), but only 41.6 % of
N(0,I) samples are valid bodies (bar 56 %): **PARTIAL**, failing axis generation. The 128-d latent
costs most of it (V2 control 46.0 %, 64-d R2b-v3 59.0 %); the head costs 4.4 points. Next: pose head
on the sampled z, then β 0.03.
