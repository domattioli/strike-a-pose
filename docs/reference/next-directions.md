# Next directions (agreed order, 2026-12-10)

Each direction below is a starting design, not a signed-off spec. Every one becomes its own
numbered slice (next free: **024**) through the usual pipeline: Opus writes spec / plan / tasks
with rules fixed before results; the lead clarifies and analyzes; Sonnet implements; the lead
runs, writes the results README (with ELI5) and commits. Confirm with the operator before
spending compute. Constraints for all of them: `docs/reference/cloud-runbook.md`.

## D0. Housekeeping (blocked on the operator)

- Operator merges PR #1 (`claude/charming-wozniak-5ouldf` → `main`, slices 001–020) **with a
  merge commit** (not squash: the slice branches are stacked on its history).
- Then, only when asked: PRs for `021-generative-pose-vae`, `022-head-on-z`, `023-beta-up`, in
  that order, each with the body structure of the repo's PR template if one exists. After
  opening a PR, offer to watch it (`subscribe_pr_activity`).

## D1. Fix the compute problem

Problem: the cloud container reboots when the session idles; only a tracked ≤ 2 h background
command keeps it alive. A 60-epoch run (≈ 6 h) has never completed in this setup since 021.

Options, best first:

1. **Operator's own machine.** `git clone`, SMPL file to `assets/smpl/`, runbook steps 4–5,
   then `sh docs/campaign-scripts/<queue>.sh`. The queues hard-code
   `cd /home/user/strike-a-pose` on their first line — a small slice could make the path
   relative (`cd "$(dirname "$0")/../.."`) and document a local runbook. Results come back by
   committing `docs/results/…` from that machine (never checkpoints, never SMPL).
2. **Prove chaining.** One 60-epoch run split over ≈ 4 chained 2 h tracked tasks while the
   operator keeps the session open. A cheap proof: rerun 60-epoch V1 (known answer: prior valid
   41.6 %, head 66.8 / 64.8 mm, KL 237.5) — reproducing it both validates chaining and restores
   a 60-epoch checkpoint for D3. Risk: bit-for-bit equality across resumes is not guaranteed;
   define "reproduced" beforehand (e.g. prior valid within 2 sd, MSE within 1 %).
3. **bf16 autocast** (1.75× measured) as an opt-in config key, default off, with its own
   control rerun. Only worth it if many long runs are planned.

Done when: a 60-epoch run finishes with a committed record, by either route.

## D2. Measure seed-to-seed spread (lead's first pick)

Why: every verdict in 021–023 compares single seed-0 runs; the 2 sd tests cover only the noise
of drawing 1,024 samples. If training-seed spread is, say, ±5 pts, the 021 bar (one run minus
3.1 pts) and the V1-vs-V2 "head costs 4.4 pts" reading are much weaker; 022 (−10 pts) and 023
(+15 pts) probably survive.

Smallest useful experiment (fits one 2 h task): two more 10-epoch runs of the control
(`ae_l128_vae_beta0.1_pose_l0.03_e10.yaml`) with `seed: 1` and `seed: 2`, each followed by the
1,024-sample run (sampling seed 0, as always). With the recorded seed-0 run that gives three
values of prior valid, test head and test MSE at β 0.1.

Pre-register: report mean and range; state the read-across rule before the run, e.g. "if the
range of prior valid across the three seeds is ≥ 8 pts, the 022 / 023 verdicts are re-labelled
'single-seed, within seed range'; otherwise they stand". Note the limits: three seeds give a
rough range, not a variance estimate; 10-epoch spread may differ from 60-epoch spread.
Optional second task: seed 1 at β 0.2, to see whether the β effect is stable across seeds.

Check first: does the trainer's `seed` also change anything the comparison assumes fixed (data
order, init, the VAE noise stream)? That is the intent, but say it in the spec. Existing
seed-variant configs to model on: `configs/smpl_proc_v3/ae_seed1.yaml`,
`ae_l128_pose_l0.03_seed1.yaml`.

## D3. Fitted latent prior — side diagnostic

Why: 60-epoch reconstructions are valid ≈ 90 % of the time but N(0, I) samples only 42 %: the
codes the encoder actually produces do not fill the standard normal ("prior holes"). Sampling
from a density fitted to the encoder's μ should recover much of the gap without retraining.

Status against the closed goal: the 021 goal line says "N(0, I) samples", and 021 research
R1 / R7 rejected a fitted prior as "a second model". So this is **descriptive only** unless the
operator rewrites the goal line. Say so in the spec's first paragraph.

Design sketch (≈ 40–60 min, no training of the AE): for a checkpoint, encode μ of the 51,200
train images; fit (a) a full-covariance Gaussian, (b) GMMs with K = 10 and K = 50 (short torch
EM — scikit-learn is not installed and no dependency may be added), (c) N(0, I) at temperature
0.7 and 0.85; decode 1,024 samples per sampler (seed 0); score with the same `score_set` and
area bounds as `strike-a-pose-eval sample`. Report valid fraction, the failure mix, and
**nn_mse** (distance to the nearest training image) to catch samplers that merely copy the
training set. Fix the expectations beforehand (agent's guess: GMM 50–65 %, Gaussian 35–50 % on
a 10-epoch checkpoint).

Blocking fact: needs a checkpoint. The 10-epoch ones may be gone (ephemeral `runs/`); a
10-epoch control retrains in ≈ 55 min. A 60-epoch V1 checkpoint (from D1 option 2) would make
the diagnostic far more meaningful — which is one reason to do D1 or D2 first.

## D4. A new goal

Nothing is specified. Candidates the roadmap already points at:

- **Dataset realism.** Slice 010 built opt-in generator options (arms-down ranges, random body
  shape, camera jitter); 014 / 015 ran datasets v2a–v2d and picked `smpl_proc_v3` for the
  campaigns. Roadmap open question #15 still says the winners' dataset is "pending (default
  v2a)" — re-read `specs/roadmap.md` #15 and `docs/results/smpl-campaign-015/README.md` before
  proposing anything; the lead did not re-verify this in the closing session.
- **Real photos.** Using the pose reader on real photos. The model was trained on
  shaded grey renders, never on flat masks, so masks would be a second change of input.
  Needs a data source, a licence check and a domain-gap baseline; big enough to deserve a
  roadmap discussion with the operator first.
- **Revisit capacity with the pose head** (red-team suggestion): 64-d VAE + head. The β agent
  argues it very likely fails the MSE bar (64-d + head cost +36 % MSE in slice 018/019 records);
  only worth it if the operator relaxes that bar.

Ask the operator what the project is for next (portfolio piece, research question, tool) before
designing D4.

## What was decided NOT to do (do not re-propose without new evidence)

- A full 60-epoch β 0.2 or β 0.3 run to chase the 0.56 bar (operator closed the goal; MSE rail
  already broken at 10 epochs).
- Head on z (022: HURTS).
- GitHub Actions as compute (dataset needs the licensed SMPL file; public repo).
- β warm-up / free bits for prior validity (both raise KL — the wrong direction per the KL
  regularity; also not implemented in the trainer).
