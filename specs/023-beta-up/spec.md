# Feature Specification: Beta up

**Feature Branch**: `023-beta-up` (slice `023-beta-up`, stacked on `022-head-on-z`)
**Created**: 2026-12-09
**Status**: Approved at operator scope 2026-12-09 (operator: paired SHORT runs testing "raise β";
arms, control, comparison rule, guard rails, decision rule and expectation as below). Design
rulings D1–D7 by the lead 2026-12-09 (Clarifications); the operator may overrule.
**Input**: 022 short paired run **HURTS** (head on z: V3-short 109/1024 = 10.6 % vs V1-short
211/1024 = 20.6 % prior valid, −6.3 sd). 022's next candidate for the failing valid axis is
"capacity or beta (operator)"; the operator chose β. 021 verdict PARTIAL (failing axis valid,
60-epoch V1 41.6 %, bar 56 %).

Settled context (committed records; all verified 2026-12-09):

- Control = **V1-short** (β 0.1, 128-d VAE, pose head λ 0.03 on μ, 10 epochs, seed 0, early
  stop null), already recorded, **not rerun** unless training code changed (Q4):
  train `docs/results/022-head-on-z/ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T223100Z`
  (git commit `c5d962c56b4cd3b60755ebf6ef6936be88a74632`, dirty false; 10 epochs, 54 min incl.
  eval), sample `docs/results/022-head-on-z/sample-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T232503Z`
  (same commit; 1 min 43 s).
- Control numbers: prior valid **211 / 1024 = 0.206055** (fail_components 599, fail_area 214);
  test head MPJPE **79.4009 mm** (val 81.8733); test pixel MSE **0.0020855** (val 0.00210554);
  last-epoch `train_kl` **264.21579** nats, `train_pose` 0.10722.
- Dataset smpl_proc_v3 unchanged since 022: split pin `manifest_content_sha256`
  d3cc3594061d300552d9050f250bbd1c3bdbe5fc113033160d42d0c4a27b88f7; anchor marker
  `data/headz022_anchor.ok` (ANCHOR_OK 2026-12-02, baselines reproduce, checksums equal).
- Code: `beta` is an existing train key (spec 011/021); nothing in `src/` changes in this slice.

## Clarifications

### Session 2026-12-09 (operator scope + lead rulings D1–D7)

- Q1 Arms (operator): **A** = control config with `beta: 0.3`; **B** = control config with
  `beta: 0.2`. Everything else identical to
  `configs/smpl_proc_v3/ae_l128_vae_beta0.1_pose_l0.03_e10.yaml` (seed 0, `early_stop: null`,
  10 epochs, cosine horizon 10, `pose_input` absent = `mu`). Each arm: train, then 1,024
  N(0, I) prior samples, seed 0, configs modelled on
  `sample_l128_vae_beta0.1_pose_l0.03_e10.yaml`. Order A then B, each sampled right after it
  trains. No probe, no round trip.
- Q2 Why β (lead, D1): the β term is the only objective lever that directly pulls q(z|x) toward
  N(0, I); 021 showed 128-d costs validity vs 64-d (59.0 → 46.0 %) and the 10-epoch control
  ends with KL 264 nats. A larger β should shrink the aggregate-posterior / prior mismatch that
  makes prior samples break up (`fail_components` dominates the control's failures).
- Q3 Control reuse (lead, D2): reusing V1-short is valid only if the code that trains and samples
  is the code that produced it. **Check** (plan.md "Training-code check"):
  `git diff --quiet c5d962c56b4cd3b60755ebf6ef6936be88a74632 HEAD -- src/ uv.lock pyproject.toml`.
  The operator named `src/`; the lead adds `uv.lock` and `pyproject.toml` because a dependency
  change (e.g. torch) changes training as much as a code change. Lead ran it 2026-12-09 at
  022 HEAD `880ed35`: **no difference** (exit 0).
- Q4 If the check finds a difference at run time: the control is **rerun in place of arm B**
  (configs `*_e10_c023.yaml`, distinct run names so the old run dir is not picked up), and the
  primary test uses the rerun control; B is then not run in this slice (reported NOT-RUN). The
  queue decides this automatically in its preflight (D3).
- Q5 Pre-registered tests (operator), fixed 2026-12-09 before any result, with
  `strike_a_pose.eval.generative.compare_prior` (two-proportion, unpooled
  sd = sqrt(pA(1−pA)/1024 + pC(1−pC)/1024), threshold 2 sd, diff = arm − control):
  - **Primary**: A vs control → HELPS / NO-DIFFERENCE / HURTS. At the control's 211/1024 this is
    **HELPS iff A ≥ 249 / 1024 (0.243164)**, **HURTS iff A ≤ 175 / 1024 (0.170898)**, else
    NO-DIFFERENCE (lead computed the integer cut points 2026-12-09).
  - **Secondary**: B vs control, same rule and the same cut points (249 / 175).
  - **Dose-response note** (descriptive): is prior valid monotone non-decreasing in β across
    0.1 → 0.2 → 0.3 (C ≤ B ≤ A)? Reported as "monotone up", "monotone down", or "not
    monotone", with the three counts; no test.
  - Arm missing / aborted / sample missing → that comparison **INCOMPLETE**.
- Q6 Guard rails (operator), descriptive with thresholds fixed now, relative to the control on
  the **test** split:
  - head: arm test head MPJPE ≤ control + 5 mm = **≤ 84.4009 mm**;
  - pixels: arm test pixel MSE ≤ control × 1.05 = **≤ 0.002189775**;
  - KL: report last-epoch `train_kl` per arm vs control 264.2 nats. Expectation: KL falls as β
    rises (C > B > A). Reported, not a rail.
  "Guard rails held" = head and pixel rails both PASS. Val numbers are shown too, without a rail.
- Q7 Stated limits (operator): single training seed (seed 0); seed-to-seed spread of prior valid
  unmeasured (the 2 sd rule covers sampling noise only, not training noise); a 10-epoch result
  may not transfer to 60 epochs; the 021 GOAL bars (head ≤ 80 mm, MSE ≤ L2 mean × 1.05, valid
  ≥ 0.56) are reported descriptively only, no GOAL-MET / PARTIAL verdict from 10-epoch models.
- Q8 Decision rule (operator), fixed now:
  1. A HELPS and A's guard rails held → recommend **one full 60-epoch β 0.3 run**, executed as
     chained ≤ 2 h tracked tasks (resume per epoch); the operator decides.
  2. A HELPS but a rail broken → look at B: B HELPS with rails held → recommend the 60-epoch run
     at **β 0.2** instead; otherwise go to 3. (If B is INCOMPLETE here, resume B first — plan
     "If arm B cannot finish" — then apply this rule.)
  3. Otherwise (A NO-DIFFERENCE / HURTS / INCOMPLETE without resumption, or 2 failed) →
     recommend recording 021 as **PARTIAL final** and **closing the generative-prior goal**.
- Q9 Prior expectation (operator, recorded before the run): A lands at **≈ 30–40 % valid**
  (70 % confidence in the direction: A > control). Lead adds: HELPS needs only +3.8 points, so
  if the expectation holds the primary verdict is HELPS; the risk is the rails (more β → blurrier
  pictures and a weaker head; 021's β-0.1 V1 head 64.8 mm at 60 epochs, the 10-epoch control
  already sits at 79.4 mm, 0.6 mm under the 80 mm bar).
- Q10 Budget (operator + lead, D4): the container reboots when the session idles. The queue runs
  as **ONE tracked background command, timeout 2 h**. Measured control: 54 min train (incl.
  end-of-run eval) + 1.7 min sampling ≈ 56 min per arm → ≈ 113 min for A + B: tight. A runs
  first, so A alone gives the primary verdict. If B cannot finish inside the task, B is reported
  **INCOMPLETE** and may be resumed idempotently in a second tracked task (training resumes from
  the last end-of-epoch `checkpoint.pt`).

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Configs for the β arms (Priority: P1)

The researcher has four committed configs (A/B train, A/B sample) and two control-rerun configs
that differ from the 022 control files only in `beta` and `run_name` (train) or `run_name` and
the checkpoint placeholder (sample).

**Independent Test**: `tests/test_beta023_files.py` loads each with the repo loaders and asserts
`dataclasses.replace(control, beta=…, run_name=…) == arm`.

### User Story 2 - Short β queue (Priority: P1)

`docs/campaign-scripts/beta023_queue.sh`: preflight (data complete, manifest content hash = pin
d3cc3594…, anchor marker, SMPL file, arm configs load, training-code check) → train A → sample A
→ train B (or control rerun) → sample B → `QUEUE_DONE`; idempotent, resumable, shared lock, OOM
guard; one tracked task ≤ 2 h.

### User Story 3 - Results (Priority: P1)

`docs/results/023-beta-up/README.md`: primary verdict line, table (C / B / A), secondary
verdict, dose-response note, guard rails, KL, 021 bars (descriptive), limits, decision, ELI5.

### Edge Cases

- Training-code check differs → control rerun replaces B (Q4); README says so and why.
- A aborted (divergence guard, `aborted.json`) → primary INCOMPLETE; queue continues to B.
- Tracked task ends (timeout / reboot) during B → B INCOMPLETE; second tracked task resumes it.
- Manifest content hash ≠ pin, anchor marker missing, or SMPL file missing → `QUEUE_INCOMPLETE`,
  no compute.
- Another queue holds `data/smpl_queue.lock` → exit 0, no compute.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001** Train configs `configs/smpl_proc_v3/ae_l128_vae_beta0.3_pose_l0.03_e10.yaml` (A) and
  `ae_l128_vae_beta0.2_pose_l0.03_e10.yaml` (B): the control file with `beta` and `run_name`
  changed only (tasks.md T010 gives exact values).
- **FR-002** Sample configs `sample_l128_vae_beta0.3_pose_l0.03_e10.yaml`,
  `sample_l128_vae_beta0.2_pose_l0.03_e10.yaml`: the control sample file with `run_name` and the
  checkpoint placeholder changed only (n 1024, seed 0, no reference checkpoint).
- **FR-003** Control-rerun configs `ae_l128_vae_beta0.1_pose_l0.03_e10_c023.yaml` and
  `sample_l128_vae_beta0.1_pose_l0.03_e10_c023.yaml` (used only if Q4 fires).
- **FR-004** Queue `docs/campaign-scripts/beta023_queue.sh`, modelled on `headz022s_queue.sh`.
- **FR-005** Tests `tests/test_beta023_files.py`, modelled on `tests/test_headz022_files.py`.
- **FR-006** No change under `src/`, `scripts/`, existing configs or existing tests.
- **FR-007** Results `docs/results/023-beta-up/` (record copies, README with ELI5), roadmap bullet.
- **FR-008** `assets/smpl/SMPL_NEUTRAL.npz` is never committed or copied.

## Success Criteria *(mandatory)*

- **SC-001** Full suite green; ruff check + format clean.
- **SC-002** Arm A trained and sampled inside one ≤ 2 h tracked task; peak RSS < 12 GB.
- **SC-003** README states the primary verdict (A vs control) with diff, sd and counts, the
  secondary (B vs control or INCOMPLETE / NOT-RUN), the dose-response note, guard rails, KL, the
  training-code check result, limits, and the Q8 recommendation.
