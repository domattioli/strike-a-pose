# Tasks: Beta up

Input: [spec.md](spec.md), [plan.md](plan.md). Rules for every implementer: tests first, run
them red and note the red result in your report; then the files; each batch ends green with

    uv run --locked ruff check .
    uv run --locked ruff format --check .
    uv run --locked pytest -q

(whole suite). Never `uv sync`, never add a dependency, never `git add -A`, never commit or push
(the lead commits). Never commit or copy `assets/smpl/SMPL_NEUTRAL.npz`. Never touch `data/`,
`assets/`, `runs/`. No heavy compute: never start a v3 training, baseline, probe or sample run,
never run the queue. Python 3.11 syntax. Touch only the files your batch lists; never edit
anything under `src/` or `scripts/`, `README.md`, `docs/HANDOFF.md`, `specs/roadmap.md`, any
existing config, test or campaign script. House style: comments cite "spec 023".

Abbreviations: `V3 = configs/smpl_proc_v3/`; control train file
`V3/ae_l128_vae_beta0.1_pose_l0.03_e10.yaml`; control sample file
`V3/sample_l128_vae_beta0.1_pose_l0.03_e10.yaml`.

## Stage 0 — design (lead)

- [x] T001 spec.md (operator scope + rulings Q1–Q10, pre-registered tests, cut points 249 / 175,
  guard rails, decision rule, expectation), plan.md, tasks.md; roadmap bullets (022 result, 023
  design); 022 campaign tasks ticked / marked abandoned. Training-code check run 2026-12-09 at
  `880ed35`: no difference.

## Batch B1 — tests and configs (FR-001..FR-003, FR-005)

Files: `tests/test_beta023_files.py` (new), six new configs (below).

- [x] T010 Tests first (red: the configs do not exist yet), new `tests/test_beta023_files.py`,
  module docstring `"""Files of slice 023: beta arms, control rerun, queue (spec 023 FR-001..FR-005)."""`.
  Imports and fixture as `tests/test_headz022_files.py` (`dataclasses`, `json`, `re`,
  `subprocess`, `Path`, `pytest`; `from strike_a_pose.eval.sample_config import load_config as
  load_sample`; `from strike_a_pose.train.config import load_config`); `ROOT =
  Path(__file__).parents[1]`; `V3 = "configs/smpl_proc_v3/"`; autouse `_cwd` fixture
  `monkeypatch.chdir(ROOT)`. Constants:

      CTRL = V3 + "ae_l128_vae_beta0.1_pose_l0.03_e10.yaml"
      CTRL_S = V3 + "sample_l128_vae_beta0.1_pose_l0.03_e10.yaml"
      ARMS = [  # (train file, sample file, beta, train run_name, sample run_name)
          ("ae_l128_vae_beta0.3_pose_l0.03_e10.yaml", "sample_l128_vae_beta0.3_pose_l0.03_e10.yaml",
           0.3, "ae-l128-vae-beta0.3-pose-l0.03-e10-smpl_proc_v3",
           "sample-l128-vae-beta0.3-pose-l0.03-e10-smpl_proc_v3"),
          ("ae_l128_vae_beta0.2_pose_l0.03_e10.yaml", "sample_l128_vae_beta0.2_pose_l0.03_e10.yaml",
           0.2, "ae-l128-vae-beta0.2-pose-l0.03-e10-smpl_proc_v3",
           "sample-l128-vae-beta0.2-pose-l0.03-e10-smpl_proc_v3"),
          ("ae_l128_vae_beta0.1_pose_l0.03_e10_c023.yaml",
           "sample_l128_vae_beta0.1_pose_l0.03_e10_c023.yaml",
           0.1, "ae-l128-vae-beta0.1-pose-l0.03-e10-c023-smpl_proc_v3",
           "sample-l128-vae-beta0.1-pose-l0.03-e10-c023-smpl_proc_v3"),
      ]
      SHA = "d3cc3594061d300552d9050f250bbd1c3bdbe5fc113033160d42d0c4a27b88f7"
      CTRL_RUN = "docs/results/022-head-on-z/ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T223100Z"

  (Format with ruff; line length 100 — wrap the tuples as ruff format does.) Tests:
  - `test_arm_train_config(train, sample, beta, run, srun)` parametrized over `ARMS`:
    `a = load_config(V3 + train)`; `assert a == dataclasses.replace(load_config(CTRL),
    beta=beta, run_name=run)`; `assert (a.seed, a.epochs, a.latent_dim, a.pose_weight) == (0,
    10, 128, 0.03)`; `assert a.variational is True and a.early_stop is None and a.pose_input ==
    "mu" and a.lr_schedule == "cosine"`.
  - `test_control_unchanged()`: `c = load_config(CTRL)`; `(c.beta, c.run_name) == (0.1,
    "ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3")` (guards the control file against edits).
  - `test_arm_sample_config(train, sample, beta, run, srun)` parametrized over `ARMS`:
    `a = load_sample(V3 + sample)`; `b = load_sample(CTRL_S)`; `a.run_name == srun`;
    `a.checkpoint == f"runs/{run}-YYYYmmddTHHMMSSZ/best.pt"`; `a.reference_checkpoint is None`;
    `(a.n_samples, a.seed, a.recon_split) == (1024, 0, "val")`;
    `dataclasses.replace(a, run_name=b.run_name, checkpoint=b.checkpoint) == b`.
  - `test_control_record_commit()`: `json.load(open(CTRL_RUN + "/run_info.json"))["git"]
    ["commit"] == "c5d962c56b4cd3b60755ebf6ef6936be88a74632"` and `["git"]["dirty"] is False`.
  - `test_beta023_queue()`: `q = ROOT / "docs/campaign-scripts/beta023_queue.sh"`;
    `subprocess.run(["sh", "-n", str(q)]).returncode == 0`; `text = q.read_text()`;
    `text.count("QUEUE_DONE") == 1` and `"QUEUE_DONE"` in the last non-empty line; each of
    `"data/smpl_queue.lock"`, `SHA`, `"data/headz022_anchor.ok"`, `CTRL_RUN + "/run_info.json"`,
    `"-- src/ uv.lock pyproject.toml"`, `"CONTROL_RERUN"`, `"assets/smpl/SMPL_NEUTRAL.npz"` is in
    `text`; `"--reference-checkpoint"` and `"strike-a-pose-eval probe"` and
    `"strike-a-pose-eval round-trip"` are not in `text` (comments may mention probe / watchdog);
    every name of `re.findall(r"\$c/([\w.]+\.yaml)", text)` is a file under
    `ROOT / V3`, and the set of those names equals the six arm/rerun file names of `ARMS`
    (train and sample); order: `text.index("train $c/ae_l128_vae_beta0.3") <
    text.index("sample $c/sample_l128_vae_beta0.3") < text.index('train "$T2"')`;
    `json.load(open("splits/smpl_proc_v3.json"))["manifest_content_sha256"] == SHA`.
- [x] T011 Configs (make T010's config tests green). Each is a **copy of its control file with
  only the lines below changed** (keep every other line, value and inline comment byte for byte;
  replace the leading `#` comment block with the one given):
  - `V3/ae_l128_vae_beta0.3_pose_l0.03_e10.yaml`: header
    `# spec 023 arm A: V1-short (ae_l128_vae_beta0.1_pose_l0.03_e10.yaml) with beta 0.3; nothing else differs.`
    and `# Control = the recorded V1-short run (docs/results/022-head-on-z/); spec 023 Q1, Q5.`;
    `run_name: ae-l128-vae-beta0.3-pose-l0.03-e10-smpl_proc_v3`;
    `beta: 0.3                              # spec 023 arm A (control 0.1)`.
  - `V3/ae_l128_vae_beta0.2_pose_l0.03_e10.yaml`: same with `arm B`, `beta 0.2`,
    `run_name: ae-l128-vae-beta0.2-pose-l0.03-e10-smpl_proc_v3`,
    `beta: 0.2                              # spec 023 arm B (control 0.1)`.
  - `V3/ae_l128_vae_beta0.1_pose_l0.03_e10_c023.yaml`: header
    `# spec 023 Q4: control rerun (used only if src/, uv.lock or pyproject.toml changed since the`
    `# recorded V1-short run's commit); identical to ae_l128_vae_beta0.1_pose_l0.03_e10.yaml but the run name.`;
    `run_name: ae-l128-vae-beta0.1-pose-l0.03-e10-c023-smpl_proc_v3`; `beta` unchanged (0.1).
  - `V3/sample_l128_vae_beta0.3_pose_l0.03_e10.yaml`: header
    `# spec 023 arm A: N(0, I) prior samples (n 1024, seed 0), as the control's sample config; no reference_checkpoint.`
    and `# Run: strike-a-pose-eval sample --config configs/smpl_proc_v3/sample_l128_vae_beta0.3_pose_l0.03_e10.yaml --checkpoint <A run>/best.pt`;
    `run_name: sample-l128-vae-beta0.3-pose-l0.03-e10-smpl_proc_v3`;
    `checkpoint: runs/ae-l128-vae-beta0.3-pose-l0.03-e10-smpl_proc_v3-YYYYmmddTHHMMSSZ/best.pt   # placeholder: --checkpoint`.
  - `V3/sample_l128_vae_beta0.2_pose_l0.03_e10.yaml`: same with `arm B` / `beta0.2` /
    `ae-l128-vae-beta0.2-…` / `sample-l128-vae-beta0.2-pose-l0.03-e10-smpl_proc_v3`.
  - `V3/sample_l128_vae_beta0.1_pose_l0.03_e10_c023.yaml`: same with `control rerun (spec 023
    Q4)` / `run_name: sample-l128-vae-beta0.1-pose-l0.03-e10-c023-smpl_proc_v3` /
    `checkpoint: runs/ae-l128-vae-beta0.1-pose-l0.03-e10-c023-smpl_proc_v3-YYYYmmddTHHMMSSZ/best.pt   # placeholder: --checkpoint`.
  Check by hand: `diff V3/ae_l128_vae_beta0.1_pose_l0.03_e10.yaml V3/ae_l128_vae_beta0.3_pose_l0.03_e10.yaml`
  shows only comment-header, `run_name` and `beta` lines (same for every pair).

## Batch B2 — queue (FR-004)

Files: `docs/campaign-scripts/beta023_queue.sh` (new). After B1.

- [x] T020 Write the queue as a copy of `docs/campaign-scripts/headz022s_queue.sh` with exactly
  these changes (the remaining helper functions `latest log memstop selected peak train sample`
  stay byte for byte, except the sample log path):
  1. Header comment block replaced by:
     `# Spec 023 beta-up (specs/023-beta-up/): paired SHORT runs, 10 epochs, seed 0: arm A beta 0.3`
     `# FIRST (train, then 1024 N(0, I) samples), then arm B beta 0.2 (or the control rerun if training`
     `# code changed since the recorded control, spec 023 Q4). Control = recorded V1-short (022).`
     `# ~113 min. Run as ONE tracked background task (timeout 2 h); keep the session active.`
     `# Copy to data/beta023_queue.sh; run: sh data/beta023_queue.sh 2>&1 | tee -a data/beta023_queue.log`
     `# Idempotent: every step skips if done and resumes if unfinished; re-run in a second tracked task`
     `# if the first ended during arm B. Terminal lines: QUEUE_DONE (last line), QUEUE_INCOMPLETE, MEMORY_STOP.`
     `# No probe, no round trip, no watchdog.`
  2. Variables (replace `V3 S3 V1 S1`):
     `A=ae-l128-vae-beta0.3-pose-l0.03-e10-smpl_proc_v3`,
     `SA=sample-l128-vae-beta0.3-pose-l0.03-e10-smpl_proc_v3`,
     `CTRL_RUN=docs/results/022-head-on-z/ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T223100Z`.
  3. In `sample()`: log file `data/beta023_queue_sample.log` (was `headz022s_queue_sample.log`).
  4. Preflight: keep the data-complete check, the content-hash check (`CONTENT_SHA` unchanged),
     the anchor check (`data/headz022_anchor.ok`) and the SMPL check verbatim. Replace the
     "slice 022 code missing" line by:

         $U python -c "import sys;from strike_a_pose.train.config import load_config as f;sys.exit(0 if (f('$c/ae_l128_vae_beta0.3_pose_l0.03_e10.yaml').beta,f('$c/ae_l128_vae_beta0.2_pose_l0.03_e10.yaml').beta)==(0.3,0.2) else 1)" >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: slice 023 configs missing or wrong (B1 first)"; exit 1; }
         git diff --quiet HEAD -- src/ uv.lock pyproject.toml || { log "QUEUE_INCOMPLETE: src/ or lock files dirty (commit or stash first)"; exit 1; }
         CTRL_COMMIT=$($U python -c "import json;print(json.load(open('$CTRL_RUN/run_info.json'))['git']['commit'])" 2>/dev/null)
         [ -n "$CTRL_COMMIT" ] || { log "QUEUE_INCOMPLETE: cannot read control commit from $CTRL_RUN/run_info.json"; exit 1; }
         # spec 023 Q3/Q4: reuse the recorded control only if training code is unchanged since its commit
         if git diff --quiet "$CTRL_COMMIT" HEAD -- src/ uv.lock pyproject.toml; then
           log "control reused: no diff in src/ uv.lock pyproject.toml since $CTRL_COMMIT; second arm = B (beta 0.2)"
           T2=$c/ae_l128_vae_beta0.2_pose_l0.03_e10.yaml; P2=ae-l128-vae-beta0.2-pose-l0.03-e10-smpl_proc_v3
           ST2=$c/sample_l128_vae_beta0.2_pose_l0.03_e10.yaml; SP2=sample-l128-vae-beta0.2-pose-l0.03-e10-smpl_proc_v3
         else
           log "CONTROL_RERUN: training code changed since $CTRL_COMMIT; second arm = control rerun, B not run"
           git diff --stat "$CTRL_COMMIT" HEAD -- src/ uv.lock pyproject.toml
           T2=$c/ae_l128_vae_beta0.1_pose_l0.03_e10_c023.yaml; P2=ae-l128-vae-beta0.1-pose-l0.03-e10-c023-smpl_proc_v3
           ST2=$c/sample_l128_vae_beta0.1_pose_l0.03_e10_c023.yaml; SP2=sample-l128-vae-beta0.1-pose-l0.03-e10-c023-smpl_proc_v3
         fi

  5. `pending()` becomes `pending() { done_pair $A $SA && done_pair $P2 $SP2 && return 1; return 0; }`
     (`done_pair` unchanged).
  6. Main loop: `while [ $pass -lt 2 ]; do` (2 passes, not 5: the budget allows no retries) with body

         pass=$((pass+1)); log "pass $pass"
         train $c/ae_l128_vae_beta0.3_pose_l0.03_e10.yaml $A
         d=$(latest $A); [ -n "$d" ] && [ -f "$d/run_info.json" ] && peak "$d"
         sample $c/sample_l128_vae_beta0.3_pose_l0.03_e10.yaml $A $SA
         train "$T2" $P2
         d=$(latest $P2); [ -n "$d" ] && [ -f "$d/run_info.json" ] && peak "$d"
         sample "$ST2" $P2 $SP2
         pending || break

     then unchanged: `done`, the `QUEUE_INCOMPLETE after $pass passes` line, and `log "QUEUE_DONE"`
     as the last line.
  Note for T010's test: the strings `$c/…_c023.yaml` and `$c/…beta0.2…yaml` appear only in the
  preflight `if` block, so the `\$c/` regex finds exactly the six names; the lines
  `train "$T2" $P2` and `sample "$ST2" $P2 $SP2` contain no `$c/`. Run `sh -n` on the file.
  Do not run the script.

## Stage 4 — campaign and results (lead / helper, after B1–B2 merged green)

- [x] C001 Pre-run checks (lead): `git status` clean; `git diff --stat
  c5d962c56b4cd3b60755ebf6ef6936be88a74632 HEAD -- src/ uv.lock pyproject.toml` (expect empty;
  record the output); `grep ANCHOR_OK data/headz022_anchor.ok`; the content-hash check (the
  queue's preflight line, run by hand: expect exit 0 against d3cc3594…); no process holds
  `data/smpl_queue.lock`; `ls runs | grep beta0.[23]` empty (fresh arms).
- [x] C002 Run the queue per plan.md "Campaign": ONE tracked background command, timeout
  7,200,000 ms (≈ 113 min expected). Keep the session active. Terminal lines: `QUEUE_DONE`,
  `QUEUE_INCOMPLETE …`, `MEMORY_STOP …`. If the task ends during B: report B INCOMPLETE; with
  operator approval run the identical command once more as a second tracked task (plan.md "If arm
  B cannot finish").
- [x] C003 Copy records to `docs/results/023-beta-up/` (file lists in plan.md "Results"; never
  checkpoints, never `assets/smpl/`), run the plan.md comparison snippet, write
  `docs/results/023-beta-up/README.md` (primary verdict line with counts, diff, sd; table C / B /
  A; secondary; dose-response; guard rails PASS / FAIL vs 84.4009 mm and 0.002189775; train KL
  vs 264.2; 021 bars descriptive; training-code and content-hash check results; limits;
  recommendation per spec Q8; expectation vs outcome; **ELI5**), append the roadmap bullet,
  tick C001–C003. `git status` must not list `assets/`, `runs/` or `data/`.

## Analyze (lead, 2026-12-09)

- A1 Coverage: FR-001..FR-003 → T011; FR-004 → T020; FR-005 → T010; FR-006 → rules above;
  FR-007 → C003 / T001; FR-008 → rules + C003. No gap.
- A2 Constants agree across spec / plan / tasks: β 0.3 / 0.2 / 0.1; λ 0.03; latent 128; seed 0;
  10 epochs; n 1024; 2 sd; control 211 / 1024; HELPS ≥ 249, HURTS ≤ 175; rails 84.4009 mm,
  0.002189775; KL 264.2; control commit c5d962c…; content hash d3cc3594….
- A3 Globs: `latest` uses `runs/<prefix>-2026*`; the prefixes `ae-l128-vae-beta0.3-…-e10-`,
  `…beta0.2…`, `…-e10-c023-…` and their sample prefixes are new and do not match the 022 runs
  in `runs/` (`ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-…` is not a prefix of
  `…-e10-c023-…` followed by `-2026`).
- A4 Budget: control measured 54 min train + 1.7 min sample (022 run_info); two arms ≈ 113 min
  + ≈ 1 min preflight in a 120 min task. A first, so A always completes in the first task unless
  it diverges.
- A5 No code change: the comparison uses `load_gen_entry` + `compare_prior` without a round
  trip (both accept `roundtrip_run=None`).
