# Tasks: Direct regression

Input: [spec.md](spec.md), [plan.md](plan.md).

Rules for every implementer: write the tests first, run them red and note it; then the files.
Each batch ends green with

    uv run --locked ruff check .
    uv run --locked ruff format --check .
    uv run --locked pytest -q

(whole suite; 668 passed at `8eaf6af`, so expect 668 + the new tests). Never `uv sync`, never
add a dependency, never `git add -A`, never commit or push (the orchestrator commits). Never
commit or copy `assets/smpl/SMPL_NEUTRAL.npz`. Never touch `data/`, `assets/`, `runs/`. No heavy
compute: never start a training, baseline, probe or sample run, and never run the queue. Touch
only the files the batch lists. Never edit `src/`, `scripts/`, `uv.lock`, `pyproject.toml`,
existing configs, tests or campaign scripts. House style: comments cite "spec 025". Voice in
chat: caveman ultra (`/home/user/DomI/skills/caveman/SKILL.md`, section "Ultra level"); files in
normal English.

Abbreviations: `V3 = configs/smpl_proc_v3/`; control train file
`V3/ae_l128_vae_beta0.1_pose_l0.03_e10.yaml` (`CTRL`).

## Stage 0: design (orchestrator)

- [x] T001 spec.md (mechanism: λ 10,000 on a plain AE, no code change; arms D0–D2 and P; Q1–Q4;
  R1, R2, limits, roadmap meaning, expectation), plan.md, tasks.md. Control-reuse check at
  `8eaf6af`: `git diff --quiet c5d962c HEAD -- src/ uv.lock pyproject.toml` exit 0.

## Block B: configs, test, queue (Sonnet implementer; FR-001..FR-004)

Files (all new): `tests/test_direct025_files.py`,
`V3/ae_l128_direct_e10_seed0.yaml`, `V3/ae_l128_direct_e10_seed1.yaml`,
`V3/ae_l128_direct_e10_seed2.yaml`, `V3/ae_l128_pose_l0.03_e10.yaml`,
`docs/campaign-scripts/direct025_queue.sh`.

- [ ] T010 Tests first: `tests/test_direct025_files.py`, modelled on
  `tests/test_seed024_files.py` (same imports minus `load_sample`; same `ROOT`, `V3`, `CTRL`,
  `SHA`, autouse `_cwd`). Module docstring:
  `"""Files of slice 025: direct-regression and plain-AE configs, queue (spec 025 FR-001..FR-004)."""`
  Constants:

      CTRL_RUNS = {  # recorded control, seeds 0 / 1 / 2 (spec 025 "Settled context")
          0: "docs/results/022-head-on-z/ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T223100Z",
          1: "docs/results/024-seed-spread/ae-l128-vae-beta0.1-pose-l0.03-e10-seed1-smpl_proc_v3-20261210T004320Z",
          2: "docs/results/024-seed-spread/ae-l128-vae-beta0.1-pose-l0.03-e10-seed2-smpl_proc_v3-20261210T014437Z",
      }
      CTRL_HEAD = {0: 79.4009, 1: 81.0527, 2: 81.4862}
      D_ARMS = [(f"ae_l128_direct_e10_seed{s}.yaml", s, f"ae-l128-direct-e10-seed{s}-smpl_proc_v3") for s in (0, 1, 2)]
      P_FILE, P_RUN = "ae_l128_pose_l0.03_e10.yaml", "ae-l128-pose-l0.03-e10-smpl_proc_v3"
      NEW = {f for f, _, _ in D_ARMS} | {P_FILE}
      QUEUE = "docs/campaign-scripts/direct025_queue.sh"

  (Wrap long lines for ruff's line length; keep the values.) Tests:
  - `test_direct_config` (parametrized over `D_ARMS`): `load_config(V3 + f) ==
    dataclasses.replace(load_config(CTRL), seed=s, run_name=run, variational=False, beta=0.0,
    pose_weight=10000.0, select_weights="final")`; also `a.early_stop is None`,
    `a.pose_input == "mu"`, `(a.epochs, a.latent_dim, a.batch_size, a.lr) == (10, 128, 64, 0.001)`,
    `a.lr_schedule == "cosine"`, `a.weight_decay == 0.0`.
  - `test_plain_config`: `load_config(V3 + P_FILE) == dataclasses.replace(load_config(CTRL),
    run_name=P_RUN, variational=False, beta=0.0)`; `pose_weight == 0.03`, `seed == 0`,
    `select_weights == "best_val"`.
  - `test_configs_differ_only_in_named_lines` (parametrized over the four new files): read the
    new file and `CTRL` as text lines and drop lines that start with `#`. Every remaining line of
    the new file whose key (text before the first `:`) is not in
    `{"run_name", "seed", "variational", "beta", "pose_weight", "select_weights"}` equals the
    control's line for the same key, byte for byte (inline comments included). Both files have
    the same set of keys in the same order.
  - `test_control_unchanged`: `CTRL` loads with seed 0, β 0.1, `variational is True`,
    `pose_weight == 0.03`, run name `ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3`.
  - `test_control_records` (pins the pre-registered numbers): for each seed in `CTRL_RUNS`,
    `metrics.json` `splits.test.pose_head.mpjpe_mm == CTRL_HEAD[s]`, `selection.epoch == 10`,
    `run_info.json` `git.dirty is False`; seed 0's `git.commit ==
    "c5d962c56b4cd3b60755ebf6ef6936be88a74632"`; and
    `sum(CTRL_HEAD.values()) / 3 == pytest.approx(80.6466, abs=1e-4)`.
  - `test_run_name_prefixes_disjoint`: for the five run names (`D_ARMS` runs, `P_RUN`) plus
    the recorded names `ae-l128-pose-l0.03-smpl_proc_v3`, `ae-l128-pose-l0.03-seed1-smpl_proc_v3`,
    `ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3`: no ordered pair (a, b), a ≠ b, with
    `b.startswith(a + "-2026")` (the queue's `latest` glob `runs/<a>-2026*` would pick up b).
  - `test_direct025_queue`: `subprocess.run(["sh", "-n", QUEUE])` returncode 0; text contains
    `log "QUEUE_DONE"` exactly once and the last non-blank line contains `QUEUE_DONE`; needles
    present: `data/smpl_queue.lock`, `SHA`, `data/headz022_anchor.ok`,
    `"CTRL_RUN=" + CTRL_RUNS[0]`, `$CTRL_RUN/run_info.json`,
    `-- src/ uv.lock pyproject.toml`, `MemAvailable`, `MEMORY_STOP`, `QUEUE_INCOMPLETE`,
    `assets/smpl/SMPL_NEUTRAL.npz`, `resume_tried`, `10000.0`; banned substrings (no sampling,
    probe or round-trip command, no rerun arm): `strike-a-pose-eval`, `--reference-checkpoint`,
    `SEED0_RERUN`, `c024`; the set of `$c/<name>.yaml` names (regex
    `\$c/([A-Za-z0-9_.]+\.yaml)`) equals `NEW` and each exists under `V3`; order: the index of
    `ae_l128_direct_e10_seed0.yaml` < `…seed1…` < `…seed2…` < `ae_l128_pose_l0.03_e10.yaml`
    (first occurrence after the line containing `pass=0`).
  Run: `uv run --locked pytest -q tests/test_direct025_files.py` → fails (files missing). Note
  the count of failures in the hand-back.
- [ ] T011 The four configs per plan.md "Files" (copy `CTRL`, change only the named lines, the top
  comment and the inline comments of the changed lines). Values written exactly as
  `seed: 1`, `variational: false`, `beta: 0.0`, `pose_weight: 10000.0`, `select_weights: final`.
  The P file changes only `run_name`, `variational`, `beta` (and the top comment).
- [ ] T012 Queue `docs/campaign-scripts/direct025_queue.sh` per plan.md "Queue" (POSIX `sh`, as
  024's). Check by hand: `sh -n docs/campaign-scripts/direct025_queue.sh`. Do not run it.
- [ ] T013 Green: the three commands above. Hand back: files written, red count from T010, final
  pass count, and any line of plan.md you could not follow exactly.

## Block C: campaign and write-up (lead's run agent, one owner)

- [ ] C001 Preflight: `git status --short` empty on `025-direct-regression` at the commit with
  block B; `git diff --quiet c5d962c HEAD -- src/ uv.lock pyproject.toml` exit 0; `free -m`
  available ≥ 12,288 MB; `flock -n data/smpl_queue.lock true` exit 0; no running
  `strike-a-pose-train` process. Container state per `docs/reference/cloud-runbook.md` step 1
  (warm: go on; fresh: steps 2–5 first, the anchor included).
- [ ] C002 `cp docs/campaign-scripts/direct025_queue.sh data/`; ONE tracked background Bash command
  (`run_in_background: true`, `timeout: 7200000`):
  `cd /home/user/strike-a-pose && sh data/direct025_queue.sh >> data/direct025_queue.log 2>&1`.
  Wait with the task notification (no foreground sleep). If the log's last line is not
  `QUEUE_DONE`, repeat C001's memory / lock / process checks and launch the same command again.
  At most three tasks; on `MEMORY_STOP` or a third task without `QUEUE_DONE`, stop and report to
  the lead.
- [ ] C003 Copy each finished train run's `config.yaml history.csv metrics.json recon_val.png
  run_info.json` (never `.pt`) to `docs/results/025-direct-regression/`. Run the plan.md "Results"
  script and the listed confirmations, and keep its printed output for the README.
- [ ] C004 `docs/results/025-direct-regression/README.md` per plan.md "Results": verdict line,
  main table, R1 / R2 with numbers, descriptive extras, checks, run log (tasks, epoch_s, wall,
  peak RSS), limits, expectation vs outcome, roadmap meaning of the verdict that fired,
  **ELI5**.
- [ ] C005 `specs/roadmap.md`: append one dated bullet after the 024 bullet (slice, arms, D̄ vs
  C̄, verdict, P reading, results path). `docs/reference/results-ledger.md`: add the D and P rows
  to the 10-epoch table (columns that do not apply: "n/a"), a "Direct regression (025)" line
  under the seed-spread paragraph, and a regularity bullet only if R1 is not TIE.
  `docs/HANDOFF-2026-12-10.md`: add section "6b. After 025" (5–8 lines: what ran, verdict,
  tasks used, checkpoints in `runs/` are ephemeral, tests at head).
- [ ] C006 `git status --short` must list no `assets/`, `runs/` or `data/` path; then hand back to
  the orchestrator or lead for the commit (results commit message:
  `025: results (<verdict>, D mean <x> mm vs control 80.65 mm)`).
