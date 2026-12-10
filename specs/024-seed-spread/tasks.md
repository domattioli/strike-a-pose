# Tasks: Seed spread

Input: [spec.md](spec.md), [plan.md](plan.md). Rules for every implementer: tests first, run
them red and note it; then the files; each batch ends green with

    uv run --locked ruff check .
    uv run --locked ruff format --check .
    uv run --locked pytest -q

(whole suite). Never `uv sync`, never add a dependency, never `git add -A`, never commit or push
(the orchestrator commits). Never commit or copy `assets/smpl/SMPL_NEUTRAL.npz`. Never touch
`data/`, `assets/`, `runs/`. No heavy compute: never start a training, baseline, probe or sample
run, never run the queue. Touch only the files the batch lists; never edit `src/`, `scripts/`,
existing configs, tests or campaign scripts. House style: comments cite "spec 024".

Abbreviations: `V3 = configs/smpl_proc_v3/`; control train file
`V3/ae_l128_vae_beta0.1_pose_l0.03_e10.yaml`; control sample file
`V3/sample_l128_vae_beta0.1_pose_l0.03_e10.yaml`.

## Stage 0 — design (orchestrator)

- [x] T001 spec.md (seed effects confirmed from the code, Q1–Q3, P1, R1, R2, limits,
  expectation), plan.md, tasks.md; handoff section 2 rule 4 (role structure). Seed-0 reuse check
  at `03e3652`: `git diff --quiet c5d962c HEAD -- src/ uv.lock pyproject.toml` exit 0.

## Batch B1 — tests, configs, queue (FR-001..FR-005)

Files: `tests/test_seed024_files.py`, six configs, `docs/campaign-scripts/seed024_queue.sh` (all new).

- [ ] T010 Tests first, `tests/test_seed024_files.py`, modelled on `tests/test_beta023_files.py`
  (same imports, `ROOT`, `V3`, autouse `_cwd`). `ARMS` = (train file, sample file, seed, train
  run_name, sample run_name) for `_seed1` (1), `_seed2` (2), `_c024` (0). Tests:
  - `test_arm_train_config` (parametrized): `load_config(V3 + train) ==
    dataclasses.replace(load_config(CTRL), seed=seed, run_name=run)`; β 0.1, 10 epochs,
    latent 128, λ 0.03, `variational`, `early_stop is None`, `pose_input == "mu"`.
  - `test_control_unchanged`: control seed 0, β 0.1, its run name.
  - `test_arm_sample_config` (parametrized): run name, checkpoint placeholder
    `runs/{run}-YYYYmmddTHHMMSSZ/best.pt`, no reference checkpoint, `(n_samples, seed,
    recon_split) == (1024, 0, "val")`, equal to the control sample config up to run name and
    checkpoint.
  - `test_control_record_commit`: the seed-0 record's `run_info.json` commit `c5d962c5…`, dirty
    false.
  - `test_seed024_queue`: `sh -n` passes; one `QUEUE_DONE`, on the last non-blank line;
    needles (lock, content SHA, anchor marker, control `run_info.json`, `-- src/ uv.lock
    pyproject.toml`, `SEED0_RERUN`, SMPL path); banned (`--reference-checkpoint`, probe, round
    trip); every `$c/*.yaml` named exists and the set equals the six files; order train seed1 <
    sample seed1 < train seed2 < sample seed2 < train c024.
- [ ] T011 Six configs per plan.md "Files" (copy the control files; change only `seed` /
  `run_name` / checkpoint placeholder and the top comment).
- [ ] T012 Queue per plan.md "Queue".

## Campaign (orchestrator, one owner)

- [ ] C001 Memory and lock check; copy the queue to `data/`; ONE tracked background task;
  second task only if the first ends `QUEUE_INCOMPLETE` from the time cap.
- [ ] C002 Copy records to `docs/results/024-seed-spread/` (no `.pt`); compute per plan.md
  "Results"; check seeds in each `config.yaml` and `run_info.json` git state.
- [ ] C003 README (P1 table, R1, R2, checks, limits, expectation vs outcome, **ELI5**); roadmap
  bullet; results ledger; handoff "after 024" note. `git status` must not list `assets/`,
  `runs/` or `data/`.
