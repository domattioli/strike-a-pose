# Tasks: Schedule and ambiguity

Input: [spec.md](spec.md), [plan.md](plan.md).

Rules for every implementer: write the tests first, run them red and note it; then the code and
files. Each batch ends green with

    uv run --locked ruff check .
    uv run --locked ruff format --check .
    uv run --locked pytest -q

(whole suite; 756 passed at `73698f3`, so expect 756 + the new tests). Never `uv sync`, never
add a dependency, never `git add -A`, never commit or push (the orchestrator commits). Never
commit or copy `assets/smpl/SMPL_NEUTRAL.npz`. Never touch `data/`, `assets/`, `runs/`. No heavy
compute: never start a training, baseline, probe, sample or `pose-errors` run on `smpl_proc_v3`,
and never run the queue (fixture runs inside pytest are fine). Run the test suite only when no
`strike-a-pose-train` process is running (`ps -eo cmd | grep [s]trike-a-pose`); if one is, stop
and ask the lead. Touch only the files the batch lists. Never edit anything under
`src/strike_a_pose/train/`, `uv.lock`, `pyproject.toml`, `scripts/`, existing configs, existing
tests or existing campaign scripts. House style: comments and docstrings cite "spec 028". Voice
in chat: caveman ultra (`/home/user/DomI/skills/caveman/SKILL.md`, section "Ultra level"); files
in normal English.

Abbreviations: `V3 = configs/smpl_proc_v3/`; `REF = V3/ae_l128_direct_ref026.yaml`;
`R_REC = docs/results/026-pose-limit/ae-l128-direct-ref026-smpl_proc_v3-20261220T055754Z`.

## Stage 0: design (designer)

- [x] T001 spec.md (why not the 026 row; what is measured; settled context; ambiguity
  definitions; one arm S30; analysis module; rules A0, S, A1, A2, A3, D3, D4; decision table;
  expectation; limits; designer doubts), plan.md, tasks.md.
- [ ] T002 Lead review of the rules and the designer doubts (before any code or result).

## Block B1: analysis module, CLI, tests (implementer; FR-001..FR-003)

Files: `src/strike_a_pose/eval/pose_errors.py` (new), `src/strike_a_pose/eval/cli.py`,
`tests/test_pose_errors.py` (new).

- [x] T010 Tests first: `tests/test_pose_errors.py`. Module docstring
  `"""Pose-error breakdown: mirror, views, axes, reproduction, CLI (spec 028 FR-001..FR-003)."""`.
  Constants as in `tests/test_train_pose_limit.py`: `ROOT`, `CFG = ROOT / "configs" /
  "ae_fixture.yaml"`, `FIXTURE`, `SPLIT = ROOT / "splits" / "smpl_fixture.json"` (train pose 1,
  val empty, test pose 0), `SMALL = {"channels": [4, 4, 4, 4, 4, 4], "latent_dim": 8}`; the
  autouse `_cwd` fixture. A `varied` fixture copied from that file, extended to patch **both**
  `trainer.load_split` and `strike_a_pose.eval.pose_errors.load_split` with the same noisy
  wrapper (seed 7 per call, so the trainer and the analysis see the same joints). A helper
  `_run(tmp_path, root="train", **kw)` = `run_training(load_config(CFG).with_overrides(
  run_root=str(tmp_path / root), split_file=str(SPLIT), epochs=2, eval_splits=["test"],
  figure_split="test", select_weights="final", pose_weight=0.03, score_train_pose=True, **SMALL,
  **kw))`. Tests (names exact):
  - `test_mirror_perm`: `MIRROR_PERM == (0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14, 13, 15,
    17, 16, 19, 18, 21, 20, 23, 22)`; it is an involution; for every i, the names of i and
    `MIRROR_PERM[i]` are equal after replacing `left_` / `right_` by `side_`; the six unpaired
    joints map to themselves; `mirror_perm(["pelvis", "left_hip"])` raises `ValueError`.
  - `test_mirror_and_swap`: on a random float64 `[5, 24, 3]` tensor `j`:
    `mirror_joints(mirror_joints(j))` equals `j`; `mirror_joints(j)[:, 1, 0] == -j[:, 2, 0]` and
    `[:, 1, 1:] == j[:, 2, 1:]`; `swap_labels(j)[:, 1] == j[:, 2]`; unpaired joint 15 keeps y and
    z and negates x under `mirror_joints`.
  - `test_joint_errors_match_mpjpe`: random float64 `p`, `t` `[7, 24, 3]` with different root
    offsets: `torch.equal(joint_errors(p, t).mean(1), metrics.mpjpe(p, t))`.
  - `test_breakdown_perfect_and_mirrored`: `t` = random root-relative `[16, 24, 3]` float64 (joint
    0 zero), `cam = torch.arange(16) % 8`, `names`, `yaw`, `rot` from the fixture manifest's
    cameras. With `p = t`: `plain_mm == 0`, `mirror_gain_mm == 0`, `flip_fraction == 0`, every
    view has 2 samples, `view_spread_mm == 0`. With `p = mirror_joints(t)`: `flip_fraction == 1`,
    `mirror_tolerant_mm == pytest.approx(0, abs=1e-9)`, `plain_mm == pytest.approx(
    mirror_distance_mm)`, `mirror_gain_mm == pytest.approx(plain_mm)`.
  - `test_axis_decomposition`: one sample, camera 0 with `rot` = identity, `t` zero, `p` zero
    except joint 5 = (0, 0, 0.012): `axis_oracle_mm["depth"] == pytest.approx(0)`,
    `axis_oracle_gain_mm["image_x"] == pytest.approx(0)` (same for `image_y`),
    `depth_excess_mm == pytest.approx(12 / 24)`, `axis_rms_mm["depth"] == pytest.approx(
    12 / 24 ** 0.5)`. Same with `rot` = rotation by 90 degrees about y that maps world x to
    camera z and `p` joint 5 = (0.012, 0, 0): the error lands in `depth` (excess 0.5 mm).
  - `test_view_groups`: `cam` with 3 samples in view 0 and 1 in each other view, errors chosen
    so view 0 is worst: `worst_view == names[0]`, `view_spread_mm` = its plain minus the
    smallest, `axis_minus_diagonal_mm` = mean of views at yaw 0 / 90 / 180 / 270 minus the mean of
    the others, `a2_noise_mm == pytest.approx(2.85 * max_sd / 1 ** 0.5)` (smallest view has
    1 sample; single-sample views have `sd_mm` None and are skipped).
  - `test_band_and_verdicts` (parametrized): `band(4.2, 4.2, 2.09, "U", "D") == "U"`,
    `band(2.09, …) == "D"`, `band(3.0, …) == "UNCLEAR"`; `verdicts` on hand-made split dicts:
    A0 `NO_RECORD` when every `recorded_mm` is None, `NOT_REPRODUCED` when one split is off by
    0.02, and then A1–A3 start with `NOT_APPLIED`; with A0 passing: mirror gain 4.2 →
    `MIRROR_MATERIAL`, 2.09 → `MIRROR_MINOR`; spread 8.4 → `VIEW_DEPENDENT`, 4.2 → `VIEW_FLAT`,
    6.0 → `UNCLEAR`; depth excess 4.2 → `DEPTH_MATERIAL`, 2.09 → `DEPTH_MINOR`; no test split →
    `NOT_APPLIED (no test split)`.
  - `test_run_reproduces_metrics` (`varied`): `d = _run(tmp_path)`;
    `out = run_pose_errors(d, run_root=tmp_path / "pe", run_name="pe")`. `pose_errors.json` has
    `complete` true; `verdicts.A0 == "REPRODUCED"`; for `test` and `train`: `recorded_mm` equals
    `metrics.json` `splits.test.pose_head.mpjpe_mm` / `train_fit.pose_head.mpjpe_mm`,
    `a0_exact` true, `samples == 8`, `poses == 1`, 8 entries in `by_view` with 1 sample each,
    24 entries in `by_joint` (keys = `SMPL24_JOINT_NAMES`) with `by_joint["pelvis"] == 0`;
    `source.epoch == 2`, `source.select_weights == "final"`; `definitions.mirror_perm ==
    list(MIRROR_PERM)`; `config.yaml` and `run_info.json` exist; no `pose_errors.json.tmp`.
  - `test_refusals` (`varied`): each raises `ConfigError` and leaves `tmp_path / "pe"` absent or
    empty: a run dir without `metrics.json` (copy of a finished run with it deleted); a run with
    `select_weights="best_val"` (train with that override and a val split written as in
    `tests/test_train_pose_limit.py::_cfg`); a run with `pose_weight=0` and `score_train_pose`
    false; `splits=("test", "bogus")`; `splits=("test", "test")`; `splits=()`; `splits=("val",)`
    on the committed fixture split (val has no samples).
  - `test_cli_pose_errors` (`varied`, `capsys`): `cli.main(["pose-errors", "--run-dir", str(d),
    "--run-root", str(tmp_path / "pe"), "--run-name", "pe"]) == 0`, output contains `wrote` and
    `A0 REPRODUCED`; `cli.main(["pose-errors", "--run-dir", str(tmp_path / "nope")]) == 2`.
  - `test_long_horizon_resume_equals_uninterrupted` (`varied`; the S30 premise): `_run` with
    `epochs=6` once in full, once with `stop_after_epoch=2` then `train.cli.main(["--resume",
    str(d)]) == 0`: `history.csv` rows equal except `epoch_s` (the `lr` column included, i.e. the
    cosine schedule over the 6-epoch horizon resumes exactly), and `metrics.json` `splits` and
    `train_fit` equal.
  - `test_training_code_untouched_028`: as `tests/test_fitted_prior.py::
    test_training_code_untouched` (skip if `d16a744` is not available), against `d16a744`, for
    `src/strike_a_pose/train`, `uv.lock`, `pyproject.toml`.
  Run `uv run --locked pytest -q tests/test_pose_errors.py` → red (note the count).
- [x] T011 Code per plan.md "Code" (`pose_errors.py`, `cli.py`). Then
  `uv run --locked pytest -q tests/test_pose_errors.py tests/test_eval_cli.py
  tests/test_fitted_prior.py tests/test_train_pose_limit.py` green.
- [x] T012 Green: the three commands at the top. Hand back: red count, final pass count, any
  line of plan.md not followed exactly and why.

## Block B2: config, file tests, queue (implementer; FR-004, FR-005)

Files (all new): `tests/test_sched028_files.py`, `V3/ae_l128_direct_e30.yaml`,
`docs/campaign-scripts/sched028_queue.sh`. Needs B1 (the queue preflight calls the subcommand).

- [x] T020 Tests first: `tests/test_sched028_files.py`, modelled on `tests/test_limit026_files.py`
  (same imports, `ROOT`, `V3`, `SHA`, autouse `_cwd`, helper `_key_lines`). Module docstring
  `"""Files of slice 028: S30 config and queue (spec 028 FR-004, FR-005)."""`. Constants:

      REF = V3 + "ae_l128_direct_ref026.yaml"
      S30 = V3 + "ae_l128_direct_e30.yaml"
      S30_RUN = "ae-l128-direct-e30-smpl_proc_v3"
      R_REC = "docs/results/026-pose-limit/ae-l128-direct-ref026-smpl_proc_v3-20261220T055754Z"
      D_HEAD = {0: 79.0611, 1: 79.5512, 2: 78.2811}
      QUEUE = "docs/campaign-scripts/sched028_queue.sh"

  Tests (names exact):
  - `test_s30_config`: `load_config(S30) == dataclasses.replace(load_config(REF),
    run_name=S30_RUN, epochs=30)`; also `seed == 0`, `variational is False`,
    `pose_weight == 10000.0`, `select_weights == "final"`, `early_stop is None`,
    `lr_schedule == "cosine"`, `score_train_pose is True`, `pose_head_hidden == (256, 256)`,
    `train_pose_fraction == 1.0`.
  - `test_s30_steps`: with `n` = train poses of `splits/smpl_proc_v3.json` (6,400) and 8 views:
    `math.ceil(n * 8 / 64) * 30 == 24000`.
  - `test_s30_differs_only_in_named_lines`: non-comment lines of `S30` and `REF` have the same
    keys in the same order; every line whose key is not `run_name` or `epochs` is byte-identical;
    the `epochs` line starts with `epochs: 30` and contains `spec 028`.
  - `test_reference_record`: `R_REC/metrics.json` has test head 79.0611, val head 81.5546,
    `train_fit.pose_head.mpjpe_mm` 68.8784, `train_fit.samples` 51200, `selection.weights`
    final at epoch 10, `training.steps` 8000; `R_REC/run_info.json` git commit
    `d16a744db6a91c44030e18c19af2f9223677cde7`, dirty false; `sum(D_HEAD.values()) / 3 ==
    pytest.approx(78.9645, abs=1e-4)`; `79.0611 - 68.8784 == pytest.approx(10.1827, abs=1e-9)`.
  - `test_run_name_prefixes_disjoint`: names `S30_RUN`, `ae-l128-direct-ref026-smpl_proc_v3`,
    `ae-l128-direct-poses50-smpl_proc_v3`, `ae-l128-direct-poses25-smpl_proc_v3`,
    `ae-l128-direct-head1024x3-smpl_proc_v3`, `ae-l128-direct-e10-seed{0,1,2}-smpl_proc_v3`,
    `pose-errors-ref026`, `pose-errors-e30`: no ordered pair (a, b), a ≠ b, with
    `b.startswith(a + "-2026")`.
  - `test_sched028_queue`: `sh -n` returncode 0; `log "QUEUE_DONE"` exactly once and the last
    non-blank line contains `QUEUE_DONE`; needles present: `data/smpl_queue.lock`, `SHA`,
    `data/headz022_anchor.ok`, `"R_REC=" + R_REC`, `TRAIN_BASE=d16a744`,
    `-- src/strike_a_pose/train uv.lock pyproject.toml`, `MemAvailable`, `MEM_NEED_MB=8192`,
    `memcheck "$2"`, `MEMORY_STOP`, `QUEUE_INCOMPLETE`, `assets/smpl/SMPL_NEUTRAL.npz`,
    `resume_tried`, `checkpoint.pt`, `runs/stale028`, `STALE`, `not counted as OOM`,
    `[s]trike-a-pose-train`, `[s]trike-a-pose-eval`, `strike-a-pose-eval pose-errors --run-dir`,
    `--run-name "$2"`, `pose_errors.json`, `pose-errors --help`, `10000.0`, `score_train_pose`;
    banned: `--reference-checkpoint`, `CTRL_RUN`, `143`, `MEM_LIMIT_MB`, `stale026`,
    `strike-a-pose-eval sample`, `strike-a-pose-eval baseline`, `c5d962c`; the set of
    `$c/<name>.yaml` names (regex `\$c/([A-Za-z0-9_.]+\.yaml)`) equals
    `{"ae_l128_direct_ref026.yaml", "ae_l128_direct_e30.yaml"}` and each exists under `V3`; after
    the line containing `pass=0`, first occurrences in order: `ae_l128_direct_ref026.yaml` <
    `errors $R $PER` < `ae_l128_direct_e30.yaml` < `errors $S $PES`; inside the text of the
    `train()` function (from `train() {` to the next line that is exactly `}`), the index of
    `runs/stale028` is below that of `memcheck "$2"`, which is below that of `resume_tried`;
    inside `errors()` (same delimiting), `pose_errors.json` comes before `memcheck "$2"`, which
    comes before `strike-a-pose-eval pose-errors`.
  Run `uv run --locked pytest -q tests/test_sched028_files.py` → red (note the count).
- [x] T021 The config per plan.md "Config".
- [x] T022 Queue per plan.md "Queue" (copy the full text; heredoc lines at column 0). Check by
  hand: `sh -n docs/campaign-scripts/sched028_queue.sh`. Do not run it.
- [x] T023 Green: the three commands at the top. Hand back as T012.

## Block C: campaign and write-up (lead's run agent, one owner)

- [x] C001 Preflight: `git status --short` empty on `028-schedule-ambiguity` at the block-B
  commit; `git diff --quiet d16a744 HEAD -- src/strike_a_pose/train uv.lock pyproject.toml` exit
  0; `free -m` available ≥ 8,192 MB; `flock -n data/smpl_queue.lock true` exit 0; no running
  `strike-a-pose-train` / `strike-a-pose-eval` process. Container state per
  `docs/reference/cloud-runbook.md` step 1 (warm: go on; rebooted: go on; fresh: steps 2–5
  first, the anchor included). Note whether `runs/ae-l128-direct-ref026-smpl_proc_v3-20261220T055754Z/checkpoint.pt`
  exists (if not, the queue retrains R: + ≈ 60 min, three tasks).
- [x] C002 `cp docs/campaign-scripts/sched028_queue.sh data/`; ONE tracked background Bash
  command (`run_in_background: true`, `timeout: 7200000`):
  `cd /home/user/strike-a-pose && sh data/sched028_queue.sh >> data/sched028_queue.log 2>&1`.
  Wait for the task notification (no foreground sleep; one short Monitor on the log to see the
  preflight and the analysis of R pass is enough). Run nothing else meanwhile. If the log's last
  line is not `QUEUE_DONE`, repeat C001's memory / lock / process checks and launch the same
  command again at once. At most four tasks; on `MEMORY_STOP` or a fourth task without
  `QUEUE_DONE`, stop and report to the lead. A `QUEUE_INCOMPLETE: MemAvailable` line: report to
  the lead, relaunch when memory is free.
- [x] C003 Copy per plan.md "Results" (never `.pt`). Run the plan.md "Results" script and the
  confirmations; keep the printed output for the README. Keep S30's and R's `checkpoint.pt` in
  `runs/` (ephemeral; the next slice may reuse them).
- [x] C004 `docs/results/028-schedule-ambiguity/README.md` per plan.md "Results": verdict lines
  (A0, S, A1, A2, A3), why this slice (departure from the 026 row), main table, ambiguity
  table, per-view table, per-joint line, D3, D4, the decision-table row that fired,
  implications for suspects 3–5, checks, run log (tasks, `STALE` lines, epoch_s, walls, peak
  RSS), limits, expectation vs outcome, **ELI5**.
- [x] C005 `specs/roadmap.md`: one dated bullet after the 027 bullet (slice, the operator's
  choice over the 026 row, S30 and the analysis, verdicts with numbers, next slice from the
  table, results path). `docs/reference/results-ledger.md`: a new "30 epochs, arm D (horizon
  comparison only)" group with S30 (not in the 10-epoch table), a "Schedule and ambiguity (028)"
  paragraph after the 027 one (verdicts, train fit, gap, mirror gain, view spread, depth
  excess), a regularity bullet if S is HORIZON_HELPS or AMB is YES. `docs/HANDOFF-2026-12-10.md`:
  section "6e. After 028" (5–8 lines: what ran, verdicts, tasks used, whether R had to be
  retrained, checkpoints in `runs/` ephemeral, tests at head). `.claude/handoffs/HANDOFF.md`:
  close the "next slice after 026" item.
- [x] C006 `git status --short` lists no `assets/`, `runs/` or `data/` path; hand back for the
  commit (message `028: results (S <v>; A1 <v>, A2 <v>, A3 <v>; A0 <v>)`).
