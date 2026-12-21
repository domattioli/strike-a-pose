# Tasks: More poses again, at the long horizon

Input: [spec.md](spec.md), [plan.md](plan.md).

Rules for every implementer: write the tests first, run them red and note it; then the files.
The batch ends green with

    uv run --locked ruff check .
    uv run --locked ruff format --check .
    uv run --locked pytest -q

(whole suite; 820 passed at the 031 results commit, so expect 820 + the new tests). Never `uv
sync`, never add a dependency, never `git add -A`, never commit or push (the orchestrator
commits). Never commit or copy `assets/smpl/SMPL_NEUTRAL.npz`. Never touch `data/`, `assets/`,
`runs/`, `splits/`. No heavy compute: never start a training, generation, `extend-split`,
`check-superset` or `pose-errors` run on `smpl_proc_v3` / `v4` / `v5`, and never run the queue.
Run the test suite only when no `strike-a-pose-*` process and no queue is running (`ps -eo cmd |
grep -E "[s]trike-a-pose|[p]oses032_queue"`); if one is, stop and ask the lead. Touch only the
files listed. Never edit anything under `src/`, `uv.lock`, `pyproject.toml`, `scripts/`, existing
configs or existing campaign scripts; the only edit to an existing test is the pathspec of T013.
House style: comments and docstrings cite "spec 032". Voice in chat: caveman ultra
(`/home/user/DomI/skills/caveman/SKILL.md`, section "Ultra level"); files in normal English.

Abbreviations: `V4 = configs/smpl_proc_v4/`; `V5 = configs/smpl_proc_v5/`;
`P48 = V4/ae_l128_direct_p48.yaml`; `P48V5 = V5/ae_l128_direct_p48v5.yaml`;
`Q_REC = docs/results/030-long-run-v4/ae-l128-direct-p48-smpl_proc_v4-20261220T200253Z`;
`Q_PE = docs/results/030-long-run-v4/pose-errors-p48-20261221T021553Z`.

## Stage 0: design (designer)

- [x] T001 spec.md (question; what is measured; allowed comparisons; settled context incl. the
  pose-count arithmetic and the generation cost; feasibility findings with file:line incl. the
  train-fit and `pose-errors` memory; design decisions; rules R0, C0, X0, V, G, D1–D7; decision
  table; expectation; limits; designer doubts; ELI5), plan.md, tasks.md.
- [ ] T002 Lead review of the rules and the designer doubts (before any file or result).

## Block B: configs, file test, queue (implementer, test-first; FR-001 to FR-004)

Files: `tests/test_poses032_files.py` (new), `V5/generate.yaml` (new), `P48V5` (new),
`docs/campaign-scripts/poses032_queue.sh` (new), `tests/test_longrun030_files.py` (one
pathspec, T013).

- [x] T010 Tests first: `tests/test_poses032_files.py`, modelled on
  `tests/test_poses029_files.py` and `tests/test_loader031_files.py` (same imports plus
  `from strike_a_pose.datagen.config import load_config as load_gen`; `ROOT`, autouse `_cwd`,
  helpers `_key_lines`, `_body`, `_git_ok`). Module docstring
  `"""Files of slice 032: v5 generator config, P48v5 config and queue (spec 032 FR-001 to FR-004)."""`.
  Constants:

      V4 = "configs/smpl_proc_v4/"
      V5 = "configs/smpl_proc_v5/"
      GEN4, GEN5 = V4 + "generate.yaml", V5 + "generate.yaml"
      P48 = V4 + "ae_l128_direct_p48.yaml"
      P48V5 = V5 + "ae_l128_direct_p48v5.yaml"
      P48V5_RUN = "ae-l128-direct-p48v5-smpl_proc_v5"
      Q_REC = "docs/results/030-long-run-v4/ae-l128-direct-p48-smpl_proc_v4-20261220T200253Z"
      Q_PE = "docs/results/030-long-run-v4/pose-errors-p48-20261221T021553Z"
      V4_RAW = "ef5f74b8ffea376b026cfebba467ecd0946eabb5e2d06792cd87566352d7c08d"
      TRAIN_BASE = "5020624"
      QUEUE = "docs/campaign-scripts/poses032_queue.sh"
      PLAN = "specs/032-poses-v5/plan.md"

  Tests (names exact):
  - `test_generate_v5_config`: `load_gen(GEN5) == dataclasses.replace(load_gen(GEN4),
    dataset_name="smpl_proc_v5", num_poses=27200)`; non-comment lines of the two files have the
    same keys in the same order and are byte-identical except `dataset_name` and `num_poses`; the
    `num_poses` line starts with `num_poses: 27200` and contains `spec 032`.
  - `test_p48v5_config`: `load_config(P48V5) == dataclasses.replace(load_config(P48),
    run_name=P48V5_RUN, dataset_dir="data/generated/smpl_proc_v5",
    split_file="splits/smpl_proc_v5.json", epochs=15, train_images="disk")`; also
    `load_config(P48).train_images == "memory"`, `seed == 0`, `variational is False`,
    `context_pca_k is None`, `pose_weight == 10000.0`, `select_weights == "final"`,
    `early_stop is None`, `lr_schedule == "cosine"`, `score_train_pose is True`,
    `pose_head_hidden == (256, 256)`, `train_pose_fraction == 1.0`.
  - `test_p48v5_differs_only_in_named_lines`: the keys of `P48V5` are the keys of `P48` in the
    same order plus `train_images` last; every line whose key is not `run_name`, `dataset_dir`,
    `split_file`, `epochs` or `train_images` is byte-identical; the `epochs` line starts with
    `epochs: 15` and contains `spec 032`; the `train_images` line starts with
    `train_images: disk`.
  - `test_p48v5_steps`: from `splits/smpl_proc_v4.json`: `algorithm == "superset-v1"`, the union
    of the three pose lists is `set(range(14400))`, train 12,800, val 800, test 800 poses;
    `n = 12800 + (27200 - 14400) == 25600`; `math.ceil(n * 8 / 64) * 15 == 48000 ==
    math.ceil(12800 * 8 / 64) * 30`.
  - `test_reference_record`: `Q_REC/metrics.json` test head 53.1495, val head 54.646,
    `train_fit.pose_head.mpjpe_mm` 38.511, `train_fit.samples` 102400, `training.steps` 48000,
    `training.epochs` 30, `selection.weights` final at epoch 30, `dataset.manifest_sha256 ==
    V4_RAW`, `dataset.split_file_sha256` = SHA-256 of `splits/smpl_proc_v4.json`;
    `Q_REC/history.csv` 30 rows, last `train_pose` `"0.032865393"`; `Q_REC/run_info.json`
    `peak_rss_mb == 7593.2`, every session's git dirty false; `Q_PE/pose_errors.json` test
    `plain_mm` and `recorded_mm` 53.1495 with `a0_exact` true, train 38.511;
    `53.1495 - 38.511 == pytest.approx(14.6385, abs=1e-9)`.
  - `test_run_name_prefixes_disjoint`: names `P48V5_RUN`, `ae-l128-direct-p48-smpl_proc_v4`,
    `ae-l128-direct-p24-smpl_proc_v4`, `ae-l128-direct-p24disk-smpl_proc_v4`,
    `ae-l128-direct-p24mem1-smpl_proc_v4`, `ae-l128-direct-e30-smpl_proc_v3`, `pose-errors-p24`,
    `pose-errors-p24-on-v3`, `pose-errors-p24-repro030`, `pose-errors-p48`,
    `pose-errors-p48-on-v3`, `pose-errors-p48-repro032`, `pose-errors-p48v5`,
    `pose-errors-p48v5-on-v4`: no ordered pair (a, b), a ≠ b, with `b.startswith(a + "-2026")`.
  - `test_poses032_queue`: `sh -n` returncode 0; `log "QUEUE_DONE"` exactly once and the last
    non-blank line contains `QUEUE_DONE`; needles present: `data/smpl_queue.lock`,
    `MEM_NEED_MB=9728`, `DISK_NEED_MB=17408`, `MemAvailable`, `MEMORY_STOP`, `QUEUE_INCOMPLETE`,
    `STALE`, `not counted as OOM`, `runs/stale032`, `resume_tried`, `LAUNCH=`,
    `/proc/sys/kernel/random/boot_id)-$$`, `checkpoint.pt`, `[s]trike-a-pose-train`,
    `[s]trike-a-pose-eval`, `[s]trike-a-pose-data`, `data/headz022_anchor.ok`,
    `assets/smpl/SMPL_NEUTRAL.npz`, `"Q_REC=" + Q_REC`, `"V4_RAW=" + V4_RAW`,
    `"TRAIN_BASE=" + TRAIN_BASE`, `-- src/strike_a_pose/train uv.lock pyproject.toml`,
    `git ls-files --error-unmatch $SP4`, `gen $c4/generate.yaml $V4`,
    `gen $c5/generate.yaml $V5`, `--config $1 --seed 0`, `--overwrite`, `"complete": true`,
    `extend-split $V5 --base-split $SP4 --out $SP5`, `n==25600`, `*15==48000`,
    `check-superset --base-dir $V4 --base-split $SP4 --dir $V5 --split $SP5 --out $C0`,
    `C0=data/superset032.json`, `'"common_test": true'`, `data/superset032.override`,
    `PRR=pose-errors-p48-repro032`, `errors $Q $PRR --splits test val`, `53.1495`, `54.646`,
    `data/repro032.override`, `R0 not checked`, `errors $P $PEP --splits test val`,
    `--dataset-dir $V4 --split-file $SP4 --splits test val train`, `num_poses=27200`,
    `epochs=15`, `train_images="disk"`, `10000.0`, `score_train_pose`; banned: `stale029`,
    `stale030`, `stale031`, `superset029`, `superset030`, `TRAIN_BASE=d16a744`,
    `MEM_NEED_MB=10752`, `--split-file $SP5`, `strike-a-pose-eval sample`,
    `strike-a-pose-eval baseline`, `rm -rf`, `--force`, `[ "$(cat "$d/resume_tried")" = "$bid" ]`;
    no line runs `pose-errors` on v5's train split (no line contains both `$PEP` and `train`);
    the set of `$c4/<name>.yaml` names (regex `\$c4/([A-Za-z0-9_.]+\.yaml)`) equals
    `{"generate.yaml"}` and of `$c5/<name>.yaml` names equals `{"generate.yaml",
    "ae_l128_direct_p48v5.yaml"}`, each existing under `V4` / `V5`; after the line containing
    `pass=0`, first occurrences in order: `gen $c4/generate.yaml $V4` < line `pin4` < line `r0` <
    `gen $c5/generate.yaml $V5` < line `split5` < line `pin5` < line `c0` <
    `ae_l128_direct_p48v5.yaml` < `errors $P $PEP` < `errors $P $PEX`; inside `train()`,
    `runs/stale032` < `memcheck "$2"` < `resume_tried`; inside `errors()`, `pose_errors.json` <
    `memcheck "$r"` < `strike-a-pose-eval pose-errors`; inside `c0()`, `memcheck` <
    `check-superset` < `'"common_test": true'` < `superset032.override` < the last `exit 1`;
    inside `r0()`, `checkpoint.pt` < `V4_RAW` < `errors $Q $PRR` < `53.1495` <
    `repro032.override` < the last `exit 1`; inside `gen()`, `"complete": true` < `memcheck` <
    `--overwrite`; inside `split5()`, `memcheck` < `extend-split`.
  - `test_queue_matches_plan`: as in `tests/test_loader031_files.py`, with `PLAN`: the queue file
    equals the plan's text from `    #!/bin/sh` to `    log "QUEUE_DONE"` with the 4-space
    Markdown indent removed (blank lines stay blank).
  - `test_no_code_change_032`: skip if `git cat-file -e edccea5` fails; else `git diff --quiet
    edccea5 -- src/ uv.lock pyproject.toml splits/ ":(exclude)splits/smpl_proc_v5.json"`
    returncode 0; and (skip if `TRAIN_BASE` is not available) `git diff --quiet 5020624 --
    src/strike_a_pose/train uv.lock pyproject.toml` returncode 0.
  Run `uv run --locked pytest -q tests/test_poses032_files.py` → red (note the count).
- [x] T011 `V5/generate.yaml` and `P48V5` per plan.md "Configs".
- [x] T012 Queue per plan.md "Queue" (copy the full text; heredoc lines at column 0). Check by
  hand: `sh -n docs/campaign-scripts/poses032_queue.sh`. Do not run it.
- [x] T013 `tests/test_longrun030_files.py::test_no_code_change_030`: add the pathspec of
  plan.md "Existing test", nothing else.
- [x] T014 Green: the three commands at the top. Also `git diff --quiet edccea5 -- src/ uv.lock
  pyproject.toml` exit 0. Hand back: red count, final pass count, any line of plan.md not
  followed exactly and why. The orchestrator commits block B (`032: block B (v5 configs, queue,
  files test)`).

## Block C: campaign and write-up (lead's run agent, one owner)

- [ ] C001 Preflight: `git status --short` empty on `032-poses-v5` at the block-B commit; `git
  diff --quiet 5020624 HEAD -- src/strike_a_pose/train uv.lock pyproject.toml` exit 0; `free -m`
  available ≥ 9,728 MB; `df -h .` ≥ 17 GB free; `flock -n data/smpl_queue.lock true` exit 0; no
  running `strike-a-pose-*` process or queue. Container state per
  `docs/reference/cloud-runbook.md` step 1 (warm or rebooted: go on; fresh: steps 2–5 first, in
  a task of their own). Note whether
  `runs/ae-l128-direct-p48-smpl_proc_v4-20261220T200253Z/checkpoint.pt` and
  `data/generated/smpl_proc_v4/manifest.json` exist (checkpoint gone: R0 "not checked"; v4 gone:
  the queue regenerates it, +35 min).
- [ ] C002 `cp docs/campaign-scripts/poses032_queue.sh data/`; ONE tracked background Bash
  command (`run_in_background: true`, `timeout: 7200000`):
  `cd /home/user/strike-a-pose && sh data/poses032_queue.sh >> data/poses032_queue.log 2>&1`.
  Wait for the task notification (no foreground sleep; one short Monitor on the log to see the
  preflight, R0 and the generation start is enough). Run nothing else meanwhile. After task 1:
  if `splits/smpl_proc_v5.json` exists and `data/superset032.json` says `"common_test": true`,
  hand back for the split commit (plan.md "Run"). If the log's last line is not `QUEUE_DONE`,
  repeat C001's memory / disk / lock / process checks (`git status --short` may list only the
  split file until it is committed) and launch the same command again at once.
  `QUEUE_INCOMPLETE: R0 NOT_REPRODUCED` or `C0 NOT_COMMON`: stop and report to the lead with the
  file named in the line; relaunch only after the lead's ruling. At most six tasks; on
  `MEMORY_STOP` or a sixth task without `QUEUE_DONE`, stop and report to the lead. A
  `QUEUE_INCOMPLETE: MemAvailable` line: report to the lead, relaunch when memory is free.
- [ ] C003 Copy per plan.md "Results" (never `.pt`, never `train_images.u8`;
  `data/superset032.json` as `superset_check.json`). Run the plan.md "Results" script and the
  confirmations (nothing else running); keep the printed output for the README. Keep P48v5's and
  P48's run dirs in `runs/` (ephemeral). Keep `data/generated/smpl_proc_v5/` (never committed;
  about 4.8 GB).
- [ ] C004 `docs/results/032-poses-v5/README.md` per plan.md "Results": verdict lines (R0, C0,
  X0, V, G), what ran, main table, D1, D2, D3, D4 table, D5, D6 grid, D7 table, the
  decision-table row that fired, what it says, checks, run log, limits, expectation vs outcome,
  **ELI5**.
- [ ] C005 `specs/roadmap.md`: one dated bullet after the 031 bullet (slice, the second half of
  the operator's "Loader, then more poses" with the lead's equal-step ruling, v5 as a superset,
  verdicts with numbers, next slice from the table, results path).
  `docs/reference/results-ledger.md` per plan.md "Results". `docs/HANDOFF-2026-12-10.md`:
  section "6i. After 032" (5–8 lines: what ran, verdicts, tasks used, resumes, `smpl_proc_v5`
  in `data/` and how to regenerate it, checkpoints in `runs/` ephemeral, tests at head).
  `.claude/handoffs/HANDOFF.md`: close the "Slice 032 v5 superset" item.
- [ ] C006 `git status --short` lists no `assets/`, `runs/` or `data/` path (and lists
  `splits/smpl_proc_v5.json` only if it was not committed mid-run); hand back for the commit
  (message `032: results (V <v>, G <v>; R0 <v>, C0 <v>)`).
