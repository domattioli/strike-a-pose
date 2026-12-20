# Tasks: Long run on more poses

Input: [spec.md](spec.md), [plan.md](plan.md).

Rules for every implementer: write the tests first, run them red and note it; then the files.
The batch ends green with

    uv run --locked ruff check .
    uv run --locked ruff format --check .
    uv run --locked pytest -q

(whole suite; 797 passed at `61946c8`, so expect 797 + the new tests). Never `uv sync`, never add
a dependency, never `git add -A`, never commit or push (the orchestrator commits). Never commit or
copy `assets/smpl/SMPL_NEUTRAL.npz`. Never touch `data/`, `assets/`, `runs/`, `splits/`. No heavy
compute: never start a training, generation, `check-superset` or `pose-errors` run on
`smpl_proc_v3` / `v4`, and never run the queue. Run the test suite only when no `strike-a-pose-*`
process is running (`ps -eo cmd | grep [s]trike-a-pose`); if one is, stop and ask the lead. Touch
only the files listed. Never edit anything under `src/`, `uv.lock`, `pyproject.toml`, `scripts/`,
existing configs, existing tests or existing campaign scripts. House style: comments and
docstrings cite "spec 030". Voice in chat: caveman ultra
(`/home/user/DomI/skills/caveman/SKILL.md`, section "Ultra level"); files in normal English.

Abbreviations: `V4 = configs/smpl_proc_v4/`; `P24 = V4/ae_l128_direct_p24.yaml`;
`P48 = V4/ae_l128_direct_p48.yaml`;
`Q_REC = docs/results/029-more-poses/ae-l128-direct-p24-smpl_proc_v4-20261220T155809Z`;
`Q_PE = docs/results/029-more-poses/pose-errors-p24-20261220T191317Z`.

## Stage 0: design (designer)

- [x] T001 spec.md (question; allowed comparisons; settled context; design decisions incl. R0,
  C0 rerun, resume guard per launch, measured memory guard; rules C0, R0, X0, H, G, D1–D5;
  decision table; expectation; limits; designer doubts), plan.md, tasks.md.
- [ ] T002 Lead review of the rules and the designer doubts (before any file or result).

## Block B: config, file test, queue (implementer, test-first; FR-001, FR-002, FR-003, FR-004)

Files (all new): `tests/test_longrun030_files.py`, `P48`,
`docs/campaign-scripts/longrun030_queue.sh`.

- [x] T010 Tests first: `tests/test_longrun030_files.py`, modelled on
  `tests/test_poses029_files.py` (same imports minus `load_gen`; `ROOT`, autouse `_cwd`, helpers
  `_key_lines` and `_body`). Module docstring
  `"""Files of slice 030: P48 config and queue (spec 030 FR-001, FR-002, FR-003)."""`. Constants:

      V4 = "configs/smpl_proc_v4/"
      P24 = V4 + "ae_l128_direct_p24.yaml"
      P48 = V4 + "ae_l128_direct_p48.yaml"
      P48_RUN = "ae-l128-direct-p48-smpl_proc_v4"
      Q_REC = "docs/results/029-more-poses/ae-l128-direct-p24-smpl_proc_v4-20261220T155809Z"
      Q_PE = "docs/results/029-more-poses/pose-errors-p24-20261220T191317Z"
      V4_RAW = "ef5f74b8ffea376b026cfebba467ecd0946eabb5e2d06792cd87566352d7c08d"
      QUEUE = "docs/campaign-scripts/longrun030_queue.sh"
      PLAN = "specs/030-long-run-v4/plan.md"

  Tests (names exact):
  - `test_p48_config`: `load_config(P48) == dataclasses.replace(load_config(P24),
    run_name=P48_RUN, epochs=30)`; also `seed == 0`, `variational is False`, `pose_weight ==
    10000.0`, `select_weights == "final"`, `early_stop is None`, `lr_schedule == "cosine"`,
    `score_train_pose is True`, `pose_head_hidden == (256, 256)`, `train_pose_fraction == 1.0`,
    `dataset_dir == "data/generated/smpl_proc_v4"`, `split_file == "splits/smpl_proc_v4.json"`.
  - `test_p48_differs_only_in_named_lines`: same keys in the same order as `P24`; every line
    whose key is not `run_name` or `epochs` is byte-identical; the `epochs` line starts with
    `epochs: 30` and contains `spec 030`.
  - `test_p48_steps`: from `splits/smpl_proc_v4.json`: train 12,800 poses and 102,400 samples,
    val and test 800 poses each, `algorithm == "superset-v1"`; `math.ceil(102400 / 64) * 30 ==
    48000 == 2 * math.ceil(102400 / 64) * 15`.
  - `test_reference_record`: `Q_REC/metrics.json` test head 58.1753, val head 59.9739,
    `train_fit.pose_head.mpjpe_mm` 48.9917, `train_fit.samples` 102400, `training.steps` 24000,
    `training.epochs` 15, `selection.weights` final at epoch 15, `dataset.manifest_sha256 ==
    V4_RAW`, `dataset.split_file_sha256` = SHA-256 of `splits/smpl_proc_v4.json`;
    `Q_REC/run_info.json` `peak_rss_mb == 7436.6`, every session's git dirty false;
    `Q_PE/pose_errors.json` test `plain_mm` and `recorded_mm` 58.1753 with `a0_exact` true, train
    48.9917; `58.1753 - 48.9917 == pytest.approx(9.1836, abs=1e-9)`.
  - `test_run_name_prefixes_disjoint`: names `P48_RUN`, `ae-l128-direct-p24-smpl_proc_v4`,
    `ae-l128-direct-e30-smpl_proc_v3`, `ae-l128-direct-ref026-smpl_proc_v3`,
    `pose-errors-p24`, `pose-errors-p24-on-v3`, `pose-errors-p24-repro030`, `pose-errors-p48`,
    `pose-errors-p48-on-v3`, `pose-errors-e30`, `pose-errors-e30-on-v4`: no ordered pair (a, b),
    a ≠ b, with `b.startswith(a + "-2026")`.
  - `test_longrun030_queue`: `sh -n` returncode 0; `log "QUEUE_DONE"` exactly once and the last
    non-blank line contains `QUEUE_DONE`; needles present: `data/smpl_queue.lock`,
    `CONTENT_SHA=d3cc3594061d300552d9050f250bbd1c3bdbe5fc113033160d42d0c4a27b88f7`,
    `V4_RAW=` + `V4_RAW`, `"Q_REC=" + Q_REC`, `TRAIN_BASE=d16a744`,
    `-- src/strike_a_pose/train uv.lock pyproject.toml`, `data/headz022_anchor.ok`,
    `MemAvailable`, `MEM_NEED_MB=9728`, `DISK_NEED_MB=`, `MEMORY_STOP`, `QUEUE_INCOMPLETE`,
    `STALE`, `not counted as OOM`, `assets/smpl/SMPL_NEUTRAL.npz`, `resume_tried`, `LAUNCH=`,
    `/proc/sys/kernel/random/boot_id)-$$`, `checkpoint.pt`, `runs/stale030`,
    `[s]trike-a-pose-train`, `[s]trike-a-pose-eval`, `[s]trike-a-pose-data`,
    `--config $c4/generate.yaml --seed 0`, `--overwrite`, `"complete": true`, `n==12800`,
    `*30==48000`, `check-superset --base-dir $V3 --base-split $SP3 --dir $V4 --split $SP4 --out
    $C0`, `C0=data/superset030.json`, `'"common_test": true'`, `data/superset030.override`,
    `PRR=pose-errors-p24-repro030`, `errors $Q $PRR --splits test val`, `58.1753`, `59.9739`,
    `data/repro030.override`, `R0 not checked`, `--dataset-dir $V3 --split-file $SP3 --splits test
    val train`, `git ls-files --error-unmatch $SP4`, `epochs=30`, `10000.0`, `score_train_pose`;
    banned: `stale029`, `superset029`, `MEM_NEED_MB=10752`, `extend-split $V4`,
    `strike-a-pose-eval sample`, `strike-a-pose-eval baseline`, `rm -rf`, `--force`,
    `[ "$(cat "$d/resume_tried")" = "$bid" ]`; the set of `$c4/<name>.yaml` names (regex
    `\$c4/([A-Za-z0-9_.]+\.yaml)`) equals `{"generate.yaml", "ae_l128_direct_p48.yaml"}` and each
    exists under `V4`; after the line containing `pass=0`, first occurrences in order: line `gen` <
    line `pin4` < line `c0` < line `r0` < `ae_l128_direct_p48.yaml` < `errors $P $PEP` <
    `errors $P $PEX`; inside `train()`, `runs/stale030` < `memcheck "$2"` < `resume_tried`; inside
    `errors()`, `pose_errors.json` < `memcheck "$r"` < `strike-a-pose-eval pose-errors`; inside
    `c0()`, `memcheck` < `check-superset` < `'"common_test": true'` < `superset030.override` <
    the last `exit 1`; inside `r0()`, `checkpoint.pt` < `V4_RAW` < `errors $Q $PRR` < `58.1753` <
    `repro030.override` < the last `exit 1`; inside `gen()`, `"complete": true` < `memcheck` <
    `--overwrite`.
  - `test_queue_matches_plan`: as in `tests/test_poses029_files.py`, with `PLAN`: the queue file
    equals the plan's text from `    #!/bin/sh` to `    log "QUEUE_DONE"` with the 4-space
    Markdown indent removed (blank lines stay blank).
  - `test_no_code_change_030`: skip if `git cat-file -e 61946c8` fails; else `git diff --quiet
    61946c8 -- src/ uv.lock pyproject.toml splits/` returncode 0, and (skip if `d16a744` is not
    available) `git diff --quiet d16a744 -- src/strike_a_pose/train uv.lock pyproject.toml`
    returncode 0.
  Run `uv run --locked pytest -q tests/test_longrun030_files.py` → red (note the count).
- [x] T011 `P48` per plan.md "Config".
- [x] T012 Queue per plan.md "Queue" (copy the full text; heredoc lines at column 0). Check by
  hand: `sh -n docs/campaign-scripts/longrun030_queue.sh`. Do not run it.
- [x] T013 Green: the three commands at the top. Hand back: red count, final pass count, any line
  of plan.md not followed exactly and why.

## Block C: campaign and write-up (lead's run agent, one owner)

- [ ] C001 Preflight: `git status --short` empty on `030-long-run-v4` at the block-B commit;
  `git diff --quiet d16a744 HEAD -- src/strike_a_pose/train uv.lock pyproject.toml` exit 0;
  `free -m` available ≥ 9,728 MB; `df -h .` ≥ 4 GB free; `flock -n data/smpl_queue.lock true`
  exit 0; no running `strike-a-pose-*` process. Container state per
  `docs/reference/cloud-runbook.md` step 1 (warm or rebooted: go on; fresh: steps 2–5 first, in a
  task of their own). Note whether `runs/ae-l128-direct-p24-smpl_proc_v4-20261220T155809Z/checkpoint.pt`
  and `data/generated/smpl_proc_v4/manifest.json` exist (if the checkpoint is gone, R0 is "not
  checked"; if v4 is gone, the queue regenerates it).
- [ ] C002 `cp docs/campaign-scripts/longrun030_queue.sh data/`; ONE tracked background Bash
  command (`run_in_background: true`, `timeout: 7200000`):
  `cd /home/user/strike-a-pose && sh data/longrun030_queue.sh >> data/longrun030_queue.log 2>&1`.
  Wait for the task notification (no foreground sleep; one short Monitor on the log to see the
  preflight, C0 and R0 pass is enough). Run nothing else meanwhile. If the log's last line is not
  `QUEUE_DONE`, repeat C001's memory / lock / process checks and launch the same command again at
  once. `QUEUE_INCOMPLETE: C0 NOT_COMMON` or `R0 NOT_REPRODUCED`: stop and report to the lead
  with the file named in the line; relaunch only after the lead's ruling. At most five tasks; on
  `MEMORY_STOP` or a fifth task without `QUEUE_DONE`, stop and report to the lead. A
  `QUEUE_INCOMPLETE: MemAvailable` line: report to the lead, relaunch when memory is free.
- [ ] C003 Copy per plan.md "Results" (never `.pt`; `data/superset030.json` as
  `superset_check.json`). Run the plan.md "Results" script and the confirmations; keep the printed
  output for the README. Keep P48's and P24's checkpoints in `runs/` (ephemeral).
- [ ] C004 `docs/results/030-long-run-v4/README.md` per plan.md "Results": verdict lines (C0, R0,
  X0, H, G), what ran, main table, D1, D2, D3 table, D4, D5 2 × 2 table, the decision-table row
  that fired, what it says, checks, run log, limits, expectation vs outcome, **ELI5**.
- [ ] C005 `specs/roadmap.md`: one dated bullet after the 029 bullet (slice, the fired 029 row
  run as written, verdicts with numbers, next slice from the table, results path).
  `docs/reference/results-ledger.md` per plan.md "Results". `docs/HANDOFF-2026-12-10.md`: section
  "6g. After 030" (5–8 lines: what ran, verdicts, tasks used, resumes, checkpoints in `runs/`
  ephemeral, tests at head). `.claude/handoffs/HANDOFF.md`: close the "next slice after 029"
  item; if four or more chained tasks worked, update the "60-epoch experiment" blocked item with
  that evidence.
- [ ] C006 `git status --short` lists no `assets/`, `runs/` or `data/` path; hand back for the
  commit (message `030: results (H <v>, G <v>; C0 <v>, R0 <v>)`).
