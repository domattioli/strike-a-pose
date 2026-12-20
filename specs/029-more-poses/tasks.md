# Tasks: More poses

Input: [spec.md](spec.md), [plan.md](plan.md).

Rules for every implementer: write the tests first, run them red and note it; then the code and
files. Each batch ends green with

    uv run --locked ruff check .
    uv run --locked ruff format --check .
    uv run --locked pytest -q

(whole suite; 775 passed at `9c9ece1`, so expect 775 + the new tests). Never `uv sync`, never
add a dependency, never `git add -A`, never commit or push (the orchestrator commits). Never
commit or copy `assets/smpl/SMPL_NEUTRAL.npz`. Never touch `data/`, `assets/`, `runs/`,
`splits/`. No heavy compute: never generate a dataset outside pytest's `tmp_path`, never start a
training, baseline, probe, sample or `pose-errors` run on `smpl_proc_v3` / `v4`, and never run
the queue (fixture runs inside pytest are fine). Run the test suite only when no
`strike-a-pose-*` process is running (`ps -eo cmd | grep [s]trike-a-pose`); if one is, stop and
ask the lead. Touch only the files the batch lists. Never edit anything under
`src/strike_a_pose/train/`, `uv.lock`, `pyproject.toml`, `scripts/`, existing configs, existing
tests, existing campaign scripts, or existing functions of `src/strike_a_pose/data/`. House
style: comments and docstrings cite "spec 029". Voice in chat: caveman ultra
(`/home/user/DomI/skills/caveman/SKILL.md`, section "Ultra level"); files in normal English.

Abbreviations: `V3 = configs/smpl_proc_v3/`; `V4 = configs/smpl_proc_v4/`;
`S30 = V3/ae_l128_direct_e30.yaml`; `S_REC = docs/results/028-schedule-ambiguity/ae-l128-direct-e30-smpl_proc_v3-20261220T112428Z`;
`S_PE = docs/results/028-schedule-ambiguity/pose-errors-e30-20261220T144400Z`.

## Stage 0: design (designer)

- [x] T001 spec.md (why not the 028 row; what is measured; settled context incl. the sampler
  prefix check and the memory bound; design decisions: equal steps, superset split, 14,400
  poses, no training-code change; rules C0, X0, V, G, D1–D4; decision table; expectation;
  limits; designer doubts), plan.md, tasks.md.
- [ ] T002 Lead review of the rules and the designer doubts (before any code or result); the
  operator confirms doubt 1 (equal steps instead of 30 epochs) if the lead wants it put to them.

## Block B1: superset module, data subcommands, tests (implementer; FR-001, FR-002, FR-004)

Files: `src/strike_a_pose/data/superset.py` (new), `src/strike_a_pose/datagen/cli.py`,
`tests/test_superset.py` (new).

- [x] T010 Tests first: `tests/test_superset.py`. Module docstring
  `"""Superset split and check: prefix property, extend_split, C0 report, CLI (spec 029 FR-001, FR-002)."""`.
  Helper `_gen(tmp_path, npz, name, n, seed=0, focal=80.0)` = `generate_dataset(config_from_dict({
  "dataset_name": name, "pose_source": "procedural", "output_root": str(tmp_path / "gen"),
  "smpl_model_path": str(npz), "num_poses": n, "image": {"height": 64, "width": 48},
  "camera_ring": {"count": 8, "distance_m": 3.5, "height_m": 0.0, "focal_px": focal}}), seed)`
  (`config_from_dict` from `strike_a_pose.datagen.config`; fixture `synthetic_smpl_npz` from
  `tests/conftest.py`). Base = `_gen(…, "base", 4)` with split `make_split(load_manifest(base), 0,
  (0.5, 0.25, 0.25))` written to `tmp_path / "base.json"`; ext = `_gen(…, "ext", 6)`. Tests
  (names exact):
  - `test_sampler_prefix`: for (n, k) in ((12, 5), (40, 17), (8001, 3)):
    `sample_procedural_poses(n, 0)[:k] == sample_procedural_poses(k, 0)`; same for seed 3 and
    the `armsdown-v1` table with (12, 5).
  - `test_extend_split`: `s = extend_split(base_split, load_manifest(ext))`: `algorithm ==
    "superset-v1"`, `split_version == 2`, val and test lists equal the base's, `train ==
    sorted(base train + [4, 5])`, `manifest_content_sha256 == manifest_content_sha256(ext
    manifest)`, `seed == 0`, `counts` per split = poses × 8 samples, fractions sum to 1 within
    1e-12. Written with `write_split` and read with `load_split`: `check_split_for(…)` on ext is
    `[]`; `PoseImageDataset(ext, split="test", split_file=…).sample_ids ==
    PoseImageDataset(base, split="test", split_file=base split).sample_ids`.
  - `test_extend_split_errors`: a 3-pose dataset (`_gen(…, "short", 3)`) → `SplitError` (base
    pose missing); the base manifest itself → `SplitError` (no new pose).
  - `test_manifests_compatible`: base vs ext → `[]` (`dataset_name`, `num_poses`, counts,
    samples, code ignored); base vs `_gen(…, "seed1", 6, seed=1)` → contains `"seed differs"`;
    base vs `_gen(…, "f81", 6, focal=81.0)` → contains `"config.camera_ring differs"` and
    `"cameras differs"`.
  - `test_superset_report_common`: report of (base, base split, ext, ext split): `c0 ==
    "COMMON"`, `common_test` and `superset` true, for each split `compared == present ==
    labels_equal == image_equal == mask_equal`, val and test `files_hashed` true and train
    false, `split_match` `new_poses == 2`, `new_first == 4`, `new_last == 5`, `new_contiguous`
    true, no problems; `extended.split_sha256` = the file's SHA-256.
  - `test_superset_report_not_common`: (a) ext of seed 1 with its own superset split →
    `NOT_COMMON`, `"seed differs"` in `manifest_problems`, `labels_equal < compared` for test;
    (b) a copy of ext (`shutil.copytree`) with one base test image re-saved with one pixel
    changed (so its bytes differ; `checksums.json` untouched) → `NOT_COMMON` and
    `image_equal == compared - 1` for test (files are hashed, not read from checksums.json);
    (c) a copy of ext with one base train image's `checksums.json` entry changed → `c0 ==
    "COMMON"`, `superset` false.
  - `test_cli_extend_and_check` (`capsys`): `datagen.cli.main(["extend-split", str(ext),
    "--base-split", base_json, "--out", out]) == 0` and the output contains `superset-v1`; the
    same again → 4; `main(["check-superset", "--base-dir", …, "--base-split", …, "--dir", …,
    "--split", out, "--out", rep]) == 0`, output contains `C0 COMMON`, the report file contains
    the text `"common_test": true`; again → 4; with `--overwrite` → 0.
  - `test_superset_not_imported_by_trainer`: subprocess `python -c "import sys,
    strike_a_pose.data, strike_a_pose.train.trainer; sys.exit('strike_a_pose.data.superset' in
    sys.modules)"` returncode 0.
  Run `uv run --locked pytest -q tests/test_superset.py` → red (note the count).
- [x] T011 Code per plan.md "Code" (`data/superset.py`, `datagen/cli.py`). Then
  `uv run --locked pytest -q tests/test_superset.py tests/test_cli.py tests/test_data_split.py
  tests/test_generate.py` green.

## Block B2: cross-dataset pose-errors, tests (implementer; FR-003, FR-004)

Files: `src/strike_a_pose/eval/pose_errors.py`, `src/strike_a_pose/eval/cli.py`,
`tests/test_pose_errors_cross.py` (new). Needs B1 (`manifests_compatible`).

- [x] T012 Tests first: `tests/test_pose_errors_cross.py`. Module docstring
  `"""Cross-dataset pose-errors: identical copy, other poses, refusals, CLI (spec 029 FR-003)."""`.
  Constants, the autouse `_cwd`, the `varied` fixture and the `_run` helper copied from
  `tests/test_pose_errors.py` (same names, same patching of both `trainer.load_split` and
  `strike_a_pose.eval.pose_errors.load_split`). Helper `_copy(tmp_path, name, edit=None)`:
  `shutil.copytree(FIXTURE, tmp_path / name)`; optionally `edit(manifest)` and rewrite
  `manifest.json` with `strike_a_pose.datagen.io.write_json`; a split file = the committed
  `splits/smpl_fixture.json` dict with `manifest_content_sha256` recomputed from the copy's
  manifest, written to `tmp_path / f"{name}.json"`; returns (dir, split path). Tests (names
  exact):
  - `test_cross_identical_copy_reproduces` (`varied`): `d = _run(tmp_path)`; own =
    `run_pose_errors(d, run_root=tmp_path / "pe", run_name="own")`; cross =
    `run_pose_errors(d, run_root=…, run_name="x", dataset_dir=copy, split_file=split)`. Cross:
    `verdicts.A0 == "REPRODUCED"`, test and train `a0_exact` true and `same_poses_as_run` true;
    every split's `plain_mm` equals own's exactly; `cross.same_poses == {"test": True, "train":
    True}`; `cross.run_dataset == "smpl_fixture"`; `config.yaml` has `dataset_dir` and
    `split_file`; `dataset.split_file_sha256` = the copy split's SHA-256.
  - `test_cross_other_poses` (`varied`): copy split with the `test` and `train` pose lists (and
    counts) swapped: `recorded_mm` None and `same_poses_as_run` false for both splits,
    `verdicts.A0 == "NO_RECORD"`, A1 starts with `NOT_APPLIED`.
  - `test_cross_refusals` (`varied`): each raises `ConfigError` and leaves `tmp_path / "pe"`
    absent or empty: `dataset_dir` without `split_file`; `split_file` without `dataset_dir`; a
    copy whose manifest `cameras[0]["K"][0][0]` is changed (message contains "does not render");
    a copy whose manifest `config["image"]["height"]` is changed.
  - `test_no_cross_output_unchanged` (`varied`): without the two arguments, `config.yaml` keys
    are exactly `{"run_dir", "splits", "run_root", "run_name", "checkpoint", "batch_size"}`,
    `pose_errors.json` has no `cross` key and no split has `same_poses_as_run`.
  - `test_cli_pose_errors_cross` (`varied`, `capsys`): `cli.main(["pose-errors", "--run-dir", d,
    "--run-root", …, "--run-name", "x", "--dataset-dir", copy, "--split-file", split]) == 0`,
    output contains `A0 REPRODUCED` and `cross:`; with `--dataset-dir` alone → 2.
  - `test_training_code_untouched_029`: as `tests/test_fitted_prior.py::test_training_code_untouched`
    (skip if `d16a744` is not available), against `d16a744`, for `src/strike_a_pose/train`,
    `uv.lock`, `pyproject.toml`; and `git diff --quiet 9c9ece1 -- src/strike_a_pose/data/split.py
    src/strike_a_pose/data/dataset.py src/strike_a_pose/data/__init__.py` (skip if `9c9ece1` is
    not available).
  Run `uv run --locked pytest -q tests/test_pose_errors_cross.py` → red (note the count).
- [x] T013 Code per plan.md "Code" (`pose_errors.py`, `eval/cli.py`). Then `uv run --locked
  pytest -q tests/test_pose_errors_cross.py tests/test_pose_errors.py tests/test_eval_cli.py
  tests/test_fitted_prior.py` green (the 028 tests unchanged and green).
- [x] T014 Green: the three commands at the top. Hand back: red counts, final pass count, any
  line of plan.md not followed exactly and why.

## Block B3: configs, file tests, queue (implementer; FR-005, FR-006)

Files (all new): `tests/test_poses029_files.py`, `V4/generate.yaml`,
`V4/ae_l128_direct_p24.yaml`, `docs/campaign-scripts/poses029_queue.sh`. Needs B1 and B2 (the
queue preflight calls the subcommands).

- [x] T020 Tests first: `tests/test_poses029_files.py`, modelled on
  `tests/test_sched028_files.py` (same imports plus `from strike_a_pose.datagen.config import
  load_config as load_gen`; `ROOT`, autouse `_cwd`, helper `_key_lines`). Module docstring
  `"""Files of slice 029: v4 generator config, P24 config and queue (spec 029 FR-005, FR-006)."""`.
  Constants:

      V3 = "configs/smpl_proc_v3/"
      V4 = "configs/smpl_proc_v4/"
      GEN3, GEN4 = V3 + "generate.yaml", V4 + "generate.yaml"
      S30 = V3 + "ae_l128_direct_e30.yaml"
      P24 = V4 + "ae_l128_direct_p24.yaml"
      P24_RUN = "ae-l128-direct-p24-smpl_proc_v4"
      S_REC = "docs/results/028-schedule-ambiguity/ae-l128-direct-e30-smpl_proc_v3-20261220T112428Z"
      S_PE = "docs/results/028-schedule-ambiguity/pose-errors-e30-20261220T144400Z"
      SHA = "d3cc3594061d300552d9050f250bbd1c3bdbe5fc113033160d42d0c4a27b88f7"
      QUEUE = "docs/campaign-scripts/poses029_queue.sh"

  Tests (names exact):
  - `test_generate_v4_config`: `load_gen(GEN4) == dataclasses.replace(load_gen(GEN3),
    dataset_name="smpl_proc_v4", num_poses=14400)`; non-comment lines of the two files have the
    same keys in the same order and are byte-identical except `dataset_name` and `num_poses`;
    the `num_poses` line starts with `num_poses: 14400` and contains `spec 029`.
  - `test_p24_config`: `load_config(P24) == dataclasses.replace(load_config(S30),
    run_name=P24_RUN, dataset_dir="data/generated/smpl_proc_v4",
    split_file="splits/smpl_proc_v4.json", epochs=15)`; also `seed == 0`, `variational is
    False`, `pose_weight == 10000.0`, `select_weights == "final"`, `early_stop is None`,
    `lr_schedule == "cosine"`, `score_train_pose is True`, `pose_head_hidden == (256, 256)`,
    `train_pose_fraction == 1.0`.
  - `test_p24_differs_only_in_named_lines`: same keys in the same order as `S30`; every line
    whose key is not `run_name`, `dataset_dir`, `split_file` or `epochs` is byte-identical; the
    `epochs` line starts with `epochs: 15` and contains `spec 029`.
  - `test_p24_steps`: from `splits/smpl_proc_v3.json`: the union of the three pose lists is
    `set(range(8000))`; train 6,400, val 800, test 800; `n = 6400 + (14400 - 8000) == 12800`;
    `math.ceil(n * 8 / 64) * 15 == 24000 == math.ceil(6400 * 8 / 64) * 30`.
  - `test_reference_record`: `S_REC/metrics.json` test head 65.6568, val head 67.8919,
    `train_fit.pose_head.mpjpe_mm` 43.8194, `train_fit.samples` 51200, `training.steps` 24000,
    `selection.weights` final at epoch 30, `dataset.split_file_sha256` = SHA-256 of
    `splits/smpl_proc_v3.json`; `S_REC/run_info.json` git commit
    `8dc891e34e6cdd0ffd2fa8a09dc482502e0a5ad1`, dirty false; `S_PE/pose_errors.json` test
    `plain_mm` and `recorded_mm` 65.6568 (exact flag true), train 43.8194; `65.6568 - 43.8194
    == pytest.approx(21.8374, abs=1e-9)`.
  - `test_run_name_prefixes_disjoint`: names `P24_RUN`, `ae-l128-direct-e30-smpl_proc_v3`,
    `ae-l128-direct-ref026-smpl_proc_v3`, `ae-l128-direct-poses50-smpl_proc_v3`,
    `ae-l128-direct-poses25-smpl_proc_v3`, `ae-l128-direct-head1024x3-smpl_proc_v3`,
    `ae-l128-direct-e10-seed{0,1,2}-smpl_proc_v3`, `pose-errors-ref026`, `pose-errors-e30`,
    `pose-errors-e30-on-v4`, `pose-errors-p24`, `pose-errors-p24-on-v3`: no ordered pair (a, b),
    a ≠ b, with `b.startswith(a + "-2026")`.
  - `test_poses029_queue`: `sh -n` returncode 0; `log "QUEUE_DONE"` exactly once and the last
    non-blank line contains `QUEUE_DONE`; needles present: `data/smpl_queue.lock`, `SHA`,
    `data/headz022_anchor.ok`, `"S_REC=" + S_REC`, `TRAIN_BASE=d16a744`,
    `-- src/strike_a_pose/train uv.lock pyproject.toml`, `MemAvailable`, `MEM_NEED_MB=10752`,
    `DISK_NEED_MB=`, `MEMORY_STOP`, `QUEUE_INCOMPLETE`, `assets/smpl/SMPL_NEUTRAL.npz`,
    `resume_tried`, `checkpoint.pt`, `runs/stale029`, `STALE`, `not counted as OOM`,
    `[s]trike-a-pose-train`, `[s]trike-a-pose-eval`, `[s]trike-a-pose-data`,
    `--config $c4/generate.yaml --seed 0`, `--overwrite`, `"complete": true`,
    `extend-split $V4 --base-split $SP3 --out $SP4`, `check-superset --base-dir $V3 --base-split
    $SP3 --dir $V4 --split $SP4 --out $C0`, `'"common_test": true'`, `data/superset029.override`,
    `superset-v1`, `n==12800`, `--dataset-dir $V4 --split-file $SP4 --splits test val`,
    `--dataset-dir $V3 --split-file $SP3 --splits test val train`, `pose_errors.json`,
    `--dataset-dir`, `num_poses=14400`, `epochs=15`, `10000.0`, `score_train_pose`; banned:
    `stale026`, `stale028`, `MEM_NEED_MB=8192`, `strike-a-pose-eval sample`,
    `strike-a-pose-eval baseline`, `c5d962c`, `rm -rf`, `--force`; the set of `$c4/<name>.yaml`
    names (regex `\$c4/([A-Za-z0-9_.]+\.yaml)`) equals `{"generate.yaml",
    "ae_l128_direct_p24.yaml"}` and each exists under `V4`; no `$c/` reference; after the line
    containing `pass=0`, first occurrences in order: line `gen` < line `split4` < line `pin4` <
    line `c0` < `errors $S $PES` < `ae_l128_direct_p24.yaml` < `errors $P $PEP` <
    `errors $P $PEX`; inside `train()` (from `train() {` to the next line that is exactly `}`)
    the index of `runs/stale029` < `memcheck "$2"` < `resume_tried`; inside `errors()`,
    `pose_errors.json` < `memcheck "$r"` < `strike-a-pose-eval pose-errors`; inside `c0()`,
    `memcheck` < `check-superset` < `'"common_test": true'` < `superset029.override` < `exit 1`;
    inside `gen()`, `"complete": true` < `memcheck` < `--overwrite`.
  Run `uv run --locked pytest -q tests/test_poses029_files.py` → red (note the count).
- [x] T021 The two configs per plan.md "Configs".
- [x] T022 Queue per plan.md "Queue" (copy the full text; heredoc lines at column 0). Check by
  hand: `sh -n docs/campaign-scripts/poses029_queue.sh`. Do not run it.
- [x] T023 Green: the three commands at the top. Hand back as T014.

## Block C: campaign and write-up (lead's run agent, one owner)

- [x] C001 Preflight: `git status --short` empty on `029-more-poses` at the block-B commit;
  `git diff --quiet d16a744 HEAD -- src/strike_a_pose/train uv.lock pyproject.toml` exit 0;
  `free -m` available ≥ 10,752 MB; `df -h .` ≥ 6 GB free; `flock -n data/smpl_queue.lock true`
  exit 0; no running `strike-a-pose-*` process. Container state per
  `docs/reference/cloud-runbook.md` step 1 (warm: go on; rebooted: go on; fresh: steps 2–5
  first, the anchor included, in a task of their own). Note whether
  `runs/ae-l128-direct-e30-smpl_proc_v3-20261220T112428Z/checkpoint.pt` exists (if not, the S30
  cross run is skipped; C0 alone carries the common test set).
- [x] C002 `cp docs/campaign-scripts/poses029_queue.sh data/`; ONE tracked background Bash
  command (`run_in_background: true`, `timeout: 7200000`):
  `cd /home/user/strike-a-pose && sh data/poses029_queue.sh >> data/poses029_queue.log 2>&1`.
  Wait for the task notification (no foreground sleep; one short Monitor on the log to see the
  preflight pass and the generation start is enough). Run nothing else meanwhile. If the log's
  last line is not `QUEUE_DONE`, repeat C001's memory / lock / process checks and launch the
  same command again at once. `QUEUE_INCOMPLETE: C0 NOT_COMMON`: stop, report to the lead with
  `data/superset029.json`; relaunch only after the lead's ruling. At most four tasks; on
  `MEMORY_STOP` or a fourth task without `QUEUE_DONE`, stop and report to the lead. A
  `QUEUE_INCOMPLETE: MemAvailable` line: report to the lead, relaunch when memory is free.
- [x] C003 Copy per plan.md "Results" (never `.pt`; `data/superset029.json` as
  `superset_check.json`). Run the plan.md "Results" script and the confirmations; keep the
  printed output for the README. Keep P24's checkpoint in `runs/` (ephemeral). Keep
  `data/generated/smpl_proc_v4/` (never committed; about 2.5 GB).
- [x] C004 `docs/results/029-more-poses/README.md` per plan.md "Results": verdict lines (C0, X0,
  V, G), why this slice (departure from the 028 row), what ran, main table, D1, D2, D3 table,
  D4, the decision-table row that fired, what it says, checks, run log (tasks, `STALE` lines,
  generation wall, epoch_s, walls, peak RSS against the 8.7 GB bound), limits, expectation vs
  outcome, **ELI5**.
- [x] C005 `specs/roadmap.md`: one dated bullet after the 028 bullet (slice, the operator's
  choice over the 028 row, the equal-step design, v4 as a superset, verdicts with numbers, next
  slice from the table, results path). `docs/reference/results-ledger.md`: header line gains
  `smpl_proc_v4` (14,400 poses, superset of v3, split 102,400 / 6,400 / 6,400); the group "30
  epochs, arm D" renamed "24,000 steps, arm D (horizon comparison with the 10-epoch table
  only)" with P24 added beside S30; a "More poses (029)" paragraph after the 028 one; a
  regularity bullet if V is POSES_HELP or POSES_DO_NOT; the timings line gains the v4
  generation time and P24's epoch time and peak RSS. `docs/HANDOFF-2026-12-10.md`: section "6f.
  After 029" (5–8 lines: what ran, verdicts, tasks used, `smpl_proc_v4` in `data/` and how to
  regenerate it, checkpoints in `runs/` ephemeral, tests at head). `.claude/handoffs/HANDOFF.md`:
  close the "next slice after 028" item.
- [x] C006 `git status --short` lists no `assets/`, `runs/` or `data/` path and does list
  `splits/smpl_proc_v4.json`; hand back for the commit (message `029: results (V <v>, G <v>; C0
  <v>, X0 <v>)`), which includes the split file.
