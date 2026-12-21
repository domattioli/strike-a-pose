# Tasks: Disk loader for the train images

Input: [spec.md](spec.md), [plan.md](plan.md).

Rules for every implementer: write the tests first, run them red and note it; then the code.
Each batch ends green with

    uv run --locked ruff check .
    uv run --locked ruff format --check .
    uv run --locked pytest -q

(whole suite; 805 passed at the 030 results commit, so expect 805 + the new tests). Never `uv
sync`, never add a dependency, never `git add -A`, never commit or push (the orchestrator
commits). Never commit or copy `assets/smpl/SMPL_NEUTRAL.npz`. Never touch `data/`, `assets/`,
`runs/`, `splits/`. No heavy compute: never start a training, generation or `pose-errors` run on
`smpl_proc_v3` / `v4`, and never run the queue. Run the test suite only when no
`strike-a-pose-*` process and no queue is running (`ps -eo cmd | grep -E
"[s]trike-a-pose|[l]oader031_queue"`); if one is, stop and ask the lead. Touch only the files
listed for the block. House style: comments and docstrings cite "spec 031". Voice in chat:
caveman ultra (`/home/user/DomI/skills/caveman/SKILL.md`, section "Ultra level"); files in normal
English.

Abbreviations: `V4 = configs/smpl_proc_v4/`; `P24 = V4/ae_l128_direct_p24.yaml`;
`PD = V4/ae_l128_direct_p24_disk.yaml`; `FIX = configs/ae_fixture.yaml` (committed 16-sample
fixture, `tests/fixtures/smpl_fixture`, `splits/smpl_fixture.json`: train 8 samples, val 0,
test 8); `Q_REC = docs/results/029-more-poses/ae-l128-direct-p24-smpl_proc_v4-20261220T155809Z`.

## Stage 0: design (designer)

- [x] T001 spec.md (question; allowed comparisons; settled context; feasibility findings with
  file:line; read strategy; design decisions; training-code guard and rebase rule; rules R1, L1,
  E, W, S, M5, D1, D2; expectation; limits; designer doubts; decision table; ELI5), plan.md,
  tasks.md.
- [ ] T002 Lead review of the rules and the designer doubts (before any file or result).

## Block B1: code and tests (implementer, test-first; FR-001 to FR-005). Commit = `IMPL`

Files: `src/strike_a_pose/train/disk_images.py` (new), `src/strike_a_pose/train/trainer.py`,
`src/strike_a_pose/train/config.py`, `tests/test_disk_images.py` (new), and the guard expression
only in `tests/test_fitted_prior.py`, `tests/test_pose_errors.py`,
`tests/test_pose_errors_cross.py`, `tests/test_longrun030_files.py`.

- [ ] T010 Tests first: `tests/test_disk_images.py`. Module docstring
  `"""Disk loader for the train images (spec 031 FR-001 to FR-005)."""`. Autouse `_cwd` fixture
  (chdir to the repo root, as `tests/test_train.py`). Helpers: `_cfg(**kw)` =
  `config_from_dict({**load_config(FIX).to_dict(), **kw})` (so `context_pca_k=None` can be set);
  `HEAD = dict(pose_weight=0.03, score_train_pose=True, select_weights="final")` (pose_weight as in `tests/test_train_grad.py`);
  `_hist(d)` = rows of `d/history.csv` without `epoch_s`; `_weights(d)` = `checkpoint.pt`'s
  `model` and (if present) `pose_head` state dicts. Tests (names exact):
  - `test_disk_images_roundtrip(tmp_path)`: a random uint8 tensor `x [37, 1, 8, 6]` written by
    slices of 5 into `DiskImages.create`; `d[i:i+4]` and `d[perm[i:i+4]]` (perm from
    `torch.randperm(37, generator=torch.Generator().manual_seed(0))`) equal `x[...]` with
    `torch.equal`, dtype uint8, contiguous; an empty slice has 0 rows; `d.shape == x.shape`;
    `image_mean(d.reshape(37, -1), 5)` equals `image_mean(x.reshape(37, -1), 5)` exactly;
    reopening with `DiskImages(path, shape)` reads the same bytes; a wrong shape on reopen raises
    `ValueError`; an out-of-range row raises `IndexError`; a float index raises `TypeError`; a
    step-2 slice raises `ValueError`; `create` on an existing longer file truncates it to
    `37 * 48` bytes; `PACKED == "train_images.u8"`.
  - `test_load_split_images_to(tmp_path)`: on the fixture train split
    (`PoseImageDataset(FIX dataset, split="train", split_file=...)`), `torch.manual_seed(0)`,
    `a = load_split(ds, 4, joints=True)`, state `s1 = torch.get_rng_state()`;
    `torch.manual_seed(0)`, `b = load_split(ds, 4, joints=True, images_to=tmp_path / PACKED)`,
    `s2`; `torch.equal(s1, s2)` (same global RNG draws); every key but `image` equal;
    `torch.equal(b["image"][0 : a["n"]], a["image"])`; `isinstance(b["image"], DiskImages)`.
  - `test_config_train_images()`: `load_config(FIX).train_images == "memory"`;
    `_cfg(train_images="disk", context_pca_k=None).train_images == "disk"`; `train_images="ram"`
    and `train_images="disk"` with `context_pca_k=4` raise `ConfigError` (message names
    `train_images`); `LEGACY_VALUES["train_images"] == "memory"`; `load_run_config` on a YAML
    without the key gives `"memory"`.
  - `test_disk_run_equals_memory_run(tmp_path)`: `mem = run_training(_cfg(**HEAD,
    context_pca_k=None, run_root=str(tmp_path / "m")))`, `dsk = run_training(_cfg(**HEAD,
    context_pca_k=None, train_images="disk", run_root=str(tmp_path / "d")))`: `metrics.json`
    bytes equal; `_hist` equal; every weight tensor equal; `not (dsk / PACKED).exists()`;
    `config.yaml` parsed equal except `run_root` and `train_images`.
  - `test_disk_resume_equals_memory_run(tmp_path)`: disk config as above, `run_training(...,
    stop_after_epoch=4)` leaves `PACKED` in the run dir; `resume_training(d)` finishes; records
    and weights equal to an uninterrupted memory run; `PACKED` gone; sessions start at 1 and 5.
  - `test_default_path_matches_d16a744(tmp_path, monkeypatch, cfgkw)`, parametrized over
    `cfgkw` in `[{}, HEAD]` (the fixture config with its PCA column; with a pose head and train
    fit): skip if `git cat-file -e d16a744` fails. Extract `git archive d16a744
    src/strike_a_pose/train` (Python `tarfile`, `filter="data"`) to `tmp_path`, copy the package
    to `tmp_path/pkgs/train_d16a744`, `monkeypatch.syspath_prepend(tmp_path / "pkgs")`, import
    `train_d16a744.trainer` and `train_d16a744.config` (`importlib`). Old run: old
    `config_from_dict` of the new config's `to_dict()` without `train_images`, `run_root` under
    `tmp_path / "old"`; new run: the new default config, `run_root` under `tmp_path / "new"`.
    Assert `metrics.json` bytes equal, `_hist` equal, weights equal, and new `config.yaml` ==
    old `config.yaml` plus `train_images: memory` (`run_root` aside).
  - `test_train_code_files_031()`: skip if `d16a744` is missing; the names from `git diff
    --name-only d16a744 -- src/strike_a_pose/train uv.lock pyproject.toml` are a subset of
    `{"src/strike_a_pose/train/config.py", "src/strike_a_pose/train/trainer.py",
    "src/strike_a_pose/train/disk_images.py"}`; `git ls-files src/strike_a_pose/train` minus
    `git ls-tree -r --name-only d16a744 src/strike_a_pose/train` is a subset of
    `{"src/strike_a_pose/train/disk_images.py"}`.
  Run `uv run --locked pytest -q tests/test_disk_images.py` → red (note the count).
- [ ] T011 `disk_images.py` per plan.md "Code" (copy the full text).
- [ ] T012 `config.py` per plan.md "Code".
- [ ] T013 `trainer.py`: the three edits of plan.md "Code", nothing else.
- [ ] T014 Guard expressions in the four existing tests per plan.md "Guard tests" (pathspec only;
  test names unchanged). If any other existing test fails because it enumerates `TrainConfig`
  keys, change only that enumeration and report it.
- [ ] T015 Green: the three commands at the top. Also `git diff --stat d16a744 --
  src/strike_a_pose/train` lists only `config.py` and `trainer.py` (plus the untracked new
  module). Hand back: red count, final pass count, the trainer diff line count, any line of
  plan.md not followed exactly and why. The orchestrator commits B1 (`031: block B1 (disk loader
  code and tests)`); its 7-hex hash is `IMPL`.

## Block B2: config, file test, queue (implementer, test-first; FR-006)

Files (new unless noted): `PD`, `docs/campaign-scripts/loader031_queue.sh`,
`tests/test_loader031_files.py`, `specs/031-disk-loader/plan.md` (only `IMPL_COMMIT` replaced by
`IMPL`).

- [x] T020 Tests first: `tests/test_loader031_files.py`, modelled on
  `tests/test_longrun030_files.py` (`ROOT`, autouse `_cwd`, `_key_lines`, `_body`, `_git_ok`).
  Module docstring `"""Files of slice 031: run L config and queue (spec 031 FR-006)."""`.
  Constants: `V4`, `P24`, `PD`, `L_RUN = "ae-l128-direct-p24disk-smpl_proc_v4"`,
  `R1_RUN = "ae-l128-direct-p24mem1-smpl_proc_v4"`, `Q_REC`,
  `PIX = "1ef459d2df83acca1e39041823c0f43b3e51a8407f6dcd364904d11cccd3ca49"`,
  `QUEUE = "docs/campaign-scripts/loader031_queue.sh"`, `PLAN = "specs/031-disk-loader/plan.md"`,
  `IMPL = "<the B1 hash>"`. Tests (names exact):
  - `test_disk_config`: `load_config(PD) == dataclasses.replace(load_config(P24),
    run_name=L_RUN, train_images="disk")`; `load_config(P24).train_images == "memory"`;
    `context_pca_k is None`, `seed == 0`, `epochs == 15`, `score_train_pose is True`.
  - `test_disk_config_differs_only_in_named_lines`: the keys of `PD` are the keys of `P24` in the
    same order plus `train_images` last; every line whose key is not `run_name` or
    `train_images` is byte-identical; the `train_images` line starts with `train_images: disk`
    and contains `spec 031`.
  - `test_reference_record`: `Q_REC/metrics.json` test head 58.1753, val head 59.9739,
    `train_fit.pose_head.mpjpe_mm` 48.9917, `training.steps` 24000, `selection.weights` final at
    epoch 15; `Q_REC/history.csv` 15 rows, mean `epoch_s` `pytest.approx(722.1133, abs=1e-3)`,
    row 1 without `epoch_s` equal to `{"epoch": "1", "train_loss": "5603.4068", "val_loss":
    "0.0079580396", "lr": "0.000989087", "train_recon": "0.01201264", "train_kl": "",
    "train_pose": "0.56033948", "train_grad": ""}`; `Q_REC/run_info.json` `peak_rss_mb ==
    7436.6`, `dataset.checksums_sha256 == PIX`, `split_file.sha256` = SHA-256 of
    `splits/smpl_proc_v4.json`.
  - `test_run_name_prefixes_disjoint`: names `L_RUN`, `R1_RUN`,
    `ae-l128-direct-p24-smpl_proc_v4`, `ae-l128-direct-p48-smpl_proc_v4`,
    `ae-l128-direct-e30-smpl_proc_v3`, `pose-errors-p24`, `pose-errors-p48`: no ordered pair
    (a, b), a ≠ b, with `b.startswith(a + "-2026")`.
  - `test_loader031_queue`: `sh -n` returncode 0; `log "QUEUE_DONE"` exactly once and the last
    non-blank line contains `QUEUE_DONE`; needles present: `data/smpl_queue.lock`,
    `MEM_NEED_MB=9728`, `DISK_NEED_MB=12288`, `MemAvailable`, `MEMORY_STOP`, `QUEUE_INCOMPLETE`,
    `STALE`, `not counted as OOM`, `runs/stale031`, `resume_tried`, `LAUNCH=`,
    `/proc/sys/kernel/random/boot_id)-$$`, `checkpoint.pt`, `[s]trike-a-pose-train`,
    `[s]trike-a-pose-eval`, `[s]trike-a-pose-data`, `data/headz022_anchor.ok`,
    `assets/smpl/SMPL_NEUTRAL.npz`, `"Q_REC=" + Q_REC`, `"PIX=" + PIX`, `"IMPL=" + IMPL`,
    `-- src/strike_a_pose/train uv.lock pyproject.toml`, `--config $c4/generate.yaml --seed 0`,
    `--overwrite`, `"complete": true`, `n==12800`, `*15==24000`, `git ls-files --error-unmatch
    $SP4`, `stop_after_epoch=1`, `with_overrides(run_name=sys.argv[2])`, `epoch_s`,
    `data/default031.override`, `data/loader031.override`, `PROBE=data/probe031.json`,
    `data/probe031.u8`, `204800`, `/proc/sys/vm/drop_caches`, `os.remove(path)`,
    `train_images="disk"`, `context_pca_k is None`; banned: `stale030`, `IMPL_COMMIT`,
    `TRAIN_BASE=d16a744`, `superset030`, `check-superset`, `pose-errors`, `rm -rf`, `--force`;
    the set of `$c4/<name>.yaml` names (regex `\$c4/([A-Za-z0-9_.]+\.yaml)`) equals
    `{"generate.yaml", "ae_l128_direct_p24.yaml", "ae_l128_direct_p24_disk.yaml"}` and each
    exists under `V4`; after the line containing `pass=0`, first occurrences in order: line
    `gen` < line `pin4` < line `pix` < `e1 $c4/ae_l128_direct_p24.yaml $R1 R1` < `e1 $PD $L L1` <
    `train $PD $L` < `done_one $L && probe`; inside `e1()`, `runs/stale031` < `memcheck` <
    `stop_after_epoch=1` < `row1 "$d"` < `"$4"` < the last `exit 1`; inside `train()`,
    `runs/stale031` < `memcheck "$2"` < `resume_tried`; inside `probe()`, `memcheck` <
    `drop_caches` < `cold_read_s` < `os.remove(path)`; inside `gen()`, `"complete": true` <
    `memcheck` < `--overwrite`.
  - `test_queue_matches_plan`: as in `tests/test_longrun030_files.py`, with `PLAN`.
  - `test_train_base_031`: skip if `IMPL` is not available; `git diff --quiet IMPL --
    src/strike_a_pose/train uv.lock pyproject.toml` returncode 0; and (skip if `d16a744` is
    missing) `git diff --name-only d16a744 IMPL -- src/strike_a_pose/train uv.lock
    pyproject.toml` names ⊆ the three allowed train files.
  Run `uv run --locked pytest -q tests/test_loader031_files.py` → red (note the count).
- [x] T021 `PD` per plan.md "Config".
- [x] T022 Replace `IMPL_COMMIT` in plan.md's queue text by `IMPL` (one line, the only plan.md
  edit); queue per plan.md "Queue" (copy the full text; heredoc lines at column 0). Check by
  hand: `sh -n docs/campaign-scripts/loader031_queue.sh`. Do not run it.
- [x] T023 Green: the three commands at the top. Hand back: red count, final pass count, any line
  of plan.md not followed exactly and why. The orchestrator commits B2 (`031: block B2 (run L
  config, queue, files test)`).

## Block C: campaign and write-up (lead's run agent, one owner)

- [ ] C001 Preflight: `git status --short` empty on `031-disk-loader` at the B2 commit; `git
  diff --quiet IMPL HEAD -- src/strike_a_pose/train uv.lock pyproject.toml` exit 0; `free -m`
  available ≥ 9,728 MB; `df -h .` ≥ 12 GB free; `flock -n data/smpl_queue.lock true` exit 0; no
  running `strike-a-pose-*` process or queue. Container state per
  `docs/reference/cloud-runbook.md` step 1 (warm or rebooted: go on; fresh: steps 2–5 first, in
  a task of their own). Note whether `runs/ae-l128-direct-p24-smpl_proc_v4-20261220T155809Z/checkpoint.pt`
  exists (if not, W is "not checked").
- [ ] C002 `cp docs/campaign-scripts/loader031_queue.sh data/`; ONE tracked background Bash
  command (`run_in_background: true`, `timeout: 7200000`): `cd /home/user/strike-a-pose && sh
  data/loader031_queue.sh >> data/loader031_queue.log 2>&1`. Wait for the task notification (no
  foreground sleep; one short Monitor on the log to see R1 and L1 SAME is enough). Run nothing
  else meanwhile. If the log's last line is not `QUEUE_DONE`, repeat C001's memory / lock /
  process checks and launch the same command again at once. `QUEUE_INCOMPLETE: R1 DIFFERS`, `L1
  DIFFERS` or `pixels differ`: stop and report to the lead with the line; relaunch only after the
  lead's ruling. At most four tasks; on `MEMORY_STOP` or a fourth task without `QUEUE_DONE`,
  stop and report to the lead. A `QUEUE_INCOMPLETE: MemAvailable` line: report to the lead,
  relaunch when memory is free. A task killed during P1: delete `data/probe031.u8`.
- [ ] C003 Copy per plan.md "Results" (never `.pt`, never `train_images.u8`;
  `data/probe031.json` as `probe.json`). Run the plan.md "Results" script and the confirmations
  (nothing else running); keep the printed output for the README. Keep L's, R1's and P24's run
  dirs in `runs/` (ephemeral).
- [ ] C004 `docs/results/031-disk-loader/README.md` per plan.md "Results": verdict lines (R1,
  L1, E with W, S, M5), what ran, equivalence table, speed and memory table, P1, D1 projection
  table, the decision-table row that fired, what it says, checks, run log, limits, expectation vs
  outcome, **ELI5**.
- [ ] C005 `specs/roadmap.md`: one dated bullet after the 030 bullet (slice, the operator's choice
  run as designed, verdicts with numbers, next slice from the table, results path).
  `docs/reference/results-ledger.md` per plan.md "Results". `docs/HANDOFF-2026-12-10.md`:
  section "6h. After 031" (5–8 lines: what ran, verdicts, tasks used, resumes, the guard base,
  tests at head). `.claude/handoffs/HANDOFF.md`: close the "next slice after 030" item; if R1 is
  DEFAULT_SAME and E is LOADER_EXACT, record the new training-code base `IMPL` (the guard for
  032), else record that the base stays `d16a744` plus the three named files.
- [ ] C006 `git status --short` lists no `assets/`, `runs/` or `data/` path; hand back for the
  commit (message `031: results (E <v>, S <v>, M5 <v>; R1 <v>, L1 <v>)`).
