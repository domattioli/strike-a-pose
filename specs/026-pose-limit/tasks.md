# Tasks: Pose limit

Input: [spec.md](spec.md), [plan.md](plan.md).

Rules for every implementer: write the tests first, run them red and note it; then the code and
files. Each batch ends green with

    uv run --locked ruff check .
    uv run --locked ruff format --check .
    uv run --locked pytest -q

(whole suite; 683 passed at `5528474`, so expect 683 + the new tests). Never `uv sync`, never
add a dependency, never `git add -A`, never commit or push (the orchestrator commits). Never
commit or copy `assets/smpl/SMPL_NEUTRAL.npz`. Never touch `data/`, `assets/`, `runs/`, or the
directory `/home/user/sap-fp`. No heavy compute: never start a training, baseline, probe or
sample run on `smpl_proc_v3`, and never run the queue (fixture runs inside pytest are fine).
Touch only the files the batch lists. Never edit `uv.lock`, `pyproject.toml`, `scripts/`,
existing configs, existing tests or existing campaign scripts. House style: comments and
docstrings cite "spec 026". Voice in chat: caveman ultra
(`/home/user/DomI/skills/caveman/SKILL.md`, section "Ultra level"); files in normal English.

Abbreviations: `V3 = configs/smpl_proc_v3/`; `D0 = V3/ae_l128_direct_e10_seed0.yaml`.

## Stage 0: design (orchestrator)

- [x] T001 spec.md (what 015 measured; records on suspects 3–5; base arm D; equal steps; three
  opt-in keys; reference rerun R; arms R / Q50 / H / Q25; rules R0, S1, S2, D1, D2; decision
  table; limits; expectation), plan.md, tasks.md.

## Block B1: code (Sonnet implementer; FR-001..FR-004)

Files: `src/strike_a_pose/data/split.py`, `src/strike_a_pose/data/dataset.py`,
`src/strike_a_pose/train/config.py`, `src/strike_a_pose/train/trainer.py`,
`tests/test_train_pose_limit.py` (new).

- [ ] T010 Tests first: `tests/test_train_pose_limit.py`. Module docstring
  `"""Pose-limit keys: head width, train-pose subset, train fit (spec 026 FR-001..FR-004)."""`.
  Reuse the patterns of `tests/test_train_head_on_z.py`: constants `ROOT`, `CFG =
  ROOT / "configs" / "ae_fixture.yaml"`, `FIXTURE`, `SPLIT`, `SMALL = {"channels": [4, 4, 4,
  4, 4, 4], "latent_dim": 8}`, `BASE = {"dataset_dir": "d", "split_file": "s"}`; the autouse
  `_cwd` fixture; copies (not imports) of the `varied` fixture, `_rows`, `_metrics` and `_cfg`
  (with `epochs=3`, `eval_splits=["val"]`, `figure_split="val"`, the (0.5, 0.5, 0.0) val split
  written under `tmp_path`). Add a helper `_all_train_cfg(tmp_path, root, **kw)`: writes
  `make_split(load_manifest(FIXTURE), 0, (1.0, 0.0, 0.0))` to `tmp_path / "all_train.json"`
  (both fixture poses in train, val and test empty) and returns
  `load_config(CFG).with_overrides(run_root=..., split_file=..., epochs=2, eval_splits=["val"],
  figure_split="val", select_weights="final", **SMALL, **kw)`. If a run on that split fails
  only because val is empty, say so in the hand-back and use `eval_splits=["test"]` with the
  (0.5, 0.0, 0.5) split instead, testing what still applies. Tests (names exact):
  - `test_defaults_and_legacy`: `TrainConfig(**BASE)` has `pose_head_hidden == (256, 256)`,
    `train_pose_fraction == 1.0`, `score_train_pose is False`; `to_dict()["pose_head_hidden"]
    == [256, 256]`; `LEGACY_VALUES` has `pose_head_hidden == [256, 256]`,
    `train_pose_fraction == 1.0`, `score_train_pose is False`; `config_from_dict(BASE |
    {"pose_weight": 0.03, "pose_head_hidden": [64, 32]}).pose_head_hidden == (64, 32)`.
  - `test_invalid_keys` (parametrized `(kw, match)`):
    `{"pose_head_hidden": []}` / `[0]` / `"256"` / `[256, 1.5]` / `[True]` → `"pose_head_hidden"`
    (with `pose_weight: 0.03` in each);
    `{"train_pose_fraction": 0}` / `-0.1` / `1.5` / `float("nan")` / `True` / `"half"` →
    `"train_pose_fraction"`;
    `{"score_train_pose": "yes"}` → `"score_train_pose"`;
    `{"pose_head_hidden": [512]}` with `pose_weight` 0 → `"needs pose_weight > 0"`;
    `{"score_train_pose": True}` with `pose_weight` 0 → `"needs pose_weight > 0"`.
    Each: `pytest.raises(ConfigError, match=...)` on `config_from_dict(BASE | kw)`.
  - `test_train_pose_subset`: with `poses = list(range(100))[::-1]`: fraction 0.25 → 25 sorted
    distinct members of `poses`; calling twice gives equal lists; 0.5 → 50 and a superset of
    the 0.25 result (nested); 1.0 → `sorted(poses)`; `seed=1` at 0.25 gives a different list;
    `train_pose_subset([3, 1, 2], 1.0) == [1, 2, 3]`; `SplitError` for fractions 0, 1.5,
    `float("nan")` and for `train_pose_subset([5], 0.4)` (rounds to no pose); and the global
    RNGs are untouched (`torch.get_rng_state()` and `np.random.get_state()[1]` equal before and
    after a call).
  - `test_restrict_poses`: `ds = PoseImageDataset(FIXTURE, split="train", split_file=<all-train
    split>)`; `poses = sorted({parse_sample_id(i)[0] for i in ds.sample_ids})` has 2 entries;
    `sub = ds.restrict_poses([poses[1]])`: `len(sub) == len(ds) // 2`, every sample id of `sub`
    has pose `poses[1]`, `sub.sample_ids` keeps the order of `ds.sample_ids`, `sub[0]["image"]`
    equals the item of `ds` with the same sample id; `len(ds)` unchanged afterwards;
    `ds.restrict_poses([10_000])` raises `ValueError`.
  - `test_default_head_bit_identical`: `seed_everything(0)` (from `strike_a_pose.runlog`) then
    `PoseHead(8)`, and `seed_everything(0)` then `PoseHead(8, (256, 256))`: every state-dict
    tensor equal. `PoseHead(8, (32, 32, 32))` has `hidden == (32, 32, 32)` and its Linear
    shapes are 8→32→32→32→72.
  - `test_default_keys_run_identical` (`varied`): run A = `_cfg(tmp_path, "a",
    pose_weight=0.03)`; run B = the same with `pose_head_hidden=[256, 256],
    train_pose_fraction=1.0, score_train_pose=False`. `_rows(A) == _rows(B)`; the `splits`
    blocks of the two `metrics.json` are equal; their key sets are equal at the top level and
    in `training`; no `train_fit` and no `training.train_pose_fraction` key;
    `metrics["pose_head"]["hidden"] == [256, 256]`.
  - `test_wide_head_run` (`varied`): `_cfg(..., pose_weight=0.03, pose_head_hidden=[16, 16,
    16])`: `metrics["pose_head"]["hidden"] == [16, 16, 16]`, `metrics["pose_head"]["parameters"]
    == 8*16+16 + 2*(16*16+16) + 16*72+72`; `torch.load(d / "checkpoint.pt")["pose_head_hparams"]
    ["hidden"] == [16, 16, 16]`; rows differ from a default-head run with the same seed.
  - `test_wide_head_resume_equals_uninterrupted` (`varied`): as
    `test_head_on_z_resume_equals_uninterrupted` with `pose_weight=0.03,
    pose_head_hidden=[16, 16, 16]` (`stop_after_epoch=1`, then `main(["--resume", str(d)])
    == 0`); rows equal; final `pose_head` state dicts equal (`checkpoint.pt`).
  - `test_train_fit_scored` (`varied`): `_cfg(..., pose_weight=0.03, score_train_pose=True)`
    against the same config with `False`: rows equal; `splits` equal; the True run has
    `metrics["train_fit"]` with `samples` = `metrics["training"]["train_samples"]`, `poses` =
    `metrics["training"]["train_poses"]` and a finite `pose_head.mpjpe_mm`; the False run has
    no `train_fit`.
  - `test_subset_run` (`varied`): `_all_train_cfg(tmp_path, "half", pose_weight=0.03,
    train_pose_fraction=0.5, score_train_pose=True)`: `metrics["training"]` has
    `train_poses == 1`, `train_samples == 8`, `train_pose_fraction == 0.5`, `steps == 2 *
    math.ceil(8 / batch_size)` (batch size from the config); `train_fit.samples == 8`;
    the full-data run of the same config with fraction 1.0 has `train_poses == 2` and
    `train_samples == 16`.
  - `test_subset_resume_equals_uninterrupted` (`varied`): the `test_subset_run` config with
    `epochs=3`; `stop_after_epoch=1`, resume via `main`; rows equal to an uninterrupted run.
  - `test_subset_too_small_refused`: `_all_train_cfg(tmp_path, "tiny", pose_weight=0.03,
    train_pose_fraction=0.2)` (0.2 × 2 rounds to 0): `run_training` raises `ConfigError`
    matching `"train_pose_fraction"`, and `tmp_path / "tiny"` holds no run directory (absent or
    empty).
  - `test_pre_026_run_dir_resumes` (`varied`): as `test_pre_022_run_dir_resumes` with
    `pose_weight=0.03`: delete `pose_head_hidden`, `train_pose_fraction` and `score_train_pose`
    from the cut run's `config.yaml` and from `checkpoint.pt["config"]`; resume exits 0; rows
    equal to the full run.
  Run `uv run --locked pytest -q tests/test_train_pose_limit.py` → red (note the count).
- [ ] T011 Code per plan.md "Code" (split.py, dataset.py, config.py, trainer.py). Then
  `uv run --locked pytest -q tests/test_train_pose_limit.py tests/test_train_head_on_z.py
  tests/test_train_pose.py tests/test_train_config.py tests/test_direct025_files.py` green.
- [ ] T012 Green: the three commands at the top. Hand back: red count, final pass count, any
  line of plan.md not followed exactly and why.

## Block B2: configs, file tests, queue (Sonnet implementer; FR-005, FR-006)

Files (all new): `tests/test_limit026_files.py`, `V3/ae_l128_direct_ref026.yaml`,
`V3/ae_l128_direct_poses50.yaml`, `V3/ae_l128_direct_head1024x3.yaml`,
`V3/ae_l128_direct_poses25.yaml`, `docs/campaign-scripts/limit026_queue.sh`. Needs B1.

- [ ] T020 Tests first: `tests/test_limit026_files.py`, modelled on
  `tests/test_direct025_files.py` (same imports, `ROOT`, `V3`, `SHA`, autouse `_cwd`). Module
  docstring `"""Files of slice 026: pose-limit configs and queue (spec 026 FR-005, FR-006)."""`.
  Constants:

      D0 = V3 + "ae_l128_direct_e10_seed0.yaml"
      D_RUNS = {  # recorded arm D, seeds 0 / 1 / 2 (spec 026 rules)
          0: "docs/results/025-direct-regression/"
          "ae-l128-direct-e10-seed0-smpl_proc_v3-20261219T231459Z",
          1: "docs/results/025-direct-regression/"
          "ae-l128-direct-e10-seed1-smpl_proc_v3-20261220T001250Z",
          2: "docs/results/025-direct-regression/"
          "ae-l128-direct-e10-seed2-smpl_proc_v3-20261220T021236Z",
      }
      D_HEAD = {0: 79.0611, 1: 79.5512, 2: 78.2811}
      ARMS = [  # (file, run_name, epochs, fraction, hidden)
          ("ae_l128_direct_ref026.yaml", "ae-l128-direct-ref026-smpl_proc_v3", 10, 1.0, (256, 256)),
          ("ae_l128_direct_poses50.yaml", "ae-l128-direct-poses50-smpl_proc_v3", 20, 0.5, (256, 256)),
          ("ae_l128_direct_head1024x3.yaml", "ae-l128-direct-head1024x3-smpl_proc_v3", 10, 1.0,
           (1024, 1024, 1024)),
          ("ae_l128_direct_poses25.yaml", "ae-l128-direct-poses25-smpl_proc_v3", 40, 0.25, (256, 256)),
      ]
      NEW = {a[0] for a in ARMS}
      NEW_KEYS = ["pose_head_hidden", "train_pose_fraction", "score_train_pose"]
      QUEUE = "docs/campaign-scripts/limit026_queue.sh"

  (Wrap for ruff; keep the values.) Tests (names exact):
  - `test_arm_config` (parametrized over `ARMS`): `load_config(V3 + f) ==
    dataclasses.replace(load_config(D0), run_name=run, epochs=epochs,
    train_pose_fraction=fraction, pose_head_hidden=hidden, score_train_pose=True)`; also
    `seed == 0`, `variational is False`, `pose_weight == 10000.0`, `select_weights == "final"`,
    `early_stop is None`, `lr_schedule == "cosine"`.
  - `test_equal_steps` (parametrized over `ARMS`): with `n = json.load(open(
    "splits/smpl_proc_v3.json"))["counts"]["train"]["poses"]` (6,400) and 8 views per pose:
    `math.ceil(round(fraction * n) * 8 / 64) * epochs == 8000`.
  - `test_configs_differ_only_in_named_lines` (parametrized over `ARMS`): drop lines starting
    with `#` from the new file and from `D0`. The new file's keys (text before the first `:`)
    are `D0`'s keys in the same order followed by exactly `NEW_KEYS`. Every line whose key is
    not in `{"run_name", "epochs"} | set(NEW_KEYS)` equals `D0`'s line for that key, byte for
    byte. The `epochs` line equals `D0`'s when `epochs == 10`.
  - `test_base_unchanged`: `D0` loads with seed 0, `epochs == 10`, `pose_weight == 10000.0`,
    `select_weights == "final"`, run name `ae-l128-direct-e10-seed0-smpl_proc_v3`, and the three
    new keys at their defaults.
  - `test_reference_records` (pins the pre-registered numbers): for each seed,
    `metrics.json` `splits.test.pose_head.mpjpe_mm == D_HEAD[s]`, `selection.weights ==
    "final"`, `selection.epoch == 10`, `training.steps == 8000`, `pose_head.hidden == [256,
    256]`, `pose_head.parameters == 117320`; `run_info.json` `git.dirty is False` and
    `git.commit == "23a33b0f02cfd2addfd13c7a04246c016d04ae27"`; and
    `sum(D_HEAD.values()) / 3 == pytest.approx(78.9645, abs=1e-4)`.
  - `test_run_name_prefixes_disjoint`: the four `ARMS` run names plus the three recorded
    `ae-l128-direct-e10-seed{0,1,2}-smpl_proc_v3`: no ordered pair (a, b), a ≠ b, with
    `b.startswith(a + "-2026")`.
  - `test_limit026_queue`: `sh -n` returncode 0; `log "QUEUE_DONE"` exactly once and the last
    non-blank line contains `QUEUE_DONE`; needles present: `data/smpl_queue.lock`, `SHA`,
    `data/headz022_anchor.ok`, `"REF_RUN=" + D_RUNS[0]`, `MemAvailable`, `MEM_NEED_MB=8192`,
    `memcheck "$2"`, `MEMORY_STOP`, `QUEUE_INCOMPLETE`, `assets/smpl/SMPL_NEUTRAL.npz`,
    `resume_tried`, `checkpoint.pt`, `runs/stale026`, `STALE`, `not counted as OOM`,
    `-- uv.lock pyproject.toml`, `[s]trike-a-pose-train`, `10000.0`, `score_train_pose`;
    banned: `strike-a-pose-eval`, `--reference-checkpoint`, `CTRL_RUN`, `143`,
    `MEM_LIMIT_MB`; the set of `$c/<name>.yaml` names (regex `\$c/([A-Za-z0-9_.]+\.yaml)`)
    equals `NEW` and each exists under `V3`; order after the line containing `pass=0`: ref026 <
    poses50 < head1024x3 < poses25 (first occurrences); inside the text of the `train()`
    function (from `train() {` to the next line that is exactly `}`), the index of
    `runs/stale026` is below the index of `memcheck "$2"`, which is below the index of
    `resume_tried`.
  Run `uv run --locked pytest -q tests/test_limit026_files.py` → red (note the count).
- [ ] T021 The four configs per plan.md "Configs".
- [ ] T022 Queue per plan.md "Queue" (copy the full text; heredoc lines at column 0). Check by
  hand: `sh -n docs/campaign-scripts/limit026_queue.sh`. Do not run it.
- [ ] T023 Green: the three commands at the top. Hand back as T012.

## Block C: campaign and write-up (lead's run agent, one owner)

- [ ] C001 Preflight: `git status --short` empty on `026-pose-limit` at the block-B commit;
  `git diff --quiet c5d962c HEAD -- uv.lock pyproject.toml` exit 0; `free -m` available
  ≥ 8,192 MB; `flock -n data/smpl_queue.lock true` exit 0; no running `strike-a-pose-train`
  process. Container state per `docs/reference/cloud-runbook.md` step 1 (warm: go on; fresh:
  steps 2–5 first, the anchor included). Ask the lead whether slice 027 work is running and
  how much memory it uses.
- [ ] C002 `cp docs/campaign-scripts/limit026_queue.sh data/`; ONE tracked background Bash
  command (`run_in_background: true`, `timeout: 7200000`):
  `cd /home/user/strike-a-pose && sh data/limit026_queue.sh >> data/limit026_queue.log 2>&1`.
  Wait for the task notification (no foreground sleep; one short Monitor on the log to see the
  preflight pass is enough). If the log's last line is not `QUEUE_DONE`, repeat C001's memory
  / lock / process checks and launch the same command again. At most four tasks; on
  `MEMORY_STOP` or a fourth task without `QUEUE_DONE`, stop and report to the lead. A
  `QUEUE_INCOMPLETE: MemAvailable` line: report to the lead, relaunch when memory is free.
- [ ] C003 Copy each finished run's `config.yaml history.csv metrics.json recon_val.png
  run_info.json` (never `.pt`) to `docs/results/026-pose-limit/`. Run the plan.md "Results"
  script and confirmations; keep the printed output for the README. Keep R's `checkpoint.pt`
  in `runs/` (the ambiguity analysis in the decision table may need it; ephemeral).
- [ ] C004 `docs/results/026-pose-limit/README.md` per plan.md "Results": verdict lines (R0,
  S1, S2), main table, D1, D2, the decision-table row that fired, implications for suspects
  3–5, checks, run log (tasks, `STALE` lines, epoch_s, walls, peak RSS), limits, expectation vs
  outcome, **ELI5**.
- [ ] C005 `specs/roadmap.md`: one dated bullet after the 025 bullet (slice, arms, R0 / S1 /
  S2 with numbers, next slice from the table, results path).
  `docs/reference/results-ledger.md`: rows for R, Q50, H, Q25 in the 10-epoch table (columns
  that do not apply: "n/a"; note train poses / epochs / head in the Arm cell), a "Pose limit
  (026)" paragraph under the direct-regression one (verdicts, train-fit gaps), and a regularity
  bullet if S1 or S2 is a MATTERS verdict. `docs/HANDOFF-2026-12-10.md`: section "6c. After 026"
  (5–8 lines: what ran, verdicts, tasks used, whether the queue fix fired, checkpoints in
  `runs/` ephemeral, tests at head).
- [ ] C006 `git status --short` lists no `assets/`, `runs/` or `data/` path; hand back for the
  commit (message `026: results (S1 <v>, S2 <v>; R0 <v>)`).
