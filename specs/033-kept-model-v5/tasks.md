# Tasks: Does the variety gain carry to the kept model?

Input: [spec.md](spec.md), [plan.md](plan.md).

Rules for every implementer: tests first, run them red and note it, then the files. The batch ends
green with

    uv run --locked ruff check .
    uv run --locked ruff format --check .
    uv run --locked pytest -q

(whole suite; 829 passed at the 032 results commit, so expect 829 plus the new tests). Never `uv
sync`, never add a dependency, never `git add -A`, never commit or push (the orchestrator commits).
Never touch `data/`, `assets/`, `runs/`, `splits/`, `src/`, `uv.lock`, `pyproject.toml`, existing configs,
tests or campaign scripts. No heavy compute: never run the queue, nor any training, generation, `sample`,
`probe` or `round-trip` on `smpl_proc_v3`, `v4` or `v5`; the 16-image fixture is fine. Run the suite only
when no `strike-a-pose-*` process and no queue is running. Comments and docstrings cite "spec 033".
Chat: caveman ultra; files: normal English. No model identifier in any file.

## Block A: design (designer)

- [x] T001 spec.md, plan.md, tasks.md.
- [x] T002 Lead review of the rules and the seven designer doubts, rulings appended to spec.md
  (before any file or result).

## Block B: configs, tests, queue (implementer, test-first; FR-001 to FR-004)

- [ ] T010 `tests/test_kept033_files.py`, modelled on `tests/test_poses032_files.py` (`ROOT`, autouse
  `_cwd`, `_key_lines`, `_body`, `_git_ok`) and `tests/test_disk_images.py` (`_vary`, `_hist`). Names exact:
  - `test_vae_disk_run_equals_memory_run`: the missing variational case of spec 031 (finding 3).
    `configs/ae_fixture.yaml` with a val pose (`make_split(load_manifest(FIXTURE), 0, (0.5, 0.5, 0.0))`
    written to `tmp_path`, `eval_splits` and `figure_split` val), `epochs` 3, `channels` six 4s,
    `latent_dim` 8, `variational` true, `beta` 0.1, `pose_weight` 0.03, `select_weights` best_val,
    `score_train_pose` true, `context_pca_k` null; joints varied as `_vary` does. Memory run against
    disk run: `metrics.json` bytes, history without `epoch_s`, and the `model` and `pose_head` tensors
    of both `checkpoint.pt` and `best.pt` equal; `train_kl` not empty; no pack left.
  - `test_vae_disk_resume_equals_memory_run`: the same, the disk run stopped after epoch 1 and resumed.
  - `test_k48v5_config`: equals `dataclasses.replace(V1, run_name=..., dataset_dir=..., split_file=...,
    epochs=15, early_stop=None, score_train_pose=True, train_images="disk")`; lines whose key is none
    of these byte-identical to V1's file; keys in V1's order, then `score_train_pose`, `train_images`.
  - `test_k48v5_steps`: train poses from `splits/smpl_proc_v3.json` (6,400) and `smpl_proc_v5.json`
    (25,600); `ceil(n * 8 / 64) * epochs` is 48,000 for both; val and test pose lists equal; v3's train
    poses a subset of v5's.
  - `test_eval_configs`: `sample_k48v5.yaml` and `sample_repro033.yaml` equal
    `sample_l128_vae_beta0.1_pose_l0.03_e10.yaml`, `probe_k48v5.yaml` equals `probe.yaml`,
    `roundtrip_k48v5.yaml` equals V1's round-trip config, each apart from `run_name` and the
    placeholder paths; all but the round trip name `data/generated/smpl_proc_v3` and its split.
  - `test_reference_records`: V1's `metrics.json` (test head 64.8024, val 66.7913, test MSE 0.00169166,
    48,000 steps, `stopped_early` null, no `train_fit`), first history row (`train_loss` "0.032752814",
    `train_kl` "237.78282"), `checksums_sha256` equal to the queue's `PIX3`; V1's `samples.json` (154
    area, 444 component failures, band [2642.0, 4662.0]); V1-short's (211 valid); P48v5's test head
    48.787, train fit 42.3713 and `checksums_sha256` equal to `PIX5`.
  - `test_run_name_prefixes_disjoint`: the queue's seven names (`K`, `B`, `S`, `SK`, `SR`, `PK`, `RK`)
    and the run names of all configs in `configs/smpl_proc_v3/` and `configs/smpl_proc_v5/`: for a != b,
    never `b.startswith(a + "-2026")`.
  - `test_kept033_queue`: `sh -n` returns 0; `log "QUEUE_DONE"` once, on the last line; present:
    `data/smpl_queue.lock`, `MEM_NEED_MB=9728`, `DISK_NEED_MB=17408`, `PROBE_LATEST_S=3900`,
    `TRAIN_BASE=5020624`, `PIX3=`, `PIX5=`, `ANCHOR_OK`, `runs/stale033`, `resume_tried`,
    `data/repro033.override`, `data/base033.override`, `stop_after_epoch=1`, `train_images="disk"`,
    `rel <= 0.03`; absent: `stale032`, `pose-errors`, `fitted-prior`, `rm -rf`; no line that runs
    `strike-a-pose-eval` contains `$c5` or `$V5`; after the line `pass=0`, in order: `gen $c3`, `c0 $V3`,
    `h0`, `b0`, `gen $c5`, `c0 $V5`, `train $c5`, `evaluate`; in `evaluate()`, sample before the
    `PROBE_LATEST_S` check before probe before round trip.
  - `test_queue_matches_plan`: as in `tests/test_poses032_files.py`, for this slice's plan.
  - `test_no_code_change_033`: skip if `d1195d8` is not available; `git diff --quiet d1195d8 -- src/
    uv.lock pyproject.toml splits/` returns 0; the same against `5020624` for `src/strike_a_pose/train`,
    `uv.lock` and `pyproject.toml`.

  Run it: the two `test_vae_disk_*` tests, `test_reference_records`, `test_k48v5_steps` and
  `test_no_code_change_033` may pass at once (they test existing code and records); the rest red.
  If a `test_vae_disk_*` test fails, stop: the disk loader is wrong for this recipe.
- [ ] T011 The five configs per plan.md "Configs" (exact text).
- [ ] T012 The queue per plan.md "Queue" (exact text). Do not run it.
- [ ] T013 Green: the three commands above. Hand back: red count, final count, any deviation from
  plan.md and why. The orchestrator commits (`033: block B (kept-model configs, queue, tests)`).

## Block C: campaign and write-up (lead's run agent, one owner)

- [ ] C001 Preflight: branch clean at the block-B commit; training-code guard exit 0; memory, disk,
  lock and process checks of plan.md "Run"; container state per `docs/reference/cloud-runbook.md` step
  1. Note whether V1-short's `best.pt` exists (else H0 is "not checked").
- [ ] C002 Run the queue per plan.md "Run": tracked 2 h tasks, relaunched at once, at most six. After
  task 1 report the C0, H0 and B0 lines to the lead before going on writing anything about them; B0
  NEAR does not stop the queue, but its label goes on every verdict.
- [ ] C003 Copy the records, run the results script and the confirmations of plan.md "Results"; keep
  the output.
- [ ] C004 `docs/results/033-kept-model-v5/README.md` per plan.md, with the **ELI5**. A MARGINAL verdict
  is described as marginal wherever it is mentioned, the ledger and the roadmap included.
- [ ] C005 `specs/roadmap.md` (one dated bullet), `docs/reference/results-ledger.md`,
  `docs/HANDOFF-2026-12-10.md` section "6j. After 033", `.claude/handoffs/HANDOFF.md` (close the slice
  item; other items per the lead's ruling on doubt 7).
- [ ] C006 `git status --short` lists no `assets/`, `runs/` or `data/` path; hand back for the commit
  (`033: results (V <v>, S <s>, Q <q>)`).
