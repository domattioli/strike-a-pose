# Tasks: Does beta 0.2 buy back prior validity on v5, and at what price?

Input: [spec.md](spec.md), [plan.md](plan.md).

Rules for every implementer: tests first, run them red and note it, then the files. The batch ends
green with

    uv run --locked ruff check .
    uv run --locked ruff format --check .
    uv run --locked pytest -q

(whole suite; 839 passed at the 033 results commit, so expect 839 plus the new tests). Never `uv
sync`, never add a dependency, never `git add -A`, never commit or push (the orchestrator commits).
Never touch `data/`, `assets/`, `runs/`, `splits/`, `src/`, `uv.lock`, `pyproject.toml`, `.claude/`, existing
configs, tests or campaign scripts. No heavy compute: never run the queue, nor any training, generation,
`sample`, `probe` or `round-trip` on `smpl_proc_v3`, `v4` or `v5`. Run the suite only when no
`strike-a-pose-*` process and no queue is running. Comments and docstrings cite "spec 034". Files: plain
English. No model identifier in any file.

## Block A: design (designer)

- [x] T001 spec.md, plan.md, tasks.md.
- [x] T002 Lead review of the rules and the six designer doubts, rulings appended to spec.md (before
  any file or result).

## Block B: configs, tests, queue (implementer, test-first; FR-001 to FR-004)

- [x] T010 `tests/test_beta034_files.py`, modelled on `tests/test_kept033_files.py` (`ROOT`, autouse `_cwd`,
  `_key_lines`, `_body`, `_git_ok`, `_queue_value`). Names exact:
  - `test_k48b2_config`: equals `dataclasses.replace(K48v5, run_name=..., beta=0.2)`; all lines from
    `run_name:` on, except the `run_name` and `beta` lines, byte-identical to K48v5's file.
  - `test_eval_configs`: `sample_k48b2.yaml` and `sample_repro034.yaml` equal `sample_k48v5.yaml` apart from
    `run_name` and `checkpoint`; the two `*_fresh034.yaml` equal it apart from these and `seed` (1); the probe
    and round-trip configs equal K48v5's apart from `run_name` and the placeholder paths; the run names are
    those of the queue; all but the round trip name `data/generated/smpl_proc_v3` and its split.
  - `test_reference_records`: K48v5's `metrics.json` (test head 51.8941, test MSE 0.00146938, 48,000 steps) and
    V1's (64.8024, 0.00169166); valid counts 341 (K48v5 seed 0), 426 (V1), 211 (V1-short); K48v5's
    `checksums_sha256` equals the queue's `PIX5`, V1's equals `PIX3`; the queue's `K_REC` and `S_REC` exist.
  - `test_rule_numbers`: in the plan's results script, `S_BAR, S_UNIT = 9.0, 4.5` and `M, U = 4.2, 2.09`; in the spec,
    the strings "9.0", "4.5", "46.1 %", "0.00169166", "0.00154285" and "0.00177624"; and by computation,
    1.05 x 0.00146938 rounds to 0.00154285, 1.05 x 0.00169166 to 0.00177624, 100 x 426 / 1024 + 4.5 to 46.1.
  - `test_run_name_prefixes_disjoint`: the queue's names (`N`, `K`, `S`, `FN`, `FK`, `SN`, `SR`, `PN`, `RN`) and the run
    names of all configs in `configs/smpl_proc_v3/` and `configs/smpl_proc_v5/`: for a != b, never
    `b.startswith(a + "-202")`.
  - `test_beta034_queue`: `sh -n` returns 0; `log "QUEUE_DONE"` once, on the last line; present:
    `data/smpl_queue.lock`, `MEM_NEED_MB=9728`, `DISK_NEED_MB=17408`, `PROBE_LATEST_S=3600`,
    `TRAIN_BASE=5020624`, `SEEDS="1 2 3 4"`, `ANCHOR_OK`, `runs/stale034`, `resume_tried`,
    `/proc/sys/kernel/random/boot_id`, `data/repro034.override`, `data/nofresh034.override`; absent: `stale033`,
    `pose-errors`, `fitted-prior`, `rm -rf`, `stop_after_epoch`; no line that runs `strike-a-pose-eval` contains
    `$c5` or `$V5`; after the line `pass=0`, in order: `gen $c3`, `c0 $V3`, `k0`, `gen $c5`, `c0 $V5`, `train $c5`,
    `evaluate`; in `evaluate()`, `fresh $FN` before `h0` before the seed-0 sample before the
    `PROBE_LATEST_S` check before probe before round trip; in `fresh()`, `h0` before the first
    `strike-a-pose-eval sample`; in `h0()`, the lookup of the boot key comes before the sampler, and the new
    run directory is compared with `$old`.
  - `test_h0_key_is_the_machine`: in `h0()`, the key contains `$BOOT`, `$CPU` and `$KERNEL`, and the override
    is accepted only through `grep -qsF "$BOOT"`.
  - `test_queue_matches_plan`: as in `tests/test_kept033_files.py`, for this slice's plan.
  - `test_no_code_change_034`: skip if `3d52b79` is not available; `git diff --quiet 3d52b79 -- src/ uv.lock
    pyproject.toml splits/` returns 0; the same against `5020624` for `src/strike_a_pose/train`, `uv.lock` and
    `pyproject.toml`.

  Run it: `test_rule_numbers` and `test_no_code_change_034` may pass at once; the rest red.
- [x] T011 The seven configs per plan.md "Configs" (exact text).
- [x] T012 The queue per plan.md "Queue" (exact text). Do not run it.
- [x] T013 Green: the three commands above. Hand back: red count, final count, any deviation from
  plan.md and why. The orchestrator commits (`034: block B (beta 0.2 configs, queue, tests)`).

## Block C: campaign and write-up (lead's run agent, one owner)

- [ ] C001 Preflight: branch clean at the block-B commit; training-code guard exit 0; memory, disk, lock
  and process checks of plan.md "Run"; container state per `docs/reference/cloud-runbook.md` step 1. Confirm
  that V1-short's and K48v5's `best.pt` exist in `runs/`.
- [ ] C002 Run the queue per plan.md "Run": tracked 2 h tasks, relaunched at once, at most six. After
  task 1 report the C0 and H0 lines and K48v5's four fresh counts (reading R) to the lead, and go on
  unless told to stop.
- [ ] C003 Copy the records and `beta034_steps.tsv`, run the results script and the confirmations of
  plan.md "Results"; keep the output.
- [ ] C004 `docs/results/034-beta-up-v5/README.md` per plan.md, with the **ELI5**. A MARGINAL verdict is
  described as marginal wherever it is mentioned, the ledger and the roadmap included.
- [ ] C005 `specs/roadmap.md` (one dated bullet), `docs/reference/results-ledger.md`, the handoff note after
  033's, `.claude/handoffs/HANDOFF.md` (close the slice item; the lead or its run agent only).
- [ ] C006 `git status --short` lists no `assets/`, `runs/` or `data/` path; hand back for the commit
  (`034: results (S <s>, P <p>, Q <q>)`).
