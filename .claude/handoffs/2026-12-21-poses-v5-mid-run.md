Running doc: [HANDOFF.md](HANDOFF.md)

# Handoff 2026-12-21: slice 032 (poses doubled again) is mid-run

## TL;DR (human)

Needs you: nothing now. A question card for the next slice comes with the 032 verdict.
Status: in progress. The 032 training run was at epoch 11 of 15 at 19:45 UTC.
Next: wait for the run, relaunch it if its task was cut off, then write up the verdict.
Cleaned up: `2026-12-20-pose-limit-fitted-prior.md`, `2026-12-20-results-026-027.md`, `2026-12-20-results-028.md`, `2026-12-20-results-029.md`, `2026-12-21-results-030.md`, `2026-12-21-results-031.md`.

## What was done (human)

- Slice 030 ran and is written up: training twice as long on the doubled pose set cut the error from 58.18 mm to 53.15 mm, and the memorising gap grew from 9.18 mm to 14.64 mm.
- Slice 031 ran and is written up: a new opt-in loader reads training pictures from disk and reproduces the earlier result exactly.
- Slice 032 is designed, built and started: 25,600 training poses at the same number of steps as the 53.15 mm run.
- The new pose set was generated and its split file is committed.
- The handoff files for slices 026 to 031 were folded into the running doc.

---

## Machine state (caveman ultra)

Repo/branch: strike-a-pose @ `032-poses-v5`, c81b04d + this handoff commit. Tree clean. Stack: 026 > 028 > 029 > 030 (`030-long-run-v4` 2a4f9c4) > 031 (`031-disk-loader` dd3dadd) > 032. All pushed.
Phase: build (campaign run). Progress: 032 block A, B done; block C (run, results) open.

### Decisions
- 032 equal steps (15 epochs x 3,200 = 48,000) vs P48: isolates pose count, same ruling as 029.
- v5 = 27,200 poses (not 28,800): keeps 25,600 train, 3,200 steps/epoch.
- No `pose-errors` on v5 train split: split does not fit RAM (11-12 GB). G rule uses trainer's own train fit.
- Split file committed between tasks once C0 COMMON: lead ruling 6, also Stop hook wants no untracked files.
- Guard base moved d16a744 to 5020624 after 031 E LOADER_EXACT + R1 SAME.

### Changes
- `src/strike_a_pose/train/disk_images.py`, `trainer.py`, `config.py`: 031 opt-in `train_images: disk` (default `memory`, bit-identical).
- `configs/smpl_proc_v5/{generate.yaml,ae_l128_direct_p48v5.yaml}`, `docs/campaign-scripts/poses032_queue.sh`, `tests/test_poses032_files.py`, `splits/smpl_proc_v5.json`: 032.
- `docs/results/{030-long-run-v4,031-disk-loader}/`: records + README.

### Context
- 032 queue: `cd /home/user/strike-a-pose && sh data/poses032_queue.sh >> data/poses032_queue.log 2>&1`. One tracked background Bash task, `run_in_background: true`, `timeout: 7200000`. Idempotent, resumes per epoch. Tasks used: 3 (task 3 launched 18:31 UTC, caps 20:31 UTC). Cap 6.
- Read log: `grep -v -E "Warning|warn" data/poses032_queue.log | tail`. Done marker `QUEUE_DONE`. Stop and judge on `MEMORY_STOP`, `QUEUE_INCOMPLETE`.
- Preflight before relaunch: `free -m` available >= 9,728 MB; disk free >= 17,408 MB; `flock -n data/smpl_queue.lock true`; no `strike-a-pose-*` process; `git status --short` empty.
- Run dir `runs/ae-l128-direct-p48v5-smpl_proc_v5-20261221T152128Z`. Epoch about 1,100-1,230 s. Epoch 11 done 19:45 UTC. Expect training end near 21:15 UTC in task 4, then scoring + analyses.
- Gates passed: R0 REPRODUCED exact (53.1495 / 54.646), C0 COMMON superset True.
- Rules (spec `specs/032-poses-v5/spec.md`): V dV = test - 53.1495; <= -4.2 POSES_HELP; >= -2.09 POSES_DO_NOT; else UNCLEAR. G dg vs 14.6385, +-4.2.
- Never run tests or agents beside training. No `uv sync`; `uv run --locked`. Guard: `git diff --quiet 5020624 -- src/strike_a_pose/train uv.lock pyproject.toml` exit 0.
- Container reboots on idle; `data/`, `runs/` survived so far. If `data/generated/smpl_proc_v5` gone, queue regenerates (about 50 min).
- Agent briefs: caveman ultra (`/home/user/DomI/skills/caveman/SKILL.md`), no commit, never copy `.pt`, lead commits + pushes with session trailers.
- Operator rule: no progress updates; report verdict or need only.
- `/closeout` command not installed in session; this handoff written with DomI `handoff` skill. Provenance stamp skipped: standing decision bans model identifier in pushed files.

### Next Steps
1. [ ] On task notification (or fresh session): read log tail. If no `QUEUE_DONE`, preflight, relaunch same command as task 4.
2. [ ] On `QUEUE_DONE`: read V, G from log (P48v5 test, val, fit). Spawn Sonnet for block C per `specs/032-poses-v5/plan.md` "Results": `docs/results/032-poses-v5/` records + README (ELI5 last), roadmap bullet, ledger (48,000-step group), `docs/HANDOFF-2026-12-10.md` section 6i, tick tasks. Agent stops if its verdicts differ from lead reading.
3. [ ] Lead reviews, commits `032: results (...)`, pushes.
4. [ ] Update `HANDOFF.md`: close 032, new Open item for slice after 032.
5. [ ] Report verdict to operator, ELI5, sparse, with AskUserQuestion card built from fired decision row.
