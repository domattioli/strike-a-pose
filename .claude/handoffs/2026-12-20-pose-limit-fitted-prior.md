Running doc: [HANDOFF.md](HANDOFF.md)

# Handoff 2026-12-20: slices 024 and 025 done, 026 and 027 in design

## TL;DR (human)

Needs you: nothing now. PR #1 stays open, as you chose.
Status: in progress. The designs for slice 026 (pose limit) and slice 027 (fitted prior) are written and pushed. Nothing is implemented or running.
Next: review each design's pre-set rules, then start a Sonnet implementer for each slice.
Cleaned up: none.

## What was done (human)

- Slice 024 measured luck between training seeds: valid samples move about 4 points, so the 022 and 023 verdicts stand.
- Slice 025 compared a pose-only model with the VAE: a tie (79.0 mm against 80.6 mm), so the VAE costs pose accuracy nothing.
- Slice 026 (what limits pose accuracy) and slice 027 (fitted latent prior) were started side by side on separate branches.
- New working rules were set: caveman ultra voice for all agents, fewer updates, and choices put to you as question cards.

---

## Machine state (caveman ultra)

Repo/branch: domattioli/strike-a-pose. Main checkout `/home/user/strike-a-pose` @ `026-pose-limit` (from `025-direct-regression` `5528474`). Worktree `/home/user/sap-fp` @ `027-fitted-prior` (same base).
Phase: plan. Progress: 024 + 025 complete and pushed; 026 + 027 design in flight.

### Decisions
- 025 scope = direct regression, not fitted prior: tests whether VAE earns keep for pose; fitted prior only describes closed goal. Second-opinion advice accepted.
- 025 "direct" done by config (plain AE, `pose_weight: 10000`, `select_weights: final`), no code change: keeps 3 recorded control seeds valid. Trainer has no gradient clipping, so loss scaling holds.
- 026 tests FEWER poses, not more: more poses needs dataset regeneration; learning curve on 25 % / 50 % answers same question free.
- 026 and 027 run concurrently: operator asked. 027 in own worktree so branches do not collide. 027 must cap threads and memory (training peaks 6.1 GB of 15 GB).
- 021 closure holds after 024: 14-point miss far outside 3.9-point seed range.
- PR #1 left open: operator chose. Advice "drop 001-kill-test-mvp PR" had no target; that branch has no PR.
- Model identifiers stay out of pushed files: provenance stamp of DomI handoff skill skipped for that reason.

### Changes
- `specs/024-seed-spread/`, `docs/results/024-seed-spread/`: branch `024-seed-spread` head `8eaf6af`. Seeds 0/1/2 prior valid 211/251/221 of 1024, range 3.9 pts.
- `specs/025-direct-regression/`, `docs/results/025-direct-regression/`, 4 configs, `docs/campaign-scripts/direct025_queue.sh`, `tests/test_direct025_files.py`: branch `025-direct-regression` head `5528474`. 683 tests pass, ruff clean.
- `docs/HANDOFF-2026-12-10.md`: notes after 024 and 025 added. Still deep reference with `docs/reference/*.md`.

### 026 design (pushed `89eed43`)
- Base arm: direct (pose weight 10,000, final weights, seed 0). Equal steps (8,000) per arm.
- Arms: R reference rerun; Q50 half poses, 20 epochs; H head 1024x3; Q25 quarter poses, 40 epochs. About 60 min each, 4 to 4.5 h total.
- Code change: three opt-in keys, default bit-identical. R must land within 1.0 mm of 79.06 mm, else verdicts provisional.
- Decision table: halving poses costs >= 4.2 mm: next 16k poses. Bigger head gains >= 4.2 mm: next head 1024x3 in VAE. Neither: 30-epoch schedule plus ambiguity analysis.
- 015 never measured pose head (frozen probe on recon-only AE: 175/150/131 mm at 1,600/3,200/6,400 poses). Suspect 1 needs the run.
- Queue fixes 025 defect. Lead has NOT yet read rules adversarially.

### 027 design (pushed `929533a`, worktree `/home/user/sap-fp`)
- Checkpoints: beta 0.1 seed 0 (main), beta 0.3. Both `best.pt`.
- Samplers: N(0, I) check, temperature 0.85 / 0.7, diagonal Gaussian, full Gaussian, full_agg (mu covariance plus mean sigma squared), GMM 10 / 50. References: aggregate posterior, train recon ceiling, val recon, real held-out images.
- Run, 45 to 80 min, peak about 5.5 GB: `cd /home/user/sap-fp && mkdir -p runs && OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=/home/user/sap-fp/src /home/user/strike-a-pose/.venv/bin/python -m strike_a_pose.eval.cli fitted-prior --config configs/smpl_proc_v3/fitted_prior_027.yaml >> runs/fitted_prior_027.log 2>&1`
- Rules, counts of 1024: harness exact 211 and 793 (beta 0.3: 375 and 727). CONFIRMED >= 291 (beta 0.3 >= 455). NOT CONFIRMED <= 251 (<= 415). WEAK between.
- Copy guard: >= 103 samples below val-recon 5th-percentile nn_mse; train recon must get flagged, else guard void.
- Designer doubts for lead to judge: copy reference is val reconstructions not real images; EM init k-means++ (random init stalled 2 of 5); tolerance 1e-3; harness at 2 threads checked bit-identical on first 64 samples only.
- Lead has NOT yet read rules adversarially. Not implemented, not run.

### Open Questions
- [ ] 026 designer was told to check what slice 015 measured about pose count ("8,000 poses is where more-poses gain saturates"). If 015 measured pose head, suspect 1 may be answered already.
- [ ] 60-epoch seed spread unmeasured; 024 covers 10 epochs only.

### Blockers
- 60-epoch runs: container reboots on idle; only tracked background tasks of at most 2 h keep it alive. Not fixed (direction D1).

### Context
- Role chain: lead reasons and judges; Opus designs and advises; Sonnet implements fully specified tasks; Haiku scouts and verifies. Subagents CANNOT spawn agents: lead spawns every tier itself.
- All agents: caveman ultra voice, skill at `/home/user/DomI/skills/caveman/SKILL.md` (`/caveman` slash command not registered; pass path in every brief). Persisted files stay normal English.
- Operator wants: updates only on plan-changing decisions or result verdicts; ELI5; sparse text; decisions via AskUserQuestion cards.
- Lead commits and pushes; implementers never commit. Never main. No PR unless asked. Never commit `assets/`, `data/`, `runs/`.
- Container warm at 2026-12-20 03:30 UTC: dataset, SMPL, `.venv`, anchor marker, 10-epoch checkpoints for beta 0.1 seeds 0/1/2, head-on-z, beta 0.2, beta 0.3, direct seeds 0/1/2, plain AE + head. No 60-epoch checkpoint.
- One training run: 55 to 60 min, peak RSS 6.1 GB. Two fit in one 2 h task only just; plan 2 runs per task at most.
- Noise units: prior valid seed range 40 counts (3.9 pts); test head seed range 2.09 mm; test MSE seed range 5.4 %.
- 027 runs from worktree with main checkout's `.venv`; designer must specify exact command.
- Stop hook nags about untracked files while agents write: leave agent work alone, commit only finished stages.

### Dead ends
- Opus orchestrator owning whole slice (024): no agent-spawn tool, did all work itself. Works, but no Sonnet / Haiku tier.
- `register_repo_root` for DomI: refused, clone at `/home/user/DomI`, session expects `/home/user/domi`.
- Resume of run killed before first checkpoint: fails "no checkpoint.pt", queue then prints false `MEMORY_STOP`. Fix: delete empty run dir, rerun queue. 026 design must fix queue.

### Carried
- [ ] Operator merges PR #1 with merge commit; then stacked PRs for 021 to 025 only when asked (from `docs/HANDOFF-2026-12-10.md`).
- [ ] D1 compute fix for 60-epoch runs (from `docs/reference/next-directions.md`).
- [ ] D4 new goal: ask operator what project is for (same file).

### Next Steps
1. [ ] Runbook step 1 state check (`docs/reference/cloud-runbook.md`); `git worktree list`.
2. [ ] Read both specs' pre-registered rules adversarially before any run; rule on the 027 designer doubts.
3. [ ] 027 first (about 1 h CPU, no training): Sonnet implements block B in `/home/user/sap-fp`, lead commits, run as tracked task. Harness check: N(0, I) must reproduce 211/1024 for seed 0.
4. [ ] 026: Sonnet implements block B in main checkout, lead commits, queue as tracked tasks of at most 2 h, about 4 h total. Start after 027 heavy step or confirm memory headroom.
5. [ ] Results: Sonnet writes README with ELI5 from lead's reading; lead commits. Merge shared doc edits (roadmap, ledger, handoff) when second slice lands: both branch from 025.
6. [ ] Report verdicts to operator, ELI5, sparse; next decision via AskUserQuestion.
7. [ ] Ingest `introspect-2026-12-20.md` into DomI corpus from a DomI-context session.
