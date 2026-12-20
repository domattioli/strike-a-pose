# HANDOFF: strike-a-pose

## As of
2026-12-20, 029-more-poses (from 028-schedule-ambiguity), 029 results commit "029: results", 028 results 8a61777

## Open
- [ ] Next slice after 029: table row fired "POSES_HELP + GAP_NARROWS": P48, arm D on `smpl_proc_v4` at 30 epochs = 48,000 steps (about 6.5 h, four tasks); waiting on operator choice (since 2026-12-20, `2026-12-20-results-029.md`)
- [ ] D1 compute fix: 60-epoch run cannot finish in cloud container (since 2026-12-10, `docs/reference/next-directions.md`)
- [ ] Ingest `introspect-2026-12-20.md` into DomI corpus (since 2026-12-20)

## Pending
- [ ] PR #1 merge with merge commit: waiting on operator
- [ ] Stacked PRs for 021 to 025: waiting on operator request, after PR #1
- [ ] D4 new goal: waiting on operator direction

## Blocked
- [ ] Any 60-epoch experiment: blocked by container reboot on idle, 2 h task cap

## Closed
- [x] Slice 029 more poses: at equal steps (24,000) doubling train poses to 12,800 reads 58.18 mm vs 65.66 mm (V POSES_HELP, -7.48 mm); gap 21.84 to 9.18 mm (G GAP_NARROWS); C0 COMMON, X0 REPRODUCED exact (closed 2026-12-20)
- [x] Next slice after 028: operator chose more poses at the long run over the fired row; lead ruled equal steps (15 epochs on v4); became 029 (closed 2026-12-20)
- [x] Slice 028 schedule and ambiguity: S HORIZON_HELPS (30 epochs 65.66 mm vs 78.96 mm, -13.31 mm), train fit 43.82 mm, gap widened to 21.84 mm; A1 MIRROR_MINOR (0.10 mm), A2 VIEW_DEPENDENT (8.46 mm), A3 DEPTH_MATERIAL (10.69 mm, uncalibrated); AMB YES (depth metric only) (closed 2026-12-20)
- [x] Shared docs reconciled: 027-fitted-prior merged into 026-pose-limit at 73698f3, operator choice (closed 2026-12-20)
- [x] Next slice after 026: operator chose longer training over the fired "more poses" row; became 028 (closed 2026-12-20)
- [x] Slice 026 pose limit: R0 REPRODUCED exact, S1 POSES_MATTER (+9.86 mm at half the poses), S2 HEAD_DOES_NOT (+9.28 mm, larger head under-fits) (closed 2026-12-20)
- [x] Slice 027 fitted prior: R1 CONFIRMED at both betas (GMM50 523 and 499 of 1024 vs prior 211 and 375); beta 0.3 mostly scale (T 0.7 gives 634); descriptive only (closed 2026-12-20)
- [x] Slice 025 direct regression: TIE, 78.96 mm vs 80.65 mm, margin 4.2 mm (closed 2026-12-20)
- [x] Slice 024 seed spread: range 3.9 pts, 022 / 023 verdicts stand (closed 2026-12-10)
- [x] 021 generative goal: PARTIAL final, 41.6 % vs 56 % bar (closed 2026-12-10)
- [x] Slice 023 beta up: helps validity, breaks MSE rail (closed 2026-12-09)
- [x] Slice 022 head on z: HURTS (closed 2026-12-02)

## Standing decisions
- Never work on main; PRs only on request; never merge: operator rule.
- Never commit SMPL file, `assets/`, `data/`, `runs/`: licence.
- Lead judges, Opus designs, Sonnet implements, Haiku scouts; lead spawns every tier: subagents cannot spawn.
- Caveman ultra for all agent chat; persisted files normal English: operator rule 2026-12-10.
- Operator updates only on plan change or verdict; ELI5; sparse; decisions as question cards: operator rule.
- Rules and cut points fixed in spec before any result: pre-registration.
- 10-epoch and 60-epoch numbers never compared: LR horizon differs.
- Long jobs as one tracked background task, at most 2 h: only pattern that survives.
- No model identifier in pushed files beyond commit trailer.

## Handoff index
Today: see `2026-12-20-results-029.md`
Older: see `../../docs/HANDOFF-2026-12-10.md`: deep reference, rules, traps, runbook pointers

- 2026-12-20 [`2026-12-20-pose-limit-fitted-prior.md`](2026-12-20-pose-limit-fitted-prior.md): 024 + 025 done, 026 + 027 in design
- 2026-12-20 [`2026-12-20-results-026-027.md`](2026-12-20-results-026-027.md): 026 + 027 implemented, run, written up
- 2026-12-20 [`2026-12-20-results-028.md`](2026-12-20-results-028.md): 027 merged into 026, 028 designed, run, written up
- 2026-12-20 [`2026-12-20-results-029.md`](2026-12-20-results-029.md): 029 designed, run, written up
