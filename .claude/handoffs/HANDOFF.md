# HANDOFF: strike-a-pose

## As of
2026-12-20, 026-pose-limit, 026 design 89eed43, 027 design 929533a

## Open
- [ ] Slice 026 pose limit: design pushed 89eed43; next implement, run about 4 h, write up (since 2026-12-20, `2026-12-20-pose-limit-fitted-prior.md`)
- [ ] Slice 027 fitted prior diagnostic: design pushed 929533a in worktree `/home/user/sap-fp`; next implement, run about 1 h, write up (since 2026-12-20, `2026-12-20-pose-limit-fitted-prior.md`)
- [ ] D1 compute fix: 60-epoch run cannot finish in cloud container (since 2026-12-10, `docs/reference/next-directions.md`)
- [ ] Ingest `introspect-2026-12-20.md` into DomI corpus (since 2026-12-20)

## Pending
- [ ] PR #1 merge with merge commit: waiting on operator
- [ ] Stacked PRs for 021 to 025: waiting on operator request, after PR #1
- [ ] D4 new goal: waiting on operator direction

## Blocked
- [ ] Any 60-epoch experiment: blocked by container reboot on idle, 2 h task cap

## Closed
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
Today: see `2026-12-20-pose-limit-fitted-prior.md`
Older: see `../../docs/HANDOFF-2026-12-10.md`: deep reference, rules, traps, runbook pointers

- 2026-12-20 [`2026-12-20-pose-limit-fitted-prior.md`](2026-12-20-pose-limit-fitted-prior.md): 024 + 025 done, 026 + 027 in design
