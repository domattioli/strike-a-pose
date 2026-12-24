# HANDOFF: strike-a-pose

## As of
2026-12-24, `development` (all of slices 001 to 036 and `main`); training of this model line is over; browser demo live

## Open
- [ ] `main` still shows the old front page: the operator chose one `development` branch and no pull request to `main` for now (2026-12-24)
- [ ] `001-kill-test-mvp` (October 2026, 64 commits) is a separate first implementation under the same package name. It is not in `development`: merging it would clash with the current code. Kept as its own branch
- [ ] Long-horizon seed spread: unmeasured for arm D and for prior validity. The closest recipe (plain AE, pose head 0.03, v3, 48,000 steps) has two seed pairs, 0.35 and 0.31 mm apart on test head, which suggests a small head spread and proves none. 032 V cleared its bar by 0.16 mm and 033 S by 3 samples, each on one seed (since 2026-12-21)
- [ ] `Conv_AE-Human_Pose`: PR #3 and issues #4, #5 closed 2026-12-22 with a link to `docs/predecessor/README.md`; the archive switch in the repository settings is still the operator's to flip (the cloud session may not change settings)
- [ ] 60-epoch seed spread unmeasured; 024 covers 10 epochs only (since 2026-12-20)
- [ ] D1 compute fix: 60-epoch run cannot finish in cloud container (since 2026-12-10, `docs/reference/next-directions.md`)
- [ ] Ingest `introspect-2026-12-20.md` and `introspect-2026-12-24.md` into DomI corpus (since 2026-12-20)
- [ ] Demo untested in Safari, Firefox and on a real phone (since 2026-12-24)
- [ ] 17 merged branches here and `feat/strike-a-pose` on the site repo: operator deletes them, the cloud session gets HTTP 403 (since 2026-12-24)

## Pending
- [ ] Optional sequel, not planned: latent diffusion on K48v5's 128 numbers, or saving the 035 mixture as a usable sampler

## Blocked
- [ ] Any 60-epoch experiment: blocked by container reboot on idle, 2 h task cap. Evidence from 030: four chained 2 h tasks finished a 48,000-step run (6.05 h) with three resumes and no MEMORY_STOP, so a 60-epoch run on v3-sized data (about 7 h) is feasible as a queue of four to five tasks

## Closed
- [x] Slice 035 fitted prior on K48v5: 680 of 1,024 valid vs 341 from N(0, I), pass mark 606 (F PASS), copy count 26; 874 vs 405 at threshold 0.15. No training (closed 2026-12-23)
- [x] Checkpoints K48v5, K48b2, P48v5 stored in the private `smpl-assets` repository, branch `strike-a-pose-models`, with SHA-256 (closed 2026-12-23)
- [x] PR #1 (slices 001 to 020) merged into `main` as d24e825, with the operator's one-time approval (closed 2026-12-23)
- [x] D4 purpose: the operator calls it a portfolio piece, finished research that will not be published as a paper (closed 2026-12-23)
- [x] Slice 034 beta 0.2 on v5: K48b2 valid 41.33 % vs K48v5 33.45 % of 4,096 fresh samples (S UNCLEAR, +7.89 points, bar +9.0); test head 50.82 mm (P POSE_HELD); test MSE 1.095 of K48v5's (Q SHARP_PAID); H0 REPRODUCED on both machines; 9 of 11 tasks (closed 2026-12-23)
- [x] Slice 033 kept model on v5: K48v5 test head 51.89 mm vs V1 64.80 mm (V GAIN_CARRIES, dV -12.91 mm); prior valid 341 vs 426 of 1,024 (S VALID_DOWN MARGINAL, 3 counts past the bar, one seed); test MSE ratio 0.87 (Q RAIL_HELD); H0 REPRODUCED before and after a container restart, B0 EXACT; 5 of 6 tasks (closed 2026-12-22)
- [x] Slice 032 v5 superset: P48v5 (25,600 poses, 48,000 steps) test 48.79 mm vs P48 53.15 mm (V POSES_HELP, dV -4.36 mm, 0.16 mm past the bar, one seed); gap 14.64 to 6.42 mm (G GAP_NARROWS, dg -8.22 mm); R0, X0 REPRODUCED exact, C0 COMMON; 4 of 6 tasks (closed 2026-12-21)
- [x] Slice 031 disk loader: opt-in `train_images: disk` reproduces P24 exactly (E LOADER_EXACT, metrics byte-equal, weights equal); SPEED_OK (592 s vs 722 s per epoch); MEM5_FITS (peak 6,217 MB, projected v5 6,627 MB); training-code guard base now 5020624 (closed 2026-12-21)
- [x] Slice 030 long run on more poses: P48 (48,000 steps) test 53.15 mm vs P24 58.18 mm (H HORIZON_HELPS, dH -5.03 mm); gap 9.18 to 14.64 mm (G GAP_WIDENS, dg +5.45 mm); C0 COMMON, R0 and X0 REPRODUCED exact (closed 2026-12-21)
- [x] Next slice after 029: the row that fired (long run on more poses) ran as written; became 030 (closed 2026-12-21)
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
- `development` is the one working branch; new work starts there, not on a new stack of slice branches (operator, 2026-12-24).
- Never work on `main` and never merge into it: `main` stays the operator's. Elsewhere the agent may merge its own pull requests once their checks pass; pull requests still only on request (operator, 2026-12-22, with `Stage: prototype` in `AGENTS.md`).
- Never commit SMPL file, `assets/`, `data/`, `runs/`: licence.
- Lead judges, Opus designs, Sonnet implements, Haiku scouts; lead spawns every tier: subagents cannot spawn.
- Caveman ultra for all agent chat; persisted files normal English: operator rule 2026-12-10.
- Operator updates only on plan change or verdict; ELI5; sparse; decisions as question cards: operator rule.
- Rules and cut points fixed in spec before any result: pre-registration.
- 10-epoch and 60-epoch numbers never compared: LR horizon differs.
- Long jobs as one tracked background task, at most 2 h: only pattern that survives.
- No model identifier in pushed files beyond commit trailer.

## Handoff index
Latest results: see `../../docs/results/035-fitted-prior-v5/README.md`
Older: see `../../docs/HANDOFF-2026-12-10.md`: deep reference, rules, traps, runbook pointers

- 2026-12-24 [`2026-12-24-demo-live.md`](2026-12-24-demo-live.md): demo live, session closed
- 2026-12-21 [`2026-12-21-poses-v5-mid-run.md`](2026-12-21-poses-v5-mid-run.md): 030 + 031 done, 032 mid-run (superseded: 032 finished, all next steps done but the operator's choice)

## Browser demo (2026-12-24)

- Code in `demo/`; build steps, results and traps in `demo/README.md`. Live since 2026-12-24 at https://domattioli.com/projects/strike-a-pose/ (site pull request 119, approved by the operator).
- Decided by the operator: opens on the Santa example; slims to a standard body; the outline follows the drag; little text; the dice toy is out.
- The site's Strike a pose card opens it; the resume's UVA entry links to that card. The 3D Neural Rendering card stays locked and links across.
- The dances line has softer wording, the operator's choice: the DomI code credits other pose readers.
- Not tested: Safari, Firefox, a real phone.
- Still open: 17 merged branches here, and `feat/strike-a-pose` on the site repo, could not be deleted from the cloud session (HTTP 403).
