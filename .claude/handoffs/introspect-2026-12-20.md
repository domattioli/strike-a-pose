---
date: 2026-12-20
session: session_01DK899ST7Xztm2G4dkk4vDm
repo: strike-a-pose
severity: medium
freq: recurring
issues: []
wasted_min: 95
wasted_tok: 0
missing_skill: null
---

# Session Handoff — strike-a-pose · session_01DK899ST7Xztm2G4dkk4vDm · 2026-12-20

**Task:** slices 024 seed spread, 025 direct regression; start 026 pose limit, 027 fitted prior
**Phase:** implementation
**Progress:** 024 + 025 complete and pushed; 026 + 027 design in flight
**Branch:** 026-pose-limit (worktree 027-fitted-prior)
**Duration:** about 600 min wall-clock across 2026-12-10 and 2026-12-19..20, mostly training
**Tool failures:** 4
**Outcome:** partial

Deposit status: NOT deposited. No open `chore: sync DomI@` issue and no rolling `development → main` PR in strike-a-pose. Record kept tracked here for DomI hub ingest. Votes and new requests not filed (probation; single-session pains). `wasted_tok` not measured.

## Pre-flight

- branch_policy_conflict: none
- mcp_scope_gap: yes (GitHub MCP retired; `gh api` REST only)
- label_scheme_mismatch: no

## What worked (top 3, with evidence)

1. Pre-registered rules sent to lead for adversarial read before results (024; verdicts applied mechanically, `8eaf6af`)
2. Config-only arm design kept recorded controls valid, no rerun (025, `a74792c`, `git diff --quiet c5d962c HEAD -- src/` exit 0)
3. Tracked background task at 2 h cap plus idempotent queue survived 5 passes without a reboot (`data/direct025_queue.log`)

## What didn't (top 3, with evidence)

1. Opus-orchestrates chain: orchestrator had no agent-spawn tool, did all tiers itself (024 final report)
2. Queue misread time-cap kill as OOM, third pass needed (`MEMORY_STOP ... unfinished after a resume (likely OOM)`)
3. Operator got too many, too dense updates; corrected three times ("None of this so far has been relevant to me", "too dense of text")

## Pain corpus (machine-readable)

```yaml
session_id: session_01DK899ST7Xztm2G4dkk4vDm
repo: strike-a-pose
branch: 026-pose-limit
pain_points:
  - pain: Delegated Opus orchestrator could not spawn Sonnet or Haiku agents, so the operator's tiered delegation rule failed silently until its final report.
    frequency: once
    severity: medium
    evidence: "024 report: No subagent spawn tool was available, so I implemented everything myself"
    existing_skill_should_have_caught_it: none
    missing_skill_would_have_prevented_it: none — process gap
    domi_issue: null
    saved_time_estimate_min: 15
  - pain: Training queue treats a run killed by the 2 h task cap before its first checkpoint as out-of-memory and stops.
    frequency: once
    severity: medium
    evidence: "config error: cannot resume runs/ae-l128-direct-e10-seed2-...: no checkpoint.pt"
    existing_skill_should_have_caught_it: none
    missing_skill_would_have_prevented_it: none — process gap
    domi_issue: null
    error_sig: "cannot resume .*no checkpoint\\.pt"
    saved_time_estimate_min: 60
  - pain: /caveman slash command unavailable in cloud session; register_repo_root refused the DomI clone because of path case (/home/user/DomI vs /home/user/domi), so DomI skills had to be read by path.
    frequency: recurring-this-session
    severity: low
    evidence: "register_repo_root: directory \"/home/user/DomI\" does not match the managed session's clone target \"/home/user/domi\""
    existing_skill_should_have_caught_it: plugin-install-with-vendored-fallback
    missing_skill_would_have_prevented_it: none — process gap
    domi_issue: null
    error_sig: "does not match the managed session's clone target"
    saved_time_estimate_min: 5
  - pain: Stop hook asked to commit untracked files five times while a background agent was mid-write; committing would have captured half-written work.
    frequency: recurring-this-session
    severity: low
    evidence: "Stop hook feedback: There are untracked files in the repository. Please commit and push"
    existing_skill_should_have_caught_it: none
    missing_skill_would_have_prevented_it: none — process gap
    domi_issue: null
    saved_time_estimate_min: 5
  - pain: Lead sent status updates the operator did not want and wrote them too densely; operator had to restate the preference three times.
    frequency: recurring-this-session
    severity: medium
    evidence: "operator: only update me when decisions have been made that affect the plan"
    existing_skill_should_have_caught_it: caveman
    missing_skill_would_have_prevented_it: none — process gap
    domi_issue: null
    saved_time_estimate_min: 10
```
