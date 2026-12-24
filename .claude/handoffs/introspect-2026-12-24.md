---
date: 2026-12-24
session: 01DK899ST7Xztm2G4dkk4vDm
repo: strike-a-pose
severity: medium
freq: 3
issues: []
wasted_min: unknown
wasted_tok: unknown
missing_skill: none
---

```yaml
pain_points:
  - pain: The photo tool crashed on pictures whose width is not a multiple of 4, and its next call froze the page; the operator hit both before the tests did.
    cause: Tests used few photo sizes and ran the tool on the page's main thread.
    missing_skill_would_have_prevented_it: none
    domi_issue: null
  - pain: Two other sessions changed the same work at the same time (a dancer on the preview page, a second Strike a pose card on the site), which caused a rejected publish and a merge conflict.
    cause: Parallel sessions on one topic with no shared claim on the files.
    missing_skill_would_have_prevented_it: none
    domi_issue: null
  - pain: The site's CI type check ran out of memory on minified vendor files although the local check passed.
    cause: The local machine allows a larger heap than the CI runner, and the vendor folder was not excluded.
    missing_skill_would_have_prevented_it: none
    domi_issue: null
```

checkpoint: 01DK899ST7Xztm2G4dkk4vDm#1

Worked: version checks on publish stopped an overwrite of another session's change. A drawing made for the demo removed the picture-rights question.
