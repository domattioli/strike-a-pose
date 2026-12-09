# 023 beta up — paired short runs (10 epochs, seed 0)

Primary verdict: **HELPS** — A (β 0.3) 375/1024 = 36.6 % vs control (β 0.1) 211/1024 = 20.6 %;
diff +16.0 pts, sd 1.97 pts, +8.1 sd (cut point 249).
**MSE guard rail broken by both arms → decision rule Q8.3: recommend recording 021 as PARTIAL
final and closing the generative-prior goal** (operator decides).

| arm | β | prior valid | test head | test MSE | train KL |
|---|---|---|---|---|---|
| C (recorded, 022) | 0.1 | 211/1024 = 20.6 % | 79.40 mm | 0.002086 | 264.2 |
| B | 0.2 | 362/1024 = 35.4 % | 78.92 mm | 0.002239 | 178.4 |
| A | 0.3 | 375/1024 = 36.6 % | 79.77 mm | 0.002350 | 140.8 |

- Secondary: B vs C **HELPS** (+14.7 pts, sd 1.96, +7.5 sd).
- Dose-response: valid is monotone in β (20.6 → 35.4 → 36.6 %) but nearly flat from 0.2 to 0.3
  (A − B = +1.3 pts, within noise). KL falls as expected (264 → 178 → 141).
- Failure mix: fragmented bodies fall (599 → 457 → 338) while area failures rise at β 0.3
  (214 → 205 → 311).
- Guard rails vs control: head ≤ 84.40 mm — A PASS, B PASS. MSE ≤ 0.002190 — **A FAIL (+12.7 %),
  B FAIL (+7.4 %)**.
- Recon valid (val, descriptive): C 77.4 %, B 73.4 %, A 71.0 %.
- 021 bars (descriptive only, 10-epoch models): valid ≥ 0.56 not reached by any arm.
- Checks: training code unchanged since control commit c5d962c (queue preflight: "control
  reused"); manifest content hash = pin d3cc3594…; anchor marker of 2026-12-02 reused.
- Limits (Q7): one training seed, seed-to-seed spread unmeasured; 10 epochs may not transfer to
  60; the 2 sd test covers sampling noise only.
- Expectation vs outcome (Q9): expected A ≈ 30–40 % valid — outcome 36.6 %, as expected. The
  named risk (rails: more β → blurrier images) materialised on MSE.

## ELI5
β is a knob that makes the model keep its internal code tidy. Turning it up made random drawings
much better: proper bodies went from about 1 in 5 to more than 1 in 3. But it has a price: the
model's copies of real pictures got blurrier — 7 % worse at the middle setting and 13 % worse at
the high one, both past the 5 % limit we set beforehand. The pose reading stayed fine. So the
knob trades picture sharpness for better random bodies; it does not give both. By the rule fixed
before the run, the recommendation is to stop here and record the goal as partly met.
