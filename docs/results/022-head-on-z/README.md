# 022 head on z — short paired run (amendment-short.md)

Verdict: **HURTS** (pre-registered rule: V3-short vs V1-short prior valid, 2 sd).

| arm | pose head reads | prior valid (1024, seed 0) | test head | test MSE |
|---|---|---|---|---|
| V1-short | mu | 211/1024 = 20.6 % | 79.4 mm | 0.00209 |
| V3-short | z  | 109/1024 = 10.6 % | 79.1 mm | 0.00205 |

diff = −10.0 pts, sd = 1.59 pts → −6.3 sd. Both arms 10 epochs, identical except `pose_input`.
Failures in V3 are mostly broken-up bodies (fail_components 701 vs 599).
Descriptive only: 10-epoch numbers are not comparable with the 60-epoch V1 (41.6 %) / V2 (46.0 %).
Probe and round trip not run (budget). The 60-epoch V3 attempt was abandoned at epoch 4 because the
container rebooted whenever the session was idle.

Anchor: baselines reproduce all 98 recorded values; the only difference is the new `boundary_f1`
key (spec 020), absent from the 2026-10-23 record — ruled a pass.

## ELI5
We tried teaching the pose-reader from the "blurry" version of the code instead of the clean one,
hoping that would make random drawings look more like real people. It did the opposite: with the
clean version, about 1 in 5 random drawings were proper bodies; with the blurry version only 1 in 10.
Next idea: change the code size or β (operator's choice).
