# Data Model: Head on z (slice 022)

## Config (`train/config.py`)

```python
POSE_INPUTS = ("mu", "z")  # spec 022 FR-001: what the pose head reads in training
LEGACY_VALUES[...]:
    # spec 022 pose head input: runs before it read mu
    "pose_input": "mu",
TrainConfig (after gradient_weight):
    # spec 022 head input ("mu": spec 018 / 021, bit for bit; "z": the decoder's sampled z)
    pose_input: str = "mu"
_STRS: + "pose_input"            # non-empty string, else "pose_input: must be a non-empty string"
_check (after the `beta: needs variational: true` check):
    if cfg.pose_input not in POSE_INPUTS:
        raise ConfigError(f"pose_input: one of {list(POSE_INPUTS)}, got {cfg.pose_input!r}")
    if cfg.pose_input == "z" and not cfg.variational:
        raise ConfigError("pose_input: 'z' needs variational: true")
    if cfg.pose_input == "z" and cfg.pose_weight == 0:
        raise ConfigError("pose_input: 'z' needs pose_weight > 0")
```

## Objective (`train/objective.py`)

```python
pose_input: str = "mu"  # spec 022 FR-001 (last field, after gradient_weight)
from_config: ... gradient_weight=cfg.gradient_weight, pose_input=cfg.pose_input
```

## `train_epoch` (trainer.py; only the pose block changes)

```python
        if pose is not None:  # spec 018 / 021: head on mu; spec 022 FR-002: or on the decoder's z
            h_in = z if obj.pose_input == "z" else mu
            pl = pose_loss(pose.head(h_in), pose.targets[idx], pose.active)
            loss = loss + obj.pose_weight * pl
            pose_total += float(pl.detach()) * len(idx)
```
Docstring: replace "(spec 018; the head reads mu, never z)" by "(spec 018; the head reads mu,
or with ``pose_input`` "z" the decoder's z, spec 022 FR-002)". Bitwise: with "mu" the operand is
the same tensor `mu`; one Python comparison, no float op, no RNG draw.

## Records (trainer.py `_train_and_evaluate`)

- `training.objective` = `{"weight_decay": …, **asdict(objective)}` (unchanged code) → now
  includes `"pose_input"`.
- `metrics["pose_head"]` gains `"pose_input": cfg.pose_input` after `"pose_weight"`.
- `config.yaml`, checkpoint `config`: `cfg.to_dict()` (unchanged code) → include `pose_input`;
  resume of a pre-022 run dir fills `"mu"` from `LEGACY_VALUES`.

## `eval/generative.py` (version 2)

```python
GENERATIVE_VERSION = 2  # 2 (spec 022): --names / --versus / --tried; a report without them writes 1
OPERATOR_STEP = "capacity or beta (operator)"
EXHAUSTED = "operator decision"  # every candidate of a failing axis was tried
NEXT_CANDIDATES = {  # spec 022 Q8: per failing axis, in order; the first untried is recommended
    "pose": ("beta 0.03",),
    "pixel": ("beta 0.03",),
    "valid": ("head on z", OPERATOR_STEP),
    "margin": ("head on z", OPERATOR_STEP),
}
NEXT_STEP = {a: c[0] for a, c in NEXT_CANDIDATES.items()}  # 021 name kept (same values)
STEPS = ("head on z", "beta 0.03", OPERATOR_STEP)  # valid --tried values
# Operator ruling 2026-11-03: generation steps before "beta 0.03"; spec 022 keeps it.
STEP_ORDER = ("head on z", OPERATOR_STEP, "beta 0.03", EXHAUSTED)

def goal_verdict(checks, tried: tuple[str, ...] = ()) -> tuple[str, list[str], str]:
    bad = [t for t in tried if t not in STEPS] -> ValueError(f"unknown step {bad[0]!r}")
    INCOMPLETE / GOAL-MET exactly as 021 (tried ignored)
    PARTIAL: for each failing axis the first candidate not in tried, else EXHAUSTED;
             next = "; ".join(s for s in STEP_ORDER if s in steps)
```
With `tried=()` every result equals 021's (first candidates are 021's `NEXT_STEP`, and
STEP_ORDER restricted to {"head on z", "beta 0.03"} keeps 021's order).

## `scripts/generative.py report` (additions)

```
--names A B          labels of the --v1 / --v2 entries (default V1 V2)
--versus NAME        repeatable; NAME of an --extra entry
--tried STEP         repeatable; argparse choices=STEPS
```
- Entries: `load_gen_entry(A, *a.v1)`, `load_gen_entry(B, *a.v2)`, extras as 021.
- Duplicate name among A, B and the extra names → stderr `error: duplicate entry name 'X'`,
  exit 2. `--versus NAME` not an extra name → stderr `error: --versus 'NAME' is not an --extra
  name`, exit 2. Both checks after loading, before any stdout.
- stdout: per split `## <split>` + table (as 021); then `"\n\n"`; then the lines
  `<B> vs <A> prior: <label> (diff <+.3f>, sd <.3f>)` (021 line, `compare_prior(A, B)`), then
  for each `--versus NAME` in given order `<A> vs <NAME> prior: <label> (diff <+.3f>, sd
  <.3f>)` with `compare_prior(A, NAME)` (diff = A − NAME); then
  `VERDICT <verdict> failing=<…> next=<…>` with `goal_verdict(checks, tuple(a.tried or ()))`.
- JSON: `new = a.names is not None or bool(a.versus) or bool(a.tried)`;
  `{"generative_version": GENERATIVE_VERSION if new else 1, "verdict", "failing", "next",
  "checks", "goal_line_pixel", "compare", **({"names": [A, B], "versus": {NAME: {"label",
  "diff", "sd"}}, "tried": [...]} if new else {}), "entries"}` (key order as written; NaN →
  null as 021).
- Without the new flags stdout and JSON are byte-identical to 021 (test T020
  `test_cli_report_reproduces_021`).
