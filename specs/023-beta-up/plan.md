# Implementation Plan: Beta up

**Branch**: `023-beta-up` | **Date**: 2026-12-09 | **Spec**: [spec.md](spec.md)

## Summary

Paired SHORT runs testing "raise β" on the 128-d VAE with pose head λ 0.03 on μ: arm A β 0.3,
arm B β 0.2, 10 epochs each, seed 0; control = the recorded V1-short (β 0.1) from slice 022,
reused because the training code is unchanged (checked). Each arm: train, then 1,024 N(0, I)
prior samples. No code change: six configs, one queue script, one test file. Primary verdict
A vs control prior valid at 2 sd, fixed in spec.md Q5 before any run. ≈ 113 min in one ≤ 2 h
tracked task.

## Technical Context

Python ≥ 3.11, PyTorch CPU, pytest, ruff (line 100). No new dependency. 4 vCPU, 12 GB memory.
The container **reboots when the session is idle**: the queue must run as ONE tracked background
command (Bash `run_in_background`, timeout 7,200,000 ms) and the session must not be left idle
while it runs. `data/` holds the smpl_proc_v3 dataset (complete), `runs/` holds the 022 short
runs (control included), `data/headz022_anchor.ok` holds the 022 anchor.

## Constitution Check

- I Library-first: no library change; comparison uses the existing `compare_prior`. PASS.
- II CLI / config: arms are committed configs; queue script. PASS.
- III Reproducibility: seed 0, same data (content hash pinned and re-verified), same code as the
  control (training-code check), idempotent resumable queue. PASS.
- IV Test-first: `tests/test_beta023_files.py` written before the configs and queue, run red.
  PASS.
- V Honest evaluation: comparison rule, cut points (249 / 175), guard rails, decision rule and
  expectation fixed in spec.md before the run; limits stated; test split scored once per arm;
  selection unchanged (val loss, `best_val`). PASS.
- VI Simplicity: one key changed per arm (`beta`). PASS.

## Files

All new; implementer (tasks.md B1, B2). Nothing else changes.

- `configs/smpl_proc_v3/ae_l128_vae_beta0.3_pose_l0.03_e10.yaml` (A train)
- `configs/smpl_proc_v3/ae_l128_vae_beta0.2_pose_l0.03_e10.yaml` (B train)
- `configs/smpl_proc_v3/sample_l128_vae_beta0.3_pose_l0.03_e10.yaml` (A sample)
- `configs/smpl_proc_v3/sample_l128_vae_beta0.2_pose_l0.03_e10.yaml` (B sample)
- `configs/smpl_proc_v3/ae_l128_vae_beta0.1_pose_l0.03_e10_c023.yaml` (control rerun, only used
  if the training-code check fires)
- `configs/smpl_proc_v3/sample_l128_vae_beta0.1_pose_l0.03_e10_c023.yaml` (its sample)
- `docs/campaign-scripts/beta023_queue.sh`
- `tests/test_beta023_files.py`

Tests that enumerate files (checked 2026-12-09): `tests/test_train_config.py::
test_shipped_configs_load` is an explicit list (not extended; B1 covers the new files);
`tests/test_capsule.py` globs only `configs/capsule_proc_*/*.yaml`. No test globs
`configs/smpl_proc_v3/` or `docs/campaign-scripts/`.

## Control (reused) and the training-code check

`D=docs/results/022-head-on-z`:

- train `$D/ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T223100Z`
  (`run_info.json` `git.commit` = `c5d962c56b4cd3b60755ebf6ef6936be88a74632`, dirty false)
- sample `$D/sample-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T232503Z` (same commit)

**Check** (lead ran it 2026-12-09 at `880ed35`: exit 0, no difference; the queue repeats it in
its preflight at run time, against the commit read from the control's `run_info.json`):

    git diff --quiet c5d962c56b4cd3b60755ebf6ef6936be88a74632 HEAD -- src/ uv.lock pyproject.toml

- exit 0 → reuse the control; second arm = B (β 0.2).
- exit 1 → training or sampling code (or a dependency) changed: second arm = **control rerun**
  (`*_e10_c023.yaml`, run names `…-e10-c023-smpl_proc_v3`) in place of B; the primary test uses
  the rerun control; B is NOT-RUN in this slice. The queue logs `CONTROL_RERUN` and the diff
  stat. The working tree must also be clean under `src/` (`git diff --quiet HEAD -- src/`), else
  the queue stops with `QUEUE_INCOMPLETE: src/ dirty`.

Operator named `src/`; the lead adds `uv.lock` and `pyproject.toml` (spec Q3).

## Data check

Before the run the queue verifies, as `headz022s_queue.sh` does, that
`manifest_content_sha256(load_manifest("data/generated/smpl_proc_v3"))` equals the split pin
`d3cc3594061d300552d9050f250bbd1c3bdbe5fc113033160d42d0c4a27b88f7` and that
`data/headz022_anchor.ok` contains `ANCHOR_OK` (dataset unchanged since 022, marker reused; no
new baseline anchor). The lead additionally records the hash check result in the README.

## Campaign

Prerequisites: B1–B2 merged green; `git status` clean; no queue holds `data/smpl_queue.lock`.

    cp docs/campaign-scripts/beta023_queue.sh data/beta023_queue.sh && chmod +x data/beta023_queue.sh

Then ONE tracked background command (Bash tool, `run_in_background: true`,
`timeout: 7200000`):

    sh data/beta023_queue.sh 2>&1 | tee -a data/beta023_queue.log

Do **not** use `watchdog.sh` (it loops and outlives the tracked task); do not run any other queue
meanwhile. Keep the session active (check the log, e.g. with Monitor on `QUEUE_DONE` /
`QUEUE_INCOMPLETE` / `MEMORY_STOP`) so the container does not reboot.

Order: preflight (≈ 1 min) → train A (≈ 54 min incl. end-of-run eval) → sample A (≈ 2 min) →
train B (≈ 54 min) → sample B (≈ 2 min) → `QUEUE_DONE`. Total ≈ 113 min of 120.

### If arm B cannot finish

A runs and is sampled first, so a task that ends during B (timeout, reboot) still leaves a
complete A record and the **primary verdict** (A vs control). B is then reported
**INCOMPLETE** — unless the operator approves a second tracked task (same command, same timeout):
the queue is idempotent (A is skipped as done; B resumes from its last end-of-epoch
`checkpoint.pt` via `strike-a-pose-train --resume`, which equals an uninterrupted run; the
sample follows). A partial epoch is lost and recomputed. The OOM guard writes `resume_tried`
with the boot id only on a resume, so a resume after a reboot is not counted as OOM; a second
failed resume on the same boot stops with `MEMORY_STOP`.

## Results (lead, after `QUEUE_DONE` or after the task ends)

Copy to `docs/results/023-beta-up/` (`R=docs/results/023-beta-up`): per train run
`config.yaml history.csv metrics.json recon_val.png run_info.json`; per sample run
`config.yaml run_info.json samples.json samples.png`. Never copy checkpoints, never
`assets/smpl/`. Then compute from the copies:

    uv run --locked python - <<'EOF'
    import csv, glob
    from strike_a_pose.eval.generative import compare_prior, load_gen_entry
    D = "docs/results/022-head-on-z"; R = "docs/results/023-beta-up"
    one = lambda p: (sorted(glob.glob(p)) or [None])[-1]
    runs = {
        "C (b0.1)": (D + "/ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T223100Z",
                     D + "/sample-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T232503Z"),
        "B (b0.2)": (one(R + "/ae-l128-vae-beta0.2-pose-l0.03-e10-smpl_proc_v3-*"),
                     one(R + "/sample-l128-vae-beta0.2-pose-l0.03-e10-smpl_proc_v3-*")),
        "A (b0.3)": (one(R + "/ae-l128-vae-beta0.3-pose-l0.03-e10-smpl_proc_v3-*"),
                     one(R + "/sample-l128-vae-beta0.3-pose-l0.03-e10-smpl_proc_v3-*")),
    }
    e = {k: load_gen_entry(k, t, s) for k, (t, s) in runs.items() if t and s}
    for k, x in e.items():
        kl = list(csv.DictReader(open(runs[k][0] + "/history.csv")))[-1]["train_kl"]
        print(k, f"valid {round(x.prior_valid * x.prior_n)}/{x.prior_n} = {x.prior_valid:.4f}",
              "head val/test", x.head_mm, "mse val/test", x.mse, "train_kl", kl)
    for k in ("A (b0.3)", "B (b0.2)"):
        if k in e:
            lab, d, sd = compare_prior(e[k], e["C (b0.1)"])
            print(f"{k} vs C prior: {lab} (diff {d:+.4f}, sd {sd:.4f}, {d / sd:+.1f} sd)")
    EOF

(If the control was rerun, replace the C paths by the `…-e10-c023-…` copies.) Guard rails per
spec Q6 (test head ≤ 84.4009 mm, test MSE ≤ 0.002189775), dose-response per Q5, decision per Q8.
Write `docs/results/023-beta-up/README.md` in the style of `docs/results/022-head-on-z/README.md`:
verdict line, table (arm | β | prior valid | test head | test MSE | train KL), secondary line,
dose-response note, guard rails with PASS / FAIL, 021 bars (descriptive), training-code check
and content-hash check results, stated limits (spec Q7), recommendation (Q8), expectation vs
outcome (Q9), and an **ELI5** section. Then the roadmap bullet and tick tasks C001–C003.

## Conflict section

`specs/roadmap.md` may be edited elsewhere: 023 only appends bullets; on rebase keep both.
023 never edits README.md, `docs/HANDOFF.md`, `src/`, or 022's files (other than the 022 task
ticks committed with this design).

## Complexity Tracking

None.
