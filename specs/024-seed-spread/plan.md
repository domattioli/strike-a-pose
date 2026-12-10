# Implementation Plan: Seed spread

Spec: [spec.md](spec.md). Branch `024-seed-spread` from `023-beta-up` (`03e3652`). No code
change: four (six with the conditional rerun) configs, one queue, one file-level test, results.

## Files

| File | New | Content |
|---|---|---|
| `configs/smpl_proc_v3/ae_l128_vae_beta0.1_pose_l0.03_e10_seed1.yaml` | yes | control + `seed: 1`, run name `ae-l128-vae-beta0.1-pose-l0.03-e10-seed1-smpl_proc_v3` |
| `configs/smpl_proc_v3/ae_l128_vae_beta0.1_pose_l0.03_e10_seed2.yaml` | yes | control + `seed: 2`, run name `…-e10-seed2-smpl_proc_v3` |
| `configs/smpl_proc_v3/ae_l128_vae_beta0.1_pose_l0.03_e10_c024.yaml` | yes | control, run name `…-e10-c024-smpl_proc_v3` (spec Q2 only) |
| `configs/smpl_proc_v3/sample_l128_vae_beta0.1_pose_l0.03_e10_{seed1,seed2,c024}.yaml` | yes | control sample config, own run name and checkpoint placeholder |
| `docs/campaign-scripts/seed024_queue.sh` | yes | queue (below) |
| `tests/test_seed024_files.py` | yes | file-level test (tasks T010) |
| `docs/results/024-seed-spread/` | yes | records + README after the run |

Glob safety: the queue's `latest` looks for `runs/<prefix>-2026*`. The control prefix
`ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3` followed by `-2026` is not a prefix of the new
`…-e10-seed1-…`, `…-e10-seed2-…`, `…-e10-c024-…` names, and vice versa, so neither the 022 run
still in `runs/` nor any 023 run can be picked up.

## Queue (`docs/campaign-scripts/seed024_queue.sh`)

Copy of `beta023_queue.sh` with these differences:

- Header comment cites spec 024; sample log `data/seed024_queue_sample.log`.
- Arms: S1 = `$c/ae_l128_vae_beta0.1_pose_l0.03_e10_seed1.yaml` / prefix
  `ae-l128-vae-beta0.1-pose-l0.03-e10-seed1-smpl_proc_v3`, sample
  `$c/sample_l128_vae_beta0.1_pose_l0.03_e10_seed1.yaml` / `sample-…-e10-seed1-smpl_proc_v3`;
  S2 the same with `seed2`.
- Config preflight: both seed configs load with `.seed == (1, 2)` and β 0.1.
- Seed-0 check (spec Q2): read the control commit from the record's `run_info.json` as 023; if
  `git diff --quiet "$CTRL_COMMIT" HEAD -- src/ uv.lock pyproject.toml` → log
  "seed 0 reused …" and `RERUN=0`; else log `SEED0_RERUN` with the diff stat and `RERUN=1`.
- Order per pass: train S1, peak, sample S1, train S2, peak, sample S2, then (only if
  `RERUN=1`) train / sample the c024 arm. `pending` includes the c024 pair only when `RERUN=1`.
- Everything else (lock, data / hash / anchor / `src/` clean / SMPL preflight, OOM guard,
  exit 143 handling, two passes, terminal lines) unchanged.

Run (orchestrator only, one owner): `cp docs/campaign-scripts/seed024_queue.sh data/` then ONE
tracked background Bash command, `run_in_background: true`, `timeout: 7200000`:

    cd /home/user/strike-a-pose && sh data/seed024_queue.sh >> data/seed024_queue.log 2>&1

Before launch: `free -m` (≥ 12 GB available; peak RSS of a 10-epoch arm ≈ 6 GB), `flock -n
data/smpl_queue.lock true`, `git status` clean. If the task ends with `QUEUE_INCOMPLETE` from the
time cap, start the same command again in a second tracked task.

## Results

Copy per train run `config.yaml history.csv metrics.json recon_val.png run_info.json`, per sample
run `config.yaml run_info.json samples.json samples.png` into `docs/results/024-seed-spread/`
(never `.pt`). Numbers:

    uv run --locked python - <<'EOF'
    import csv, glob, json
    from strike_a_pose.eval.generative import load_gen_entry
    D = "docs/results/022-head-on-z"; R = "docs/results/024-seed-spread"
    one = lambda p: (sorted(glob.glob(p)) or [None])[-1]
    runs = {
        0: (D + "/ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T223100Z",
            D + "/sample-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T232503Z"),
        1: (one(R + "/ae-l128-vae-beta0.1-pose-l0.03-e10-seed1-smpl_proc_v3-*"),
            one(R + "/sample-l128-vae-beta0.1-pose-l0.03-e10-seed1-smpl_proc_v3-*")),
        2: (one(R + "/ae-l128-vae-beta0.1-pose-l0.03-e10-seed2-smpl_proc_v3-*"),
            one(R + "/sample-l128-vae-beta0.1-pose-l0.03-e10-seed2-smpl_proc_v3-*")),
    }
    rows = {}
    for k, (t, s) in runs.items():
        x = load_gen_entry(str(k), t, s)
        kl = float(list(csv.DictReader(open(t + "/history.csv")))[-1]["train_kl"])
        vp = json.load(open(s + "/samples.json"))["sets"]["vae_prior"]
        rows[k] = (round(x.prior_valid * x.prior_n), x.head_mm["test"], x.mse["test"], kl)
        print(k, rows[k], vp["fail_components"], vp["fail_area"], x.head_mm, x.mse)
    for i, name in enumerate(("count", "head", "mse", "kl")):
        v = [r[i] for r in rows.values()]
        print(name, "mean", sum(v) / 3, "range", max(v) - min(v))
    c = [r[0] for r in rows.values()]; rc = max(c) - min(c)
    print("R1", "relabel" if rc >= 82 else "stand", "range_pts", 100 * rc / 1024)
    for n, e in (("022", -102), ("023A", 164), ("023B", 151)):
        print("R2", n, "exceeds" if abs(e) > rc else "does not exceed")
    EOF

(If seed 0 was rerun, use the `…-e10-c024-…` copies for key 0.) Also confirm each new run's
`config.yaml` has the intended seed and `run_info.json` git dirty false at a commit whose `src/`
equals `c5d962c`'s. README in the style of `docs/results/023-beta-up/README.md`: verdict line
(R1 outcome), P1 table with mean and range, R2 lines, descriptive extras, checks, limits,
expectation vs outcome, **ELI5**.

## Conflicts

`specs/roadmap.md`, `docs/reference/results-ledger.md` and `docs/HANDOFF-2026-12-10.md` are only
appended to / edited in the named places. 024 never edits `src/`, `scripts/`, existing configs,
tests or campaign scripts.
