# Implementation Plan: Direct regression

Spec: [spec.md](spec.md). Branch `025-direct-regression` from `024-seed-spread` (`8eaf6af`). No
code change: four configs, one queue, one file-level test, then results.

## Files

| File | New | Content |
|---|---|---|
| `configs/smpl_proc_v3/ae_l128_direct_e10_seed0.yaml` | yes | control + `seed: 0`, `variational: false`, `beta: 0.0`, `pose_weight: 10000.0`, `select_weights: final`, run name `ae-l128-direct-e10-seed0-smpl_proc_v3` |
| `configs/smpl_proc_v3/ae_l128_direct_e10_seed1.yaml` | yes | the same, `seed: 1`, run name `ae-l128-direct-e10-seed1-smpl_proc_v3` |
| `configs/smpl_proc_v3/ae_l128_direct_e10_seed2.yaml` | yes | the same, `seed: 2`, run name `ae-l128-direct-e10-seed2-smpl_proc_v3` |
| `configs/smpl_proc_v3/ae_l128_pose_l0.03_e10.yaml` | yes | control + `variational: false`, `beta: 0.0`, run name `ae-l128-pose-l0.03-e10-smpl_proc_v3` |
| `docs/campaign-scripts/direct025_queue.sh` | yes | queue (below) |
| `tests/test_direct025_files.py` | yes | file-level test (tasks T010) |
| `docs/results/025-direct-regression/` | yes | records + README after the run |

Each config is a copy of `configs/smpl_proc_v3/ae_l128_vae_beta0.1_pose_l0.03_e10.yaml` with
only the named lines changed. Replace the three top comment lines with a spec 025 comment
(below), and set the inline comments of the changed lines to cite spec 025. Every other line,
including its inline comment, stays byte-identical.

Top comment, arm D (seed N):

    # spec 025 FR-001: arm D (direct regression), seed N. Plain AE (no KL, no sampling noise) with the
    # pose weight raised to 10000 so the encoder and head train on the pose loss alone (reconstruction
    # weight 1e-4 of pose); scored at the final epoch. Otherwise identical to ae_l128_vae_beta0.1_pose_l0.03_e10.yaml.

Top comment, arm P:

    # spec 025 FR-002: arm P (plain AE + pose head lambda 0.03, 10 epochs, seed 0): the 10-epoch control
    # without the KL term and the sampling noise. Otherwise identical to ae_l128_vae_beta0.1_pose_l0.03_e10.yaml.

Glob safety: the queue's `latest` looks for `runs/<prefix>-2026*`. None of the new prefixes
followed by `-2026` is a prefix of another run name in `runs/` or of each other:
`ae-l128-direct-e10-seed0-smpl_proc_v3`, `…-seed1-…`, `…-seed2-…`,
`ae-l128-pose-l0.03-e10-smpl_proc_v3` (L2's is `ae-l128-pose-l0.03-smpl_proc_v3`, L2 seed 1's
`ae-l128-pose-l0.03-seed1-smpl_proc_v3`).

## Queue (`docs/campaign-scripts/direct025_queue.sh`)

Start from `docs/campaign-scripts/seed024_queue.sh` and change:

- Header comment: cites spec 025; arms D0, D1, D2 (direct, λ 10,000, final weights) and P (plain
  AE λ 0.03, seed 0); "≈ 57 min per arm, ≈ 228 min: two or three tracked tasks"; copy / run
  lines name `data/direct025_queue.sh` and `data/direct025_queue.log`; "No sampling, no probe, no
  round trip, no watchdog."
- Variables: drop `P1 SP1 P2 SP2 P0 SP0` and add
  `D0=ae-l128-direct-e10-seed0-smpl_proc_v3`, `D1=…-seed1-…`, `D2=…-seed2-…`,
  `PP=ae-l128-pose-l0.03-e10-smpl_proc_v3`. Keep `CTRL_RUN` (the seed-0 record) and
  `CONTENT_SHA`.
- Remove the functions `selected` and `sample` and the sample log. Keep `latest`, `log`,
  `memstop`, `peak` and `train` unchanged.
- Memory preflight (new, first check after the lock):

      avail=$(awk '/^MemAvailable:/{print int($2/1024)}' /proc/meminfo)
      [ "${avail:-0}" -ge "$MEM_LIMIT_MB" ] || memstop "MemAvailable ${avail:-?} MB < $MEM_LIMIT_MB MB before launch"

- Config preflight (replaces the 024 one): one `$U python -c` that loads the four configs with
  `strike_a_pose.train.config.load_config` and exits 0 only if
  `(d0.seed, d1.seed, d2.seed) == (0, 1, 2)`, every D has `variational is False`,
  `pose_weight == 10000.0` and `select_weights == "final"`, and P has `variational is False`,
  `pose_weight == 0.03` and `select_weights == "best_val"`. Else
  `QUEUE_INCOMPLETE: slice 025 configs missing or wrong (B1 first)`, exit 1.
- Control reuse (spec Q3; replaces the 024 RERUN block): read `CTRL_COMMIT` exactly as 024 does;
  then

      if git diff --quiet "$CTRL_COMMIT" HEAD -- src/ uv.lock pyproject.toml; then
        log "control reused: no diff in src/ uv.lock pyproject.toml since $CTRL_COMMIT"
      else
        log "QUEUE_INCOMPLETE: training code changed since $CTRL_COMMIT; recorded control not reusable (spec 025 Q3)"
        git diff --stat "$CTRL_COMMIT" HEAD -- src/ uv.lock pyproject.toml; exit 1
      fi

- Keep the data, content-hash, anchor, `src/`-dirty and SMPL checks unchanged.
- `done_one() { d=$(latest $1); [ -n "$d" ] && { [ -f "$d/aborted.json" ] || [ -f "$d/metrics.json" ]; }; }`
  and `pending() { for p in $D0 $D1 $D2 $PP; do done_one $p || return 0; done; return 1; }`.
- Body of each pass, in this order (each `train` followed by the `peak` line as in 024):
  `train $c/ae_l128_direct_e10_seed0.yaml $D0`, `… seed1 … $D1`, `… seed2 … $D2`,
  `train $c/ae_l128_pose_l0.03_e10.yaml $PP`; then `pending || break`.
- After the loop: unchanged (`QUEUE_INCOMPLETE after $pass passes …`, exit 1; else
  `log "QUEUE_DONE"` as the last line).

Run (lead's run agent only, one owner): `cp docs/campaign-scripts/direct025_queue.sh data/`, then
ONE tracked background Bash command, `run_in_background: true`, `timeout: 7200000`:

    cd /home/user/strike-a-pose && sh data/direct025_queue.sh >> data/direct025_queue.log 2>&1

Before each launch: `free -m` (≥ 12 GB available; peak RSS of a 10-epoch arm ≈ 6 GB),
`flock -n data/smpl_queue.lock true` (exit 0), `git status --short` empty, no other
`strike-a-pose-train` process (`ps -eo pid,lstart,cmd | grep [s]trike-a-pose`). When a task ends
without `QUEUE_DONE` (time cap or `QUEUE_INCOMPLETE … after 2 passes`), start the same command
again in a new tracked task. At most three tasks. After a `MEMORY_STOP` or a third task without
`QUEUE_DONE`, stop and report to the lead.

Time: each arm ≈ 54–60 min (the decoder still trains in arm D, so D costs as much as the
control; measured control wall 3,241–3,631 s). Expected: task 1 finishes D0 and D1, task 2 D2
and P; task 3 only if task 2 hits the cap during P's evaluation.

## Results

Copy per train run `config.yaml history.csv metrics.json recon_val.png run_info.json` into
`docs/results/025-direct-regression/` (never `.pt`). Numbers:

    uv run --locked python - <<'EOF'
    import csv, glob, json
    R = "docs/results/025-direct-regression"
    C = {0: "docs/results/022-head-on-z/ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T223100Z",
         1: "docs/results/024-seed-spread/ae-l128-vae-beta0.1-pose-l0.03-e10-seed1-smpl_proc_v3-20261210T004320Z",
         2: "docs/results/024-seed-spread/ae-l128-vae-beta0.1-pose-l0.03-e10-seed2-smpl_proc_v3-20261210T014437Z"}
    one = lambda p: (sorted(glob.glob(p)) or [None])[-1]
    D = {s: one(f"{R}/ae-l128-direct-e10-seed{s}-smpl_proc_v3-*") for s in (0, 1, 2)}
    P = one(f"{R}/ae-l128-pose-l0.03-e10-smpl_proc_v3-*")
    def row(d):
        if d is None or not glob.glob(d + "/metrics.json"):
            return None
        m = json.load(open(d + "/metrics.json"))
        h = list(csv.DictReader(open(d + "/history.csv")))[-1]
        sp = m["splits"]
        return {"test": sp["test"]["pose_head"]["mpjpe_mm"], "val": sp["val"]["pose_head"]["mpjpe_mm"],
                "mse_test": sp["test"]["image"]["ae"]["image_mse"], "epoch": m["selection"]["epoch"],
                "weights": m["selection"]["weights"], "train_pose": float(h["train_pose"]),
                "pose_weight": m["pose_head"]["pose_weight"], "variational": m["model"]["variational"]}
    rc = {s: row(d) for s, d in C.items()}; rd = {s: row(d) for s, d in D.items()}; rp = row(P)
    for name, rs in (("control", rc), ("D", rd)):
        for s, r in rs.items(): print(name, s, r)
    print("P", 0, rp)
    cbar = sum(r["test"] for r in rc.values()) / 3
    done = [r["test"] for r in rd.values() if r is not None]
    print("control mean", cbar, "(pre-registered 80.6466)")
    if len(done) < 2:
        print("R1 INCOMPLETE", len(done), "D seeds finished")
    else:
        dbar = sum(done) / len(done)
        v = "DIRECT_BETTER" if dbar <= cbar - 4.2 else "VAE_BETTER" if dbar >= cbar + 4.2 else "TIE"
        print("R1", v, "D mean", dbar, "n", len(done), "diff D - C", dbar - cbar)
    if rp is None or rd[0] is None:
        print("R2 INCOMPLETE")
    else:
        c0, p0, d0 = rc[0]["test"], rp["test"], rd[0]["test"]
        g, k = c0 - d0, c0 - p0
        if abs(g) < 2.09:
            print("R2 no seed-0 gap to split", "G", g, "K", k, "R", p0 - d0)
        else:
            sh = k / g
            print("R2", "mostly the KL" if sh >= 2 / 3 else "mostly reconstruction" if sh <= 1 / 3 else "both",
                  "G", g, "K", k, "R", p0 - d0, "K/G", sh)
    EOF

Also confirm: each D `metrics.json` has `selection.weights == "final"`, epoch 10,
`model.variational` false, `pose_head.pose_weight` 10000.0; P has `model.variational` false,
`pose_head.pose_weight` 0.03 (report its scored epoch); each `config.yaml` has the intended seed;
each `run_info.json` has git dirty false at a commit whose `src/`, `uv.lock` and `pyproject.toml`
equal `c5d962c`'s (`git diff --quiet c5d962c <commit> -- src/ uv.lock pyproject.toml`).
Report the measured epoch time (mean `epoch_s`) and wall time per arm.

README in the style of `docs/results/024-seed-spread/README.md`: verdict line (R1 outcome and
D̄ − C̄ in mm), main table (per seed and mean: control, D, P test head, val head, final
train_pose, scored epoch), R1 and R2 lines with the numbers, descriptive extras (P test MSE next
to the control's; one labelled line for D's decoder MSE at most), checks, run log, limits (spec
list, verbatim in substance), expectation vs outcome, the roadmap meaning of the verdict that
fired (copied from the spec), **ELI5**.

## Conflicts

`specs/roadmap.md`, `docs/reference/results-ledger.md` and `docs/HANDOFF-2026-12-10.md` are only
appended to or edited in the named places. 025 never edits `src/`, `scripts/`, existing configs,
tests or campaign scripts.
