# Implementation Plan: Long run on more poses

Spec: [spec.md](spec.md). Branch `030-long-run-v4` from `029-more-poses` (`61946c8`). One config,
one queue, one file test, then results. No code change.

## Files

| File | New | Content |
|---|---|---|
| `configs/smpl_proc_v4/ae_l128_direct_p48.yaml` | yes | arm P48 |
| `docs/campaign-scripts/longrun030_queue.sh` | yes | queue (full text below) |
| `tests/test_longrun030_files.py` | yes | config and queue file tests (tasks T010) |
| `docs/results/030-long-run-v4/` | yes, block C | records + README after the run |

No other file under `src/`, `scripts/`, `configs/`, `tests/`, `splits/` or
`docs/campaign-scripts/` changes. Never `src/strike_a_pose/train/`, `uv.lock`, `pyproject.toml`
(spec FR-003; guarded against `d16a744` by `tests/test_fitted_prior.py`, by
`tests/test_pose_errors_cross.py::test_training_code_untouched_029`, by the new test and by the
queue). If block B finds that any change under `src/` is truly needed, stop and hand back to the
lead.

## Config (spec Q2)

`configs/smpl_proc_v4/ae_l128_direct_p48.yaml` = `configs/smpl_proc_v4/ae_l128_direct_p24.yaml`
with its two top comment lines replaced by

    # spec 030 arm P48: arm D recipe on smpl_proc_v4 as P24 (ae_l128_direct_p24.yaml), at 30 epochs =
    # 48,000 optimizer steps (2x P24), cosine LR to 0 over them; seed 0, train fit scored.

and these two lines (inline comments at column 40 as in the base file):

    run_name: ae-l128-direct-p48-smpl_proc_v4
    epochs: 30                             # spec 030: 30 x 1600 = 48000 steps, cosine horizon 48000 (P24: 24000)

Every other line byte-identical, `dataset_dir`, `split_file` and `early_stop: null` included.

Steps: 102,400 train images / 64 = 1,600 per epoch; × 30 = 48,000 (P24: × 15 = 24,000; S30: 800
× 30 = 24,000). Glob safety: `ae-l128-direct-p48-smpl_proc_v4`, `pose-errors-p24-repro030`,
`pose-errors-p48`, `pose-errors-p48-on-v3`, each followed by `-2026`, are not a prefix of any
other run name (`pose-errors-p24`, `pose-errors-p24-on-v3`, the arm D names), nor the reverse.

## Queue (`docs/campaign-scripts/longrun030_queue.sh`; full text, POSIX `sh`)

Modelled on `poses029_queue.sh`: the same lock, markers, memory check, `gen`, `pin4` (horizon
changed to 30 epochs = 48,000 steps), `c0`, `train` and `errors`; no `split4` (the split is
committed); a new gate `r0`; the resume guard keyed per launch (spec decision 5).

    #!/bin/sh
    # Spec 030 long run on more poses (specs/030-long-run-v4/): train arm P48 (arm D recipe on
    # smpl_proc_v4, 12800 train poses, seed 0, 30 epochs = 48000 steps, cosine LR to 0 over them, train
    # fit scored) against P24 (029: the same recipe at 15 epochs = 24000 steps). Before any training:
    # regenerate smpl_proc_v4 if it is gone or incomplete (it must pin the committed split), rerun the
    # superset check (rule C0 of spec 029) and re-score P24's checkpoint if it is still present (rule
    # R0: test 58.1753, val 59.9739, exact). After training: pose-error analyses of P48 on v4 and on v3.
    # About 6.4-7.5 h: four (at most five) tracked tasks.
    # Run as ONE tracked background task (timeout 2 h); keep the session active; run nothing else meanwhile.
    # Copy to data/longrun030_queue.sh; run: sh data/longrun030_queue.sh >> data/longrun030_queue.log 2>&1
    # Idempotent: finished steps are skipped; a generation killed part-way (manifest not complete) is
    # redone with --overwrite; unfinished training resumes from checkpoint.pt (saved every epoch); a
    # training dir killed before its first checkpoint, or an analysis dir without pose_errors.json, is
    # moved to runs/stale030/ and restarted fresh (not counted as OOM).
    # Terminal lines: the final "DONE" line with the QUEUE prefix (last line), QUEUE_INCOMPLETE, MEMORY_STOP.
    cd /home/user/strike-a-pose
    mkdir -p data
    exec 9> data/smpl_queue.lock
    flock -n 9 || { echo "[$(date -u +%H:%M:%S)] another queue holds the lock; exiting"; exit 0; }
    U="uv run --locked"
    MEM_NEED_MB=9728   # spec 030 Q6: P24 measured peak RSS 7436.6 MB (same data and model) + 2048 MB, rounded up
    DISK_NEED_MB=4096  # spec 030: a regenerated smpl_proc_v4 about 2.5 GB, run dirs, headroom
    LAUNCH="$(cat /proc/sys/kernel/random/boot_id)-$$"  # spec 030 decision 5: resume guard per queue launch
    c4=configs/smpl_proc_v4
    V3=data/generated/smpl_proc_v3
    V4=data/generated/smpl_proc_v4
    SP3=splits/smpl_proc_v3.json
    SP4=splits/smpl_proc_v4.json
    C0=data/superset030.json
    P=ae-l128-direct-p48-smpl_proc_v4
    Q=ae-l128-direct-p24-smpl_proc_v4
    PRR=pose-errors-p24-repro030
    PEP=pose-errors-p48
    PEX=pose-errors-p48-on-v3
    Q_REC=docs/results/029-more-poses/ae-l128-direct-p24-smpl_proc_v4-20261220T155809Z
    TRAIN_BASE=d16a744   # training code of the 026 to 029 runs (spec 030 FR-003)
    CONTENT_SHA=d3cc3594061d300552d9050f250bbd1c3bdbe5fc113033160d42d0c4a27b88f7   # splits/smpl_proc_v3.json manifest_content_sha256
    V4_RAW=ef5f74b8ffea376b026cfebba467ecd0946eabb5e2d06792cd87566352d7c08d   # P24's dataset.manifest_sha256 (raw manifest.json bytes)
    latest() { ls -d runs/$1-2026* 2>/dev/null | sort | tail -1; }
    log() { echo "[$(date -u +%H:%M:%S)] $*"; }
    memstop() { log "MEMORY_STOP $*"; exit 0; }
    memcheck() {  # $1 what starts next; low memory before a launch is another job's, not an OOM
      avail=$(awk '/^MemAvailable:/{print int($2/1024)}' /proc/meminfo)
      [ "${avail:-0}" -ge "$MEM_NEED_MB" ] && return 0
      log "QUEUE_INCOMPLETE: MemAvailable ${avail:-?} MB < $MEM_NEED_MB MB before $1 (memory held by another job; not an OOM)"
      exit 1
    }
    peak() {  # $1 run dir with run_info.json: log its peak RSS (informational)
      p=$($U python -c "import json;print(json.load(open('$1/run_info.json')).get('peak_rss_mb') or 0)" 2>/dev/null)
      log "peak_rss_mb $1 ${p:-?} (need $MEM_NEED_MB)"
    }
    gen() {  # spec 030 Q4 (as spec 029 Q2): the generator is not resumable; a missing or incomplete dataset is regenerated
      if [ -f $V4/manifest.json ] && grep -q '"complete": true' $V4/manifest.json; then return 0; fi
      memcheck "generation"
      ow=""
      if [ -e $V4 ]; then ow="--overwrite"; log "STALE $V4 incomplete (generation killed part-way); regenerating with --overwrite"; fi
      rm -f $C0  # a new dataset needs a new superset check
      log "start generation smpl_proc_v4"; $U strike-a-pose-data generate --config $c4/generate.yaml --seed 0 $ow; rc=$?
      [ "$rc" = 137 ] && memstop "generation killed (exit 137)"
      [ "$rc" != 0 ] && { log "QUEUE_INCOMPLETE: generation exit $rc"; exit 1; }
      return 0
    }
    pin4() {  # the committed split pins the generated manifest content; 12800 train poses = 48000 steps in 30 epochs
      $U python -c "import json,math,sys;from strike_a_pose.data import manifest_content_sha256 as h;from strike_a_pose.datagen.io import load_manifest as m;s=json.load(open('$SP4'));n=s['counts']['train']['poses'];sys.exit(0 if h(m('$V4'))==s['manifest_content_sha256'] and s['algorithm']=='superset-v1' and n==12800 and math.ceil(n*8/64)*30==48000 else 1)" >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: $SP4 does not pin the generated smpl_proc_v4 (or is not the 12800-pose superset split)"; exit 1; }
    }
    c0() {  # spec 030 rule C0 (spec 029 C0 on the data in hand): v3's test and val samples byte-identical inside v4
      if [ ! -f $C0 ]; then
        memcheck "check-superset"
        log "start check-superset"; $U strike-a-pose-data check-superset --base-dir $V3 --base-split $SP3 --dir $V4 --split $SP4 --out $C0 || { log "QUEUE_INCOMPLETE: check-superset failed"; exit 1; }
      fi
      grep -q '"common_test": true' $C0 && return 0
      if [ -f data/superset030.override ]; then log "C0 NOT_COMMON; lead ruling in data/superset030.override: going on (rescored fallback)"; return 0; fi
      log "QUEUE_INCOMPLETE: C0 NOT_COMMON (v3's test or val samples differ inside v4; see $C0); the lead rules before any training"
      exit 1
    }
    train() {  # $1 config, $2 run_name prefix
      d=$(latest "$2")
      if [ -n "$d" ] && [ -f "$d/aborted.json" ]; then log "ABORTED $d (see aborted.json); skipping"; return 0; fi
      if [ -n "$d" ] && [ -f "$d/metrics.json" ]; then return 0; fi
      if [ -n "$d" ] && [ ! -f "$d/checkpoint.pt" ]; then
        # killed before its first checkpoint (e.g. the 2-hour task cap): nothing to resume and not an OOM
        mkdir -p runs/stale030 && mv "$d" runs/stale030/ && log "STALE $d had no checkpoint.pt; moved to runs/stale030/; starting fresh (not counted as OOM)"
        d=""
      fi
      memcheck "$2"
      if [ -z "$d" ]; then log "start $2"; $U strike-a-pose-train --config "$1"; rc=$?
      else
        # OOM guard: a second failed resume of the same run in the same queue launch -> terminal stop.
        # Per launch, not per boot (spec 030 decision 5): P48 resumes once per 2-hour task, often on one boot.
        if [ -f "$d/resume_tried" ] && [ "$(cat "$d/resume_tried")" = "$LAUNCH" ]; then memstop "$d unfinished after a resume (likely OOM)"; fi
        echo "$LAUNCH" > "$d/resume_tried"; log "resume $d"; $U strike-a-pose-train --resume "$d"; rc=$?
      fi
      [ "$rc" = 137 ] && memstop "$2 trainer killed (exit 137)"
      [ "$rc" != 0 ] && log "train exit $rc for $2"
    }
    errors() {  # $1 training run_name prefix, $2 analysis run_name, then extra pose-errors arguments (spec 030 Q3)
      t=$(latest "$1"); r=$2; shift 2
      if [ -z "$t" ] || [ ! -f "$t/metrics.json" ] || [ ! -f "$t/checkpoint.pt" ]; then log "skip $r: no finished $1 with checkpoint.pt"; return 0; fi
      e=$(latest "$r")
      if [ -n "$e" ] && [ -f "$e/pose_errors.json" ]; then return 0; fi
      if [ -n "$e" ]; then
        mkdir -p runs/stale030 && mv "$e" runs/stale030/ && log "STALE $e had no pose_errors.json; moved to runs/stale030/; starting fresh"
      fi
      memcheck "$r"
      log "start $r on $t"; $U strike-a-pose-eval pose-errors --run-dir "$t" --run-name "$r" "$@"; rc=$?
      [ "$rc" = 137 ] && memstop "$r analysis killed (exit 137)"
      [ "$rc" != 0 ] && log "pose-errors exit $rc for $r"
    }
    r0() {  # spec 030 rule R0: P24's checkpoint re-scored in this environment, before any training
      t=$(latest $Q)
      if [ -z "$t" ] || [ ! -f "$t/checkpoint.pt" ]; then log "R0 not checked: no P24 checkpoint.pt in runs/"; return 0; fi
      if [ "$(sha256sum $V4/manifest.json | cut -d' ' -f1)" != "$V4_RAW" ]; then log "R0 not checked: smpl_proc_v4 regenerated since P24 (raw manifest differs)"; return 0; fi
      errors $Q $PRR --splits test val
      e=$(latest $PRR)
      if [ -n "$e" ] && [ -f "$e/pose_errors.json" ] && $U python -c "import json,sys;d=json.load(open('$e/pose_errors.json'));s=d['splits'];sys.exit(0 if d['verdicts']['A0']=='REPRODUCED' and s['test']['plain_mm']==58.1753 and s['val']['plain_mm']==59.9739 and all(r['a0_exact'] for r in s.values()) else 1)" >/dev/null 2>&1; then log "R0 REPRODUCED exact ($e)"; return 0; fi
      if [ -f data/repro030.override ]; then log "R0 NOT_REPRODUCED; lead ruling in data/repro030.override: going on (provisional)"; return 0; fi
      log "QUEUE_INCOMPLETE: R0 NOT_REPRODUCED (P24 re-scored is not 58.1753 / 59.9739 exact, or the analysis failed; see ${e:-runs/}); the lead rules before any training"
      exit 1
    }
    # preflight (spec 030 FR-002): every check before any compute
    memcheck "the preflight"
    ps -eo cmd | grep -q "[s]trike-a-pose-train" && { log "QUEUE_INCOMPLETE: a strike-a-pose-train process is already running (one owner per heavy job)"; exit 1; }
    ps -eo cmd | grep -q "[s]trike-a-pose-eval" && { log "QUEUE_INCOMPLETE: a strike-a-pose-eval process is already running (one owner per heavy job)"; exit 1; }
    ps -eo cmd | grep -q "[s]trike-a-pose-data" && { log "QUEUE_INCOMPLETE: a strike-a-pose-data process is already running (one owner per heavy job)"; exit 1; }
    free_mb=$(df -Pm . | awk 'NR==2{print $4}')
    [ "${free_mb:-0}" -ge "$DISK_NEED_MB" ] || { log "QUEUE_INCOMPLETE: ${free_mb:-?} MB disk free < $DISK_NEED_MB MB"; exit 1; }
    [ -f $V3/manifest.json ] && grep -q '"complete": true' $V3/manifest.json && [ -f $SP3 ] || { log "QUEUE_INCOMPLETE: smpl_proc_v3 data incomplete or split missing (runbook step 4 first)"; exit 1; }
    $U python -c "import json,sys;from strike_a_pose.data import manifest_content_sha256 as h;from strike_a_pose.datagen.io import load_manifest as m;s=json.load(open('$SP3'))['manifest_content_sha256'];sys.exit(0 if h(m('$V3'))==s=='$CONTENT_SHA' else 1)" >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: regenerated smpl_proc_v3 manifest content != split pin $CONTENT_SHA"; exit 1; }
    git ls-files --error-unmatch $SP4 >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: $SP4 is not committed (it is 029's committed superset split)"; exit 1; }
    grep -q ANCHOR_OK data/headz022_anchor.ok 2>/dev/null || { log "QUEUE_INCOMPLETE: environment anchor not passed (runbook step 5)"; exit 1; }
    $U python - >/dev/null 2>&1 <<'EOF' || { log "QUEUE_INCOMPLETE: slice 030 config missing or wrong (block B first)"; exit 1; }
    import dataclasses
    import sys
    from strike_a_pose.train.config import load_config
    q = load_config("configs/smpl_proc_v4/ae_l128_direct_p24.yaml")
    p = load_config("configs/smpl_proc_v4/ae_l128_direct_p48.yaml")
    ok = p == dataclasses.replace(q, run_name="ae-l128-direct-p48-smpl_proc_v4", epochs=30)
    ok = ok and (q.epochs, p.epochs) == (15, 30) and p.seed == 0 and p.variational is False
    ok = ok and p.dataset_dir == "data/generated/smpl_proc_v4" and p.split_file == "splits/smpl_proc_v4.json"
    ok = ok and p.pose_weight == 10000.0 and p.select_weights == "final" and p.score_train_pose is True
    ok = ok and p.lr_schedule == "cosine" and p.pose_head_hidden == (256, 256) and p.early_stop is None
    sys.exit(0 if ok else 1)
    EOF
    git diff --quiet HEAD -- src/ uv.lock pyproject.toml configs/ splits/ || { log "QUEUE_INCOMPLETE: src/, configs/, splits/ or lock files dirty (commit or stash first)"; exit 1; }
    # spec 030 FR-003: training code and dependencies identical to the 026 to 029 runs
    git diff --quiet $TRAIN_BASE HEAD -- src/strike_a_pose/train uv.lock pyproject.toml || { log "QUEUE_INCOMPLETE: training code or dependencies changed since $TRAIN_BASE (spec 030 FR-003)"; exit 1; }
    [ -f "$Q_REC/metrics.json" ] || { log "QUEUE_INCOMPLETE: reference record $Q_REC missing"; exit 1; }
    [ -f assets/smpl/SMPL_NEUTRAL.npz ] || { log "QUEUE_INCOMPLETE: SMPL model file missing"; exit 1; }
    $U strike-a-pose-eval pose-errors --help 2>/dev/null | grep -q -- "--dataset-dir" || { log "QUEUE_INCOMPLETE: pose-errors --dataset-dir missing (029 code expected)"; exit 1; }
    $U strike-a-pose-data check-superset --help >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: check-superset subcommand missing (029 code expected)"; exit 1; }
    done_one() { d=$(latest $1); [ -n "$d" ] && { [ -f "$d/aborted.json" ] || [ -f "$d/metrics.json" ]; }; }
    done_pe() { t=$(latest $1); { [ -z "$t" ] || [ ! -f "$t/metrics.json" ] || [ ! -f "$t/checkpoint.pt" ]; } && return 0; e=$(latest $2); [ -n "$e" ] && [ -f "$e/pose_errors.json" ]; }
    pending() { done_one $P || return 0; done_pe $P $PEP || return 0; done_pe $P $PEX || return 0; return 1; }
    pass=0
    while [ $pass -lt 2 ]; do
    pass=$((pass+1)); log "pass $pass"
    gen
    pin4
    c0
    r0
    train $c4/ae_l128_direct_p48.yaml $P
    d=$(latest $P); [ -n "$d" ] && [ -f "$d/run_info.json" ] && peak "$d"
    errors $P $PEP
    errors $P $PEX --dataset-dir $V3 --split-file $SP3 --splits test val train
    pending || break
    done
    pending && { log "QUEUE_INCOMPLETE after $pass passes (see exit lines)"; exit 1; }
    log "QUEUE_DONE"

Notes for the implementer: the heredoc body lines and `EOF` start at column 0 in the real file
(the 4-space indent above is Markdown only). Keep `QUEUE_DONE` exactly once, as `log
"QUEUE_DONE"`, on the last line. `$$` is the queue shell's process id, so `LAUNCH` differs between
two launches on one boot and is the same for both passes of one launch. With P24's checkpoint
gone, `r0` logs "R0 not checked" and goes on.

## Time

Measured (029): P24 mean epoch 722.1 s for 1,600 steps (656–788 s); run wall − train wall =
486 s (load about 150 s, final train fit on 102,400 images and scoring about 340 s); reload on
resume 147 s; v4 generation 1,999 s; superset check about 2 min; S30 on v4 (test + val) 40 s;
P24 own analysis (test + train) 260 s; P24 on v3 (test + val + train) 172 s.

| Step | Estimate |
|---|---|
| Preflight, four launches | ≈ 4 min |
| C0 check-superset | ≈ 2 min |
| R0 (P24 on test + val) | ≈ 1 min |
| P48 epochs: 30 × 722 s (656–788 s) | ≈ 361 min (328–394) |
| P48 load × 4 starts, final scoring | ≈ 16 min |
| Partial epochs lost at three task caps | ≈ 15–30 min |
| P48 own analysis (test + train 102,400) | ≈ 5 min |
| P48 on v3 (test + val + train 51,200) | ≈ 3 min |
| Total | ≈ 405–455 min (6.8–7.6 h) |

Task 1: preflight, C0, R0, load, epochs 1 to 9 (the cap cuts epoch 10). Tasks 2 and 3: reload,
nine epochs each (to 18, to 27). Task 4: epochs 28 to 30, scoring, both analyses (≈ 55 min). At
788 s per epoch: eight epochs per task, 24 after three tasks, task 4 ≈ 100 min. **Four tasks
expected; at most five** (a fifth for slow cores or a regenerated v4, +35 min). After a container
rebuild, runbook steps 2–5 first in a task of their own (≈ 50 min, no queue, not counted).

## Run (block C; lead's run agent only, one owner)

`cp docs/campaign-scripts/longrun030_queue.sh data/`, then ONE tracked background Bash command,
`run_in_background: true`, `timeout: 7200000`:

    cd /home/user/strike-a-pose && sh data/longrun030_queue.sh >> data/longrun030_queue.log 2>&1

Before each launch: `free -m` (available ≥ 9,728 MB), `df -h .`, `flock -n data/smpl_queue.lock
true` (exit 0), `git status --short` empty, no `strike-a-pose-train` / `-eval` / `-data` process
(`ps -eo pid,lstart,cmd | grep [s]trike-a-pose`). Run nothing else while the queue runs. When a
task ends without `QUEUE_DONE`, start the same command again in a new tracked task, at once (the
container may have rebooted; disk persists and the queue resumes). `QUEUE_INCOMPLETE: C0
NOT_COMMON` or `QUEUE_INCOMPLETE: R0 NOT_REPRODUCED`: stop and report to the lead; only the lead
writes `data/superset030.override` or `data/repro030.override`. `QUEUE_INCOMPLETE: MemAvailable`:
another job holds memory; tell the lead. At most five tasks; on `MEMORY_STOP` or a fifth task
without `QUEUE_DONE`, stop and report to the lead.

## Results

Copy into `docs/results/030-long-run-v4/` (never `.pt`): P48 `config.yaml history.csv
metrics.json recon_val.png run_info.json`; per analysis run (`pose-errors-p24-repro030` if
present, `pose-errors-p48`, `pose-errors-p48-on-v3`) `config.yaml run_info.json
pose_errors.json`; `data/superset030.json` as `superset_check.json`. Numbers:

    uv run --locked python - <<'EOF'
    import csv, glob, json
    R30 = "docs/results/030-long-run-v4"
    R29 = "docs/results/029-more-poses"
    Q_REC = R29 + "/ae-l128-direct-p24-smpl_proc_v4-20261220T155809Z"
    Q_PE = R29 + "/pose-errors-p24-20261220T191317Z"
    Q_PX = R29 + "/pose-errors-p24-on-v3-20261220T191956Z"
    S_REC = "docs/results/028-schedule-ambiguity/ae-l128-direct-e30-smpl_proc_v3-20261220T112428Z"
    M, U = 4.2, 2.09
    Q_TEST, Q_VAL, Q_FIT = 58.1753, 59.9739, 48.9917
    G_Q = Q_TEST - Q_FIT
    one = lambda p: (sorted(glob.glob(p)) or [None])[-1]
    load = lambda d: json.load(open(d + "/pose_errors.json")) if d else None
    def row(d):
        if d is None or not glob.glob(d + "/metrics.json"):
            return None
        m = json.load(open(d + "/metrics.json"))
        h = list(csv.DictReader(open(d + "/history.csv")))
        tf = m["train_fit"]
        return {"test": m["splits"]["test"]["pose_head"]["mpjpe_mm"],
                "val": m["splits"]["val"]["pose_head"]["mpjpe_mm"],
                "train_fit": tf["pose_head"]["mpjpe_mm"], "fit_samples": tf["samples"],
                "epochs": m["training"]["epochs"], "steps": m["training"]["steps"],
                "train_poses": m["training"]["train_poses"], "split_sha": m["dataset"]["split_file_sha256"],
                "weights": m["selection"]["weights"], "epoch": m["selection"]["epoch"],
                "train_pose": [float(r["train_pose"]) for r in h], "lr": [float(r["lr"]) for r in h],
                "epoch_s": sum(float(r["epoch_s"]) for r in h) / len(h)}
    q, s = row(Q_REC), row(S_REC)
    assert (q["test"], q["val"], q["train_fit"], q["steps"]) == (Q_TEST, Q_VAL, Q_FIT, 24000)
    assert s["steps"] == 24000
    c0 = json.load(open(f"{R30}/superset_check.json"))
    print("C0", c0["c0"], "SUPERSET", c0["superset"], "split match", c0["split_match"])
    rr = load(one(f"{R30}/pose-errors-p24-repro030-2026*"))
    R0 = "not checked"
    if rr is not None:
        sp = rr["splits"]
        ok = (rr["verdicts"]["A0"] == "REPRODUCED" and sp["test"]["plain_mm"] == Q_TEST
              and sp["val"]["plain_mm"] == Q_VAL and all(r["a0_exact"] for r in sp.values()))
        R0 = "REPRODUCED" if ok else "NOT_REPRODUCED"
    print("R0", R0, {k: (r["plain_mm"], r["recorded_mm"]) for k, r in (rr or {"splits": {}})["splits"].items()})
    p = row(one(f"{R30}/ae-l128-direct-p48-smpl_proc_v4-2026*"))
    print("P48", {k: v for k, v in (p or {}).items() if k not in ("train_pose", "lr")})
    pe = {n: load(one(f"{R30}/{n}-2026*")) for n in ("pose-errors-p48", "pose-errors-p48-on-v3")}
    x0_ok = True
    for n, x in pe.items():
        if x is None:
            print("X0", n, "missing")
            continue
        for sp, r in x["splits"].items():
            print("X0", n, sp, r["samples"], "plain", r["plain_mm"], "recorded", r["recorded_mm"],
                  "exact", r["a0_exact"], "same poses", r.get("same_poses_as_run"))
            if r["recorded_mm"] is not None and not r["a0_exact"]:
                x0_ok = False
    label = ("rescored (C0 NOT_COMMON)" if c0["c0"] != "COMMON"
             else "provisional (environment differs)" if R0 == "NOT_REPRODUCED"
             else "provisional (cross-scoring differs)" if not x0_ok else "")
    H = G = "INCOMPLETE"
    if p is not None:
        test = p["test"] if c0["c0"] == "COMMON" else pe["pose-errors-p48-on-v3"]["splits"]["test"]["plain_mm"]
        dH = test - Q_TEST
        H = "HORIZON_HELPS" if dH <= -M else "HORIZON_DOES_NOT" if dH >= -U else "UNCLEAR"
        gP = test - p["train_fit"]
        dg = gP - G_Q
        G = "GAP_NARROWS" if dg <= -M else "GAP_WIDENS" if dg >= M else "GAP_SIMILAR"
        print("H", H, label, "dH", dH, "(P48", test, "- P24", Q_TEST, ")", "long horizon hurts" if dH >= M else "")
        print("G", G, label, "g(P48)", gP, "g(P24)", G_Q, "dg", dg)
        gS = s["test"] - s["train_fit"]
        print("D1 P48 - S30 (30 passes per pose each; twice the poses and twice the steps):",
              "test", test - s["test"], "val", p["val"] - s["val"], "fit", p["train_fit"] - s["train_fit"], "gap", gP - gS)
        x3, q3 = pe["pose-errors-p48-on-v3"], load(Q_PX)
        if x3 is not None:
            f3, n3 = x3["splits"]["train"]["plain_mm"], x3["splits"]["train"]["samples"]
            na = p["fit_samples"]
            print("D2 fit on v3 train (51,200): P48", f3, "P24", q3["splits"]["train"]["plain_mm"],
                  "S30", s["train_fit"], "| P48 new-pose fit", (na * p["train_fit"] - n3 * f3) / (na - n3))
        print("D4 val", p["val"], "minus P24", p["val"] - Q_VAL, "final train_pose", p["train_pose"][-1], "P24", q["train_pose"][-1])
        print("D4 train_pose at equal steps (P48 epoch 2k vs P24 epoch k; LR differs):",
              [(k + 1, p["train_pose"][2 * k + 1], q["train_pose"][k]) for k in range(len(q["train_pose"]))])
        print("D5 2x2 (test, train fit, gap): 6,400 poses @24k S30", (s["test"], s["train_fit"], gS),
              "| 12,800 @24k P24", (Q_TEST, Q_FIT, G_Q), "| 12,800 @48k P48", (test, p["train_fit"], gP),
              "| 6,400 @48k not run")
    keys = ("plain_mm", "mirror_gain_mm", "flip_fraction", "view_spread_mm", "worst_view", "best_view",
            "axis_minus_diagonal_mm", "depth_excess_mm", "axis_oracle_gain_mm", "axis_rms_mm")
    if pe["pose-errors-p48"] is not None:
        qa = load(Q_PE)
        for sp in ("test", "train"):
            a, b = pe["pose-errors-p48"]["splits"][sp], qa["splits"][sp]
            print("D3", sp, {k: (a[k], b[k]) for k in keys})
            print("   P48 top joints", sorted(a["by_joint"].items(), key=lambda kv: -kv[1])[:5])
            print("   joint change P48 - P24", {j: a["by_joint"][j] - b["by_joint"][j] for j in a["by_joint"]})
        print("D3 module labels (descriptive; A3 uncalibrated)", pe["pose-errors-p48"]["verdicts"])
    if H == "INCOMPLETE":
        nxt = "INCOMPLETE: relaunch the queue"
    elif H == "UNCLEAR":
        nxt = "UNCLEAR: seed 1 of P24 and of P48"
    elif H == "HORIZON_DOES_NOT":
        nxt = "HORIZON_DOES_NOT: capacity at the long horizon"
    elif G == "GAP_WIDENS":
        nxt = "HORIZON_HELPS + GAP_WIDENS: more poses again, after a loader change"
    else:
        nxt = "HORIZON_HELPS: carry to the kept model (VAE control on v4 at 48,000 steps)"
    print("decision row:", nxt, label)
    EOF

Also confirm: P48 `metrics.json` `selection.weights` final at epoch 30, `training.steps` 48,000,
`train_poses` 12,800, `train_samples` 102,400, `train_fit.samples` 102,400, `dataset.name`
smpl_proc_v4, `dataset.split_file_sha256` = `f5a7ab6d…3253` (P24's); `history.csv` 30 rows, last
`lr` ≈ 0; `run_info.json` every session git dirty false; every `pose_errors.json` `complete:
true`, source epoch = the run's last epoch, 8 views; the cross run's `same_poses` true for test
and val, false for train. Report mean `epoch_s`, train wall, run wall and peak RSS of P48
(against 7,436.6 MB for P24 and the 9,728 MB guard), analysis walls and peak RSS, tasks used and
every `STALE` / `resume` / `R0` / `QUEUE_INCOMPLETE` line.

README in the style of `docs/results/029-more-poses/README.md`, shorter: verdict lines (C0, R0,
X0, H, G with numbers and any label); what ran; main table (S30, P24, P48: dataset, train poses,
epochs, steps, passes per pose, test head, val head, train fit, gap, final `train_pose`, ΔH);
D1; D2; D3 table (P48 test / train against P24 test / train); D4; the D5 2 × 2 table with the
empty cell marked "not run"; the decision-table row that fires (copied from the spec); what it
says (copied); checks; run log (tasks, resumes, `STALE` lines, epoch_s, walls, peak RSS); limits
(spec list); expectation vs outcome; **ELI5**. Ledger: rename the group "24,000 steps, arm D" to
"Long horizon, arm D (24,000 and 48,000 steps; never compared with the 10-epoch table)", add P48
beside S30 and P24, a "Long run on more poses (030)" paragraph after the 029 one, a regularity
bullet if H is HORIZON_HELPS or HORIZON_DOES_NOT, and P48's epoch time and peak RSS in the
timings line.

## Conflicts

None expected: 029 is committed at `61946c8` and no other slice is in flight.
`specs/roadmap.md`, `docs/reference/results-ledger.md`, `docs/HANDOFF-2026-12-10.md` and
`.claude/handoffs/HANDOFF.md` change only in block C, appended in the named places.
