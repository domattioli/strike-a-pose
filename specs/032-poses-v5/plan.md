# Implementation Plan: More poses again, at the long horizon

Spec: [spec.md](spec.md). Branch `032-poses-v5` from `031-disk-loader` (`edccea5`). Two configs,
one queue, one file test, one pathspec in an existing test, then the campaign and results. No
change under `src/`.

## Files

| File | New | Content |
|---|---|---|
| `configs/smpl_proc_v5/generate.yaml` | yes | dataset `smpl_proc_v5` |
| `configs/smpl_proc_v5/ae_l128_direct_p48v5.yaml` | yes | arm P48v5 |
| `docs/campaign-scripts/poses032_queue.sh` | yes | queue (full text below) |
| `tests/test_poses032_files.py` | yes | config and queue file tests (tasks T010) |
| `tests/test_longrun030_files.py` | no | one pathspec in `test_no_code_change_030` (spec finding 7) |
| `splits/smpl_proc_v5.json` | yes, block C | written by the queue, committed (spec doubt 6) |
| `docs/results/032-poses-v5/` | yes, block C | records + README after the run |

No other file under `src/`, `scripts/`, `configs/`, `tests/`, `splits/` or
`docs/campaign-scripts/` changes. Never `src/` (any file), `uv.lock`, `pyproject.toml` (spec
FR-003; training code guarded against `5020624` by `tests/test_loader031_files.py::test_train_base_031`,
by the new test and by the queue). If block B finds that any change under `src/` is truly
needed, stop and hand back to the lead.

## Configs (spec Q2, Q5)

`configs/smpl_proc_v5/generate.yaml` (full text; data lines byte-identical to the v4 file except
the two named):

    # smpl_proc_v5 = smpl_proc_v4 with 27,200 poses (spec 032; config-only). Same seed (0): the
    # procedural sampler draws pose by pose from one stream, so poses 0-14399 are v4's poses and
    # 14400-27199 are new. Run: strike-a-pose-data generate --config configs/smpl_proc_v5/generate.yaml --seed 0
    # Split: strike-a-pose-data extend-split (v4's val and test kept, every new pose to train; spec 032).
    dataset_name: smpl_proc_v5
    output_root: data/generated
    smpl_model_path: assets/smpl/SMPL_NEUTRAL.npz
    pose_source: procedural
    num_poses: 27200                 # spec 032: v4's 14,400 + 12,800 new, all new ones to train (25,600 train = 2x v4)
    num_betas: 10
    image: {height: 256, width: 192}
    camera_ring: {count: 8, distance_m: 3.5, height_m: 0.0, focal_px: 320.0}

`configs/smpl_proc_v5/ae_l128_direct_p48v5.yaml` = `configs/smpl_proc_v4/ae_l128_direct_p48.yaml`
with its two top comment lines replaced by

    # spec 032 arm P48v5: arm D recipe on smpl_proc_v5 as P48 (ae_l128_direct_p48.yaml): 25,600 train poses
    # (2x), 15 epochs = 48,000 optimizer steps as P48, cosine LR to 0 over them; seed 0, train fit scored.

these four lines (inline comments at column 40 as in the base file):

    run_name: ae-l128-direct-p48v5-smpl_proc_v5
    dataset_dir: data/generated/smpl_proc_v5
    split_file: splits/smpl_proc_v5.json
    epochs: 15                             # spec 032: equal steps with P48 (15 x 3200 = 48000, cosine horizon 48000)

and, appended after the last line,

    # spec 032 (specs/032-poses-v5/)
    train_images: disk                     # spec 031 loader: the 204,800 train images do not fit in memory

Every other line byte-identical (all other comments, `early_stop: null`, the spec 026 block).

Steps: 25,600 poses × 8 views = 204,800 images / 64 = 3,200 per epoch; × 15 = 48,000 (P48: 1,600
× 30 = 48,000). Glob safety: `ae-l128-direct-p48v5-smpl_proc_v5`, `pose-errors-p48-repro032`,
`pose-errors-p48v5`, `pose-errors-p48v5-on-v4`, each followed by `-2026`, are not a prefix of any
other run name (`ae-l128-direct-p48-smpl_proc_v4`, `pose-errors-p48`, `pose-errors-p48-on-v3`,
`pose-errors-p24-repro030`, the arm D names), nor the reverse.

## Existing test (spec finding 7; pathspec only)

In `tests/test_longrun030_files.py::test_no_code_change_030`, the `61946c8` diff gains one
pathspec after `"splits/",`:

        ":(exclude)splits/smpl_proc_v5.json",  # spec 032: v5's superset split is added

Nothing else in that file changes.

## Queue (`docs/campaign-scripts/poses032_queue.sh`; full text, POSIX `sh`)

Modelled on `poses029_queue.sh` (generation, `extend-split`, `check-superset`) and
`longrun030_queue.sh` (`r0`, resume guard per launch); `gen` takes the config and the dataset dir
(v4 only if missing, then v5); `r0` runs before the v5 generation (spec decision 5).

    #!/bin/sh
    # Spec 032 more poses at the long horizon (specs/032-poses-v5/): re-score P48's checkpoint (rule R0:
    # test 53.1495, val 54.646, exact), generate smpl_proc_v5 (v4's generator, 27200 poses, seed 0: poses
    # 0-14399 are v4's), write the superset split (v4's val and test kept, every new pose to train: 25600
    # train poses), check that v4's samples inside v5 are byte-identical (rule C0), train arm P48v5 (arm D
    # recipe, train_images: disk, seed 0, 15 epochs = 48000 steps = P48's step budget, train fit scored) and
    # run the pose-error analyses of P48v5 on v5 (test, val) and on v4 (test, val, train).
    # About 7-8.5 h: four (at most six) tracked tasks.
    # Run as ONE tracked background task (timeout 2 h); keep the session active; run nothing else meanwhile.
    # Copy to data/poses032_queue.sh; run: sh data/poses032_queue.sh >> data/poses032_queue.log 2>&1
    # Idempotent: finished steps are skipped; a generation killed part-way (manifest not complete) is
    # redone with --overwrite; unfinished training resumes from checkpoint.pt (saved every epoch; the
    # train images are repacked each session); a training dir killed before its first checkpoint, or an
    # analysis dir without pose_errors.json, is moved to runs/stale032/ and restarted fresh (not counted as OOM).
    # Terminal lines: the final "DONE" line with the QUEUE prefix (last line), QUEUE_INCOMPLETE, MEMORY_STOP.
    cd /home/user/strike-a-pose
    mkdir -p data
    exec 9> data/smpl_queue.lock
    flock -n 9 || { echo "[$(date -u +%H:%M:%S)] another queue holds the lock; exiting"; exit 0; }
    U="uv run --locked"
    MEM_NEED_MB=9728    # spec 032 Q7: P48v5 projected peak RSS about 7.0 GB (031 M5 6626.9 MB + v5 manifests) + 2 GB
    DISK_NEED_MB=17408  # spec 032 Q7: smpl_proc_v5 about 4.8 GB + the 9600 MiB train-image pack + headroom
    LAUNCH="$(cat /proc/sys/kernel/random/boot_id)-$$"  # resume guard per queue launch (as spec 030 decision 5)
    c4=configs/smpl_proc_v4
    c5=configs/smpl_proc_v5
    V4=data/generated/smpl_proc_v4
    V5=data/generated/smpl_proc_v5
    SP4=splits/smpl_proc_v4.json
    SP5=splits/smpl_proc_v5.json
    C0=data/superset032.json
    P=ae-l128-direct-p48v5-smpl_proc_v5
    Q=ae-l128-direct-p48-smpl_proc_v4
    PRR=pose-errors-p48-repro032
    PEP=pose-errors-p48v5
    PEX=pose-errors-p48v5-on-v4
    Q_REC=docs/results/030-long-run-v4/ae-l128-direct-p48-smpl_proc_v4-20261220T200253Z
    TRAIN_BASE=5020624   # spec 032 FR-003: training code of the 031 disk loader (guard base since 031)
    V4_RAW=ef5f74b8ffea376b026cfebba467ecd0946eabb5e2d06792cd87566352d7c08d   # P48's dataset.manifest_sha256 (raw manifest.json bytes)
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
    gen() {  # $1 generator config, $2 dataset dir (spec 032 Q2): not resumable; a missing or incomplete dataset is regenerated
      if [ -f $2/manifest.json ] && grep -q '"complete": true' $2/manifest.json; then return 0; fi
      memcheck "generation of $2"
      ow=""
      if [ -e $2 ]; then ow="--overwrite"; log "STALE $2 incomplete (generation killed part-way); regenerating with --overwrite"; fi
      rm -f $C0  # a new dataset needs a new superset check
      log "start generation $2"; $U strike-a-pose-data generate --config $1 --seed 0 $ow; rc=$?
      [ "$rc" = 137 ] && memstop "generation of $2 killed (exit 137)"
      [ "$rc" != 0 ] && { log "QUEUE_INCOMPLETE: generation of $2 exit $rc"; exit 1; }
      return 0
    }
    pin4() {  # the committed v4 split pins the generated v4 manifest content (12800 train poses)
      $U python -c "import json,sys;from strike_a_pose.data import manifest_content_sha256 as h;from strike_a_pose.datagen.io import load_manifest as m;s=json.load(open('$SP4'));sys.exit(0 if h(m('$V4'))==s['manifest_content_sha256'] and s['algorithm']=='superset-v1' and s['counts']['train']['poses']==12800 else 1)" >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: $SP4 does not pin the generated smpl_proc_v4 (or is not the 12800-pose superset split)"; exit 1; }
    }
    split5() {  # spec 032 Q3: superset split of v5 on v4's (validates the dataset first)
      [ -f $SP5 ] && return 0
      memcheck "extend-split"
      log "start extend-split"; $U strike-a-pose-data extend-split $V5 --base-split $SP4 --out $SP5 || { log "QUEUE_INCOMPLETE: extend-split failed (invalid smpl_proc_v5 or split error)"; exit 1; }
    }
    pin5() {  # the v5 split pins the generated v5 manifest content; 25600 train poses = 48000 steps in 15 epochs
      $U python -c "import json,math,sys;from strike_a_pose.data import manifest_content_sha256 as h;from strike_a_pose.datagen.io import load_manifest as m;s=json.load(open('$SP5'));n=s['counts']['train']['poses'];sys.exit(0 if h(m('$V5'))==s['manifest_content_sha256'] and s['algorithm']=='superset-v1' and n==25600 and math.ceil(n*8/64)*15==48000 else 1)" >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: $SP5 does not pin the generated smpl_proc_v5 (or is not the 25600-pose superset split)"; exit 1; }
    }
    c0() {  # spec 032 rule C0 (spec 029 C0, base v4): v4's test and val samples byte-identical inside v5
      if [ ! -f $C0 ]; then
        memcheck "check-superset"
        log "start check-superset"; $U strike-a-pose-data check-superset --base-dir $V4 --base-split $SP4 --dir $V5 --split $SP5 --out $C0 || { log "QUEUE_INCOMPLETE: check-superset failed"; exit 1; }
      fi
      grep -q '"common_test": true' $C0 && return 0
      if [ -f data/superset032.override ]; then log "C0 NOT_COMMON; lead ruling in data/superset032.override: going on (rescored fallback)"; return 0; fi
      log "QUEUE_INCOMPLETE: C0 NOT_COMMON (v4's test or val samples differ inside v5; see $C0); the lead rules before any training"
      exit 1
    }
    train() {  # $1 config, $2 run_name prefix
      d=$(latest "$2")
      if [ -n "$d" ] && [ -f "$d/aborted.json" ]; then log "ABORTED $d (see aborted.json); skipping"; return 0; fi
      if [ -n "$d" ] && [ -f "$d/metrics.json" ]; then return 0; fi
      if [ -n "$d" ] && [ ! -f "$d/checkpoint.pt" ]; then
        # killed before its first checkpoint (e.g. the 2-hour task cap): nothing to resume and not an OOM
        mkdir -p runs/stale032 && mv "$d" runs/stale032/ && log "STALE $d had no checkpoint.pt; moved to runs/stale032/; starting fresh (not counted as OOM)"
        d=""
      fi
      memcheck "$2"
      if [ -z "$d" ]; then log "start $2"; $U strike-a-pose-train --config "$1"; rc=$?
      else
        # OOM guard: a second failed resume of the same run in the same queue launch -> terminal stop (per launch, as spec 030).
        if [ -f "$d/resume_tried" ] && [ "$(cat "$d/resume_tried")" = "$LAUNCH" ]; then memstop "$d unfinished after a resume (likely OOM)"; fi
        echo "$LAUNCH" > "$d/resume_tried"; log "resume $d"; $U strike-a-pose-train --resume "$d"; rc=$?
      fi
      [ "$rc" = 137 ] && memstop "$2 trainer killed (exit 137)"
      [ "$rc" != 0 ] && log "train exit $rc for $2"
    }
    errors() {  # $1 training run_name prefix, $2 analysis run_name, then extra pose-errors arguments (spec 032 Q6)
      t=$(latest "$1"); r=$2; shift 2
      if [ -z "$t" ] || [ ! -f "$t/metrics.json" ] || [ ! -f "$t/checkpoint.pt" ]; then log "skip $r: no finished $1 with checkpoint.pt"; return 0; fi
      e=$(latest "$r")
      if [ -n "$e" ] && [ -f "$e/pose_errors.json" ]; then return 0; fi
      if [ -n "$e" ]; then
        mkdir -p runs/stale032 && mv "$e" runs/stale032/ && log "STALE $e had no pose_errors.json; moved to runs/stale032/; starting fresh"
      fi
      memcheck "$r"
      log "start $r on $t"; $U strike-a-pose-eval pose-errors --run-dir "$t" --run-name "$r" "$@"; rc=$?
      [ "$rc" = 137 ] && memstop "$r analysis killed (exit 137)"
      [ "$rc" != 0 ] && log "pose-errors exit $rc for $r"
    }
    r0() {  # spec 032 rule R0: P48's checkpoint re-scored in this environment, before the v5 generation
      t=$(latest $Q)
      if [ -z "$t" ] || [ ! -f "$t/checkpoint.pt" ]; then log "R0 not checked: no P48 checkpoint.pt in runs/"; return 0; fi
      if [ "$(sha256sum $V4/manifest.json | cut -d' ' -f1)" != "$V4_RAW" ]; then log "R0 not checked: smpl_proc_v4 regenerated since P48 (raw manifest differs)"; return 0; fi
      errors $Q $PRR --splits test val
      e=$(latest $PRR)
      if [ -n "$e" ] && [ -f "$e/pose_errors.json" ] && $U python -c "import json,sys;d=json.load(open('$e/pose_errors.json'));s=d['splits'];sys.exit(0 if d['verdicts']['A0']=='REPRODUCED' and s['test']['plain_mm']==53.1495 and s['val']['plain_mm']==54.646 and all(r['a0_exact'] for r in s.values()) else 1)" >/dev/null 2>&1; then log "R0 REPRODUCED exact ($e)"; return 0; fi
      if [ -f data/repro032.override ]; then log "R0 NOT_REPRODUCED; lead ruling in data/repro032.override: going on (provisional)"; return 0; fi
      log "QUEUE_INCOMPLETE: R0 NOT_REPRODUCED (P48 re-scored is not 53.1495 / 54.646 exact, or the analysis failed; see ${e:-runs/}); the lead rules before the v5 generation"
      exit 1
    }
    # preflight (spec 032 FR-002): every check before any compute
    memcheck "the preflight"
    ps -eo cmd | grep -q "[s]trike-a-pose-train" && { log "QUEUE_INCOMPLETE: a strike-a-pose-train process is already running (one owner per heavy job)"; exit 1; }
    ps -eo cmd | grep -q "[s]trike-a-pose-eval" && { log "QUEUE_INCOMPLETE: a strike-a-pose-eval process is already running (one owner per heavy job)"; exit 1; }
    ps -eo cmd | grep -q "[s]trike-a-pose-data" && { log "QUEUE_INCOMPLETE: a strike-a-pose-data process is already running (one owner per heavy job)"; exit 1; }
    free_mb=$(df -Pm . | awk 'NR==2{print $4}')
    [ "${free_mb:-0}" -ge "$DISK_NEED_MB" ] || { log "QUEUE_INCOMPLETE: ${free_mb:-?} MB disk free < $DISK_NEED_MB MB"; exit 1; }
    git ls-files --error-unmatch $SP4 >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: $SP4 is not committed (it is 029's committed superset split)"; exit 1; }
    grep -q ANCHOR_OK data/headz022_anchor.ok 2>/dev/null || { log "QUEUE_INCOMPLETE: environment anchor not passed (runbook step 5)"; exit 1; }
    $U python - >/dev/null 2>&1 <<'EOF' || { log "QUEUE_INCOMPLETE: slice 032 configs missing or wrong (block B first)"; exit 1; }
    import dataclasses
    import sys
    from strike_a_pose.datagen.config import load_config as load_gen
    from strike_a_pose.train.config import load_config
    g4 = load_gen("configs/smpl_proc_v4/generate.yaml")
    g5 = load_gen("configs/smpl_proc_v5/generate.yaml")
    ok = g5 == dataclasses.replace(g4, dataset_name="smpl_proc_v5", num_poses=27200)
    q = load_config("configs/smpl_proc_v4/ae_l128_direct_p48.yaml")
    p = load_config("configs/smpl_proc_v5/ae_l128_direct_p48v5.yaml")
    ok = ok and p == dataclasses.replace(
        q, run_name="ae-l128-direct-p48v5-smpl_proc_v5", dataset_dir="data/generated/smpl_proc_v5",
        split_file="splits/smpl_proc_v5.json", epochs=15, train_images="disk")
    ok = ok and (q.epochs, p.epochs) == (30, 15) and q.train_images == "memory" and p.seed == 0
    ok = ok and p.variational is False and p.context_pca_k is None and p.pose_weight == 10000.0
    ok = ok and p.select_weights == "final" and p.score_train_pose is True and p.lr_schedule == "cosine"
    ok = ok and p.pose_head_hidden == (256, 256) and p.early_stop is None
    sys.exit(0 if ok else 1)
    EOF
    git diff --quiet HEAD -- src/ uv.lock pyproject.toml configs/ splits/ || { log "QUEUE_INCOMPLETE: src/, configs/, splits/ or lock files dirty (commit or stash first)"; exit 1; }
    # spec 032 FR-003: training code and dependencies identical to the 031 disk loader (guard base 5020624)
    git diff --quiet $TRAIN_BASE HEAD -- src/strike_a_pose/train uv.lock pyproject.toml || { log "QUEUE_INCOMPLETE: training code or dependencies changed since $TRAIN_BASE (spec 032 FR-003)"; exit 1; }
    [ -f "$Q_REC/metrics.json" ] || { log "QUEUE_INCOMPLETE: reference record $Q_REC missing"; exit 1; }
    [ -f assets/smpl/SMPL_NEUTRAL.npz ] || { log "QUEUE_INCOMPLETE: SMPL model file missing"; exit 1; }
    $U strike-a-pose-eval pose-errors --help 2>/dev/null | grep -q -- "--dataset-dir" || { log "QUEUE_INCOMPLETE: pose-errors --dataset-dir missing (029 code expected)"; exit 1; }
    $U strike-a-pose-data extend-split --help >/dev/null 2>&1 && $U strike-a-pose-data check-superset --help >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: extend-split or check-superset subcommand missing (029 code expected)"; exit 1; }
    done_one() { d=$(latest $1); [ -n "$d" ] && { [ -f "$d/aborted.json" ] || [ -f "$d/metrics.json" ]; }; }
    done_pe() { t=$(latest $1); { [ -z "$t" ] || [ ! -f "$t/metrics.json" ] || [ ! -f "$t/checkpoint.pt" ]; } && return 0; e=$(latest $2); [ -n "$e" ] && [ -f "$e/pose_errors.json" ]; }
    pending() { done_one $P || return 0; done_pe $P $PEP || return 0; done_pe $P $PEX || return 0; return 1; }
    pass=0
    while [ $pass -lt 2 ]; do
    pass=$((pass+1)); log "pass $pass"
    gen $c4/generate.yaml $V4
    pin4
    r0
    gen $c5/generate.yaml $V5
    split5
    pin5
    c0
    train $c5/ae_l128_direct_p48v5.yaml $P
    d=$(latest $P); [ -n "$d" ] && [ -f "$d/run_info.json" ] && peak "$d"
    errors $P $PEP --splits test val
    errors $P $PEX --dataset-dir $V4 --split-file $SP4 --splits test val train
    pending || break
    done
    pending && { log "QUEUE_INCOMPLETE after $pass passes (see exit lines)"; exit 1; }
    log "QUEUE_DONE"

Notes for the implementer: the heredoc body lines and `EOF` start at column 0 in the real file
(the 4-space indent above is Markdown only; the heredoc's continuation lines keep their 4 spaces
relative to column 0). Keep `QUEUE_DONE` exactly once, as `log "QUEUE_DONE"`, on the last line.
`splits/smpl_proc_v5.json` is untracked until the run agent commits it; `git diff --quiet HEAD
-- … splits/` ignores untracked files and `git_info()` reports `dirty` from tracked files only,
so P48v5's `run_info.json` stays clean. With P48's checkpoint gone, `r0` logs "R0 not checked"
and goes on. `pose-errors` never runs on v5's train split (spec decision 4): `errors $P $PEP`
passes `--splits test val` explicitly (the CLI default is `test train`). The R0 run
(`pose-errors-p48-repro032`) is not in `pending`: `r0` itself stops the queue when it fails.

## Time

Measured: v4 generation 1,999 s for 14,400 poses, v3 18.7 min for 8,000 (0.139 s per pose); v4
`extend-split` 22 s and `check-superset` 75 s (029 log); P48 re-score (test, val) 44.3 s (030);
031 run L (disk, v4): mean epoch 591.97 s (554.7–670.6 s), load per session 121–128 s; P48 (in
memory) 697.75 s; P48's own analysis (test, train 102,400) 213.8 s at 6,181.3 MB; P48 final
scoring (train fit 102,400, val, test) about 6–8 min.

| Step | Estimate |
|---|---|
| Preflight, four launches | ≈ 4 min |
| R0 (P48 on test + val) | ≈ 1 min |
| Generation of v5 (27,200 poses) | ≈ 63 min |
| extend-split (validates 217,600 samples) | ≈ 1 min |
| check-superset (12,800 val and test samples hashed in each dataset, 102,400 train entries compared) | ≈ 2–3 min |
| P48v5 pack × 4 sessions (≈ 250 s each) | ≈ 17 min |
| P48v5 epochs: 15 × 1,190 s (1,184–1,400 s) | ≈ 298 min (296–350) |
| Partial epochs lost at three task caps | ≈ 20–45 min |
| P48v5 train fit (204,800) + scoring | ≈ 10 min |
| P48v5 own analysis (test + val) | ≈ 1 min |
| P48v5 on v4 (test + val + train 102,400) | ≈ 4 min |
| Total | ≈ 420–500 min (7.0–8.3 h) |

At 1,190 s per epoch: task 1: preflight, R0, generation, split, C0 (≈ 70 min), pack, epochs 1–2
(the cap cuts epoch 3). Tasks 2 and 3: repack, five epochs each (to 7, to 12). Task 4: repack,
epochs 13–15, train fit, scoring, both analyses (≈ 80 min). At P48's rate (≈ 1,400 s): one epoch
in task 1, four per later task, a fifth task for epochs 14–15 and scoring. **Four tasks expected;
at most six** (five at the slow rate; one more if v4 must be regenerated, ≈ 35 min). After a
container rebuild, runbook steps 2–5 first in a task of their own (≈ 50 min, no queue, not
counted).

Disk: v5 ≈ 4.8 GB (v4 is 2.5 GB for 14,400 poses), the pack 9,600 MiB (10.07 GB) in the run
directory during each session (deleted after the train fit), run and analysis dirs < 0.2 GB:
≈ 15 GB at the peak against 45 GB free; `DISK_NEED_MB=17408` at every launch. Inodes: 652,800 new
files against 15.95 million free.

## Run (block C; lead's run agent only, one owner)

`cp docs/campaign-scripts/poses032_queue.sh data/`, then ONE tracked background Bash command,
`run_in_background: true`, `timeout: 7200000`:

    cd /home/user/strike-a-pose && sh data/poses032_queue.sh >> data/poses032_queue.log 2>&1

Before each launch: `free -m` (available ≥ 9,728 MB), `df -h .` (≥ 17 GB free), `flock -n
data/smpl_queue.lock true` (exit 0), `git status --short` lists nothing but
`splits/smpl_proc_v5.json` (after the data stage, until it is committed), no `strike-a-pose-*`
process and no queue shell (`ps -eo pid,lstart,cmd | grep -E "[s]trike-a-pose|[p]oses032_queue"`).
Run nothing else while the queue runs, tests included. When a task ends without `QUEUE_DONE`,
start the same command again in a new tracked task, at once.

Split commit (spec doubt 6): after the first task, if `splits/smpl_proc_v5.json` exists and
`data/superset032.json` contains `"common_test": true`, hand back so the orchestrator commits that
one file (message `032: superset split for smpl_proc_v5 (written by the queue; C0 COMMON)`) before
the next launch; nothing else is committed mid-run.

Stops: `QUEUE_INCOMPLETE: R0 NOT_REPRODUCED` or `C0 NOT_COMMON`: stop and report to the lead with
the file named in the line; only the lead writes `data/repro032.override` or
`data/superset032.override`. `QUEUE_INCOMPLETE: MemAvailable`: another job holds memory; tell the
lead. At most six tasks; on `MEMORY_STOP` or a sixth task without `QUEUE_DONE`, stop and report
to the lead. A task killed while a pack exists leaves `runs/<P48v5 dir>/train_images.u8`
(10 GB); the next session overwrites it; delete it only if the run is abandoned.

## Results

Copy into `docs/results/032-poses-v5/` (never `.pt`, never `train_images.u8`): P48v5 `config.yaml
history.csv metrics.json recon_val.png run_info.json`; per analysis run (`pose-errors-p48-repro032`
if present, `pose-errors-p48v5`, `pose-errors-p48v5-on-v4`) `config.yaml run_info.json
pose_errors.json`; `data/superset032.json` as `superset_check.json`. Numbers (nothing else
running):

    uv run --locked python - <<'EOF'
    import csv, glob, hashlib, json, re
    R32 = "docs/results/032-poses-v5"
    R30 = "docs/results/030-long-run-v4"
    P48_REC = R30 + "/ae-l128-direct-p48-smpl_proc_v4-20261220T200253Z"
    P48_PE = R30 + "/pose-errors-p48-20261221T021553Z"
    P24_REC = "docs/results/029-more-poses/ae-l128-direct-p24-smpl_proc_v4-20261220T155809Z"
    S30_REC = "docs/results/028-schedule-ambiguity/ae-l128-direct-e30-smpl_proc_v3-20261220T112428Z"
    M, U = 4.2, 2.09
    P_TEST, P_VAL, P_FIT = 53.1495, 54.6460, 38.5110
    G_P = P_TEST - P_FIT
    DV29, DG29 = 58.1753 - 65.6568, (58.1753 - 48.9917) - (65.6568 - 43.8194)
    M5_031, PROJ_PEAK, PROJ_EPOCH, PROJ_PACK, PROJ_GEN = 6626.9, 7000.0, (1184, 1198), 250, 3780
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
                "epoch_s": [float(r["epoch_s"]) for r in h]}
    q, p24, s30 = row(P48_REC), row(P24_REC), row(S30_REC)
    assert (q["test"], q["val"], q["train_fit"], q["steps"]) == (P_TEST, P_VAL, P_FIT, 48000)
    assert p24["steps"] == s30["steps"] == 24000
    rr = load(one(f"{R32}/pose-errors-p48-repro032-2026*"))
    R0 = "not checked"
    if rr is not None:
        sp = rr["splits"]
        ok = (rr["verdicts"]["A0"] == "REPRODUCED" and sp["test"]["plain_mm"] == P_TEST
              and sp["val"]["plain_mm"] == P_VAL and all(r["a0_exact"] for r in sp.values()))
        R0 = "REPRODUCED" if ok else "NOT_REPRODUCED"
    print("R0", R0, {k: (r["plain_mm"], r["recorded_mm"]) for k, r in (rr or {"splits": {}})["splits"].items()})
    c0 = json.load(open(f"{R32}/superset_check.json"))
    print("C0", c0["c0"], "SUPERSET", c0["superset"], "manifest problems", c0["manifest_problems"],
          "split problems", c0["split_problems"], "split match", c0["split_match"])
    for k, v in c0["samples"].items():
        print("  samples", k, v)
    p_dir = one(f"{R32}/ae-l128-direct-p48v5-smpl_proc_v5-2026*")
    p = row(p_dir)
    print("P48v5", p_dir, {k: v for k, v in (p or {}).items() if k not in ("train_pose", "lr", "epoch_s")})
    if p is not None:
        sha = hashlib.sha256(open("splits/smpl_proc_v5.json", "rb").read()).hexdigest()
        print("split file sha matches P48v5 record:", sha == p["split_sha"])
    pe = {n: load(one(f"{R32}/{n}-2026*")) for n in ("pose-errors-p48v5", "pose-errors-p48v5-on-v4")}
    x0_ok = True
    for n, x in pe.items():
        if x is None:
            print("X0", n, "missing")
            x0_ok = False
            continue
        print("X0", n, x["verdicts"]["A0"], "cross", x.get("cross"))
        for sp, r in x["splits"].items():
            print("   ", sp, r["samples"], "plain", r["plain_mm"], "recorded", r["recorded_mm"],
                  "exact", r["a0_exact"], "same poses", r.get("same_poses_as_run"))
            if r["recorded_mm"] is not None and not r["a0_exact"]:
                x0_ok = False
    label = ("rescored (C0 NOT_COMMON)" if c0["c0"] != "COMMON"
             else "provisional (environment differs)" if R0 == "NOT_REPRODUCED"
             else "provisional (cross-scoring differs)" if not x0_ok else "")
    V = G = "INCOMPLETE"
    if p is not None:
        test = p["test"] if c0["c0"] == "COMMON" else pe["pose-errors-p48v5-on-v4"]["splits"]["test"]["plain_mm"]
        dV = test - P_TEST
        V = "POSES_HELP" if dV <= -M else "POSES_DO_NOT" if dV >= -U else "UNCLEAR"
        g = test - p["train_fit"]
        dg = g - G_P
        G = "GAP_NARROWS" if dg <= -M else "GAP_WIDENS" if dg >= M else "GAP_SIMILAR"
        print("V", V, label, "dV", dV, "(P48v5", test, "- P48", P_TEST, ")", "more poses hurt at equal steps" if dV >= M else "")
        print("G", G, label, "g(P48v5)", g, "g(P48)", G_P, "dg", dg)
        x4 = pe["pose-errors-p48v5-on-v4"]
        if x4 is not None and "train" in x4["splits"]:
            f4, n4 = x4["splits"]["train"]["plain_mm"], x4["splits"]["train"]["samples"]
            na, d1 = p["fit_samples"], f4 - P_FIT
            print("D1 fit on P48's 102,400 images", f4, "dfit4", d1,
                  "worse" if d1 >= M else "better" if d1 <= -M else "about the same",
                  "| new-pose fit", (na * p["train_fit"] - n4 * f4) / (na - n4) if c0["superset"] else "not estimable (SUPERSET no)")
        g24 = p24["test"] - p24["train_fit"]
        print("D2 P48v5 - P24 (15 passes per pose each; twice the poses and twice the steps):",
              "test", test - p24["test"], "val", p["val"] - p24["val"], "fit", p["train_fit"] - p24["train_fit"], "gap", g - g24)
        print("D3 second doubling (48,000 steps) dV", dV, "dg", dg, "| first doubling (029, 24,000 steps) dV", DV29, "dg", DG29)
        print("D5 val", p["val"], "minus P48", p["val"] - P_VAL, "| final train_pose", p["train_pose"][-1], "P48", q["train_pose"][-1])
        print("D5 train_pose at equal steps (P48v5 epoch k vs P48 epoch 2k):",
              [(k + 1, p["train_pose"][k], q["train_pose"][2 * k + 1]) for k in range(len(p["train_pose"]))])
        print("D5 lr equal at equal steps:", all(abs(p["lr"][k] - q["lr"][2 * k + 1]) <= 1e-12 for k in range(len(p["lr"]))))
        gS, gP24 = s30["test"] - s30["train_fit"], g24
        print("D6 grid (test, train fit, gap): 6,400 @24k S30", (s30["test"], s30["train_fit"], gS),
              "| 6,400 @48k not run | 12,800 @24k P24", (p24["test"], p24["train_fit"], gP24),
              "| 12,800 @48k P48", (P_TEST, P_FIT, G_P), "| 25,600 @24k not run | 25,600 @48k P48v5", (test, p["train_fit"], g))
        info = json.load(open(p_dir + "/run_info.json"))
        loads = [float(x) for x in re.findall(r"loaded train 204800 / val 6400 images \((\d+) s\)",
                                               open("data/poses032_queue.log").read())]
        es = p["epoch_s"]
        print("D7 peak RSS", info["peak_rss_mb"], "vs 031 M5", M5_031, "and", PROJ_PEAK,
              "| mean epoch_s", sum(es) / len(es), "range", min(es), max(es), "vs", PROJ_EPOCH,
              "| loads per session", loads, "vs", PROJ_PACK, "| sessions", [s["start_epoch"] for s in info["sessions"]],
              "| train wall", info["train_wall_s"], "run wall", info["wall_s"])
        gi = json.load(open("data/generated/smpl_proc_v5/run_info.json"))
        print("D7 generation", gi["started_utc"], "to", gi["finished_utc"], "vs", PROJ_GEN, "s")
    keys = ("plain_mm", "mirror_gain_mm", "flip_fraction", "view_spread_mm", "worst_view", "best_view",
            "axis_minus_diagonal_mm", "depth_excess_mm", "axis_oracle_gain_mm", "axis_rms_mm")
    qa = load(P48_PE)
    for name, sp, lab in (("pose-errors-p48v5", "test", "test"),
                          ("pose-errors-p48v5-on-v4", "train", "train (on P48's 102,400 training images, not P48v5's own)")):
        if pe[name] is not None and sp in pe[name]["splits"]:
            a, b = pe[name]["splits"][sp], qa["splits"][sp]
            print("D4", lab, {k: (a[k], b[k]) for k in keys})
            print("   P48v5 top joints", sorted(a["by_joint"].items(), key=lambda kv: -kv[1])[:5])
            print("   joint change P48v5 - P48", {j: a["by_joint"][j] - b["by_joint"][j] for j in a["by_joint"]})
    if pe["pose-errors-p48v5"] is not None:
        print("D4 module labels (descriptive; A3 uncalibrated)", pe["pose-errors-p48v5"]["verdicts"])
    if V == "INCOMPLETE":
        nxt = "INCOMPLETE: relaunch the queue"
    elif V == "UNCLEAR":
        nxt = "UNCLEAR: a seed range first"
    elif V == "POSES_HELP":
        nxt = ("POSES_HELP + GAP_WIDENS: variety helps but memorisation grows (regularisation arm)" if G == "GAP_WIDENS"
               else "POSES_HELP: variety still pays (A: VAE control on v5 at 48,000 steps; B: P48v5 at 96,000 steps)")
    else:
        nxt = ("POSES_DO_NOT + GAP_NARROWS: capacity at the long horizon" if G == "GAP_NARROWS"
               else "POSES_DO_NOT: data no longer the lever (VAE control on v4 at 48,000 steps, or capacity)")
    print("decision row:", nxt, label)
    EOF

Also confirm: P48v5 `metrics.json` `selection.weights` final at epoch 15, `training.steps` 48,000,
`train_poses` 25,600, `train_samples` 204,800, `train_fit.samples` 204,800, `dataset.name`
smpl_proc_v5, `pose_head.hidden` [256, 256]; `config.yaml` has `train_images: disk`;
`history.csv` 15 rows, last `lr` ≈ 0, and the "lr equal at equal steps" line true; `run_info.json`
every session git dirty false (commit `<block-B commit>` or the split commit); no
`train_images.u8` left in the run dir; every `pose_errors.json` `complete: true`, source epoch =
the run's last epoch, 8 views; the cross run's `same_poses` true for test and val and false for
train; `superset_check.json` `new_poses` 12,800, `new_first` 14400, `new_last` 27199,
`new_contiguous` true; `git diff --quiet 5020624 HEAD -- src/strike_a_pose/train uv.lock
pyproject.toml` exit 0. Report every `STALE` / `resume` / `R0` / `QUEUE_INCOMPLETE` line, the
tasks used, peak RSS of every analysis run.

README in the style of `docs/results/030-long-run-v4/README.md`: verdict lines (R0, C0, X0, V, G
with numbers and any label); what ran; main table (S30, P24, P48, P48v5: dataset, train poses,
epochs, steps, passes per pose, test head, val head, train fit, gap, final `train_pose`, ΔV vs
P48); D1; D2; D3; D4 table (P48v5 test against P48 test; the train side labelled); D5; the D6
grid with the two empty cells marked "not run"; D7 table (projection against measurement); the
decision-table row that fires (copied from the spec); what it says (copied); checks; run log
(tasks, resumes, `STALE` lines, generation wall, epoch_s, packs, walls, peak RSS); limits (spec
list); expectation vs outcome; **ELI5**. Ledger: header line gains `smpl_proc_v5` (27,200 poses,
superset of v4, split 204,800 / 6,400 / 6,400; 25,600 / 800 / 800 poses); P48v5 added to the
group "Long horizon, arm D (24,000 and 48,000 steps; never compared with the 10-epoch table)"; a
"More poses at the long horizon (032)" paragraph after the 031 one; a regularity bullet if V is
POSES_HELP or POSES_DO_NOT; P48v5's epoch time, pack time, peak RSS and the v5 generation time in
the timings line.

## Conflicts

None expected: 031 is committed at `dd3dadd` and the scope at `edccea5`; no other slice is in
flight. The one change to an existing test is the pathspec of spec finding 7.
`specs/roadmap.md`, `docs/reference/results-ledger.md`, `docs/HANDOFF-2026-12-10.md` and
`.claude/handoffs/HANDOFF.md` change only in block C, appended in the named places.
