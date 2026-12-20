#!/bin/sh
# Spec 028 schedule and ambiguity (specs/028-schedule-ambiguity/): arm S30 (arm D recipe, seed 0,
# 30 epochs = 24000 optimizer steps, cosine over the 30 epochs, train fit scored) and the pose-error
# analysis (strike-a-pose-eval pose-errors; CPU, minutes) of arm R (026) and of S30.
# Steps: R (trained only if runs/ lost it, ~60 min) -> analysis of R -> S30 (~2.7 h) -> analysis of S30.
# About 2.9 h with R present: two (at most four) tracked tasks; three after a container rebuild.
# Run as ONE tracked background task (timeout 2 h); keep the session active; run nothing else meanwhile.
# Copy to data/sched028_queue.sh; run: sh data/sched028_queue.sh >> data/sched028_queue.log 2>&1
# Idempotent: finished steps are skipped, unfinished training resumes from checkpoint.pt; a training
# dir killed before its first checkpoint, or an analysis dir without pose_errors.json, is moved to
# runs/stale028/ and restarted fresh (not counted as OOM).
# Terminal lines: the final "DONE" line with the QUEUE prefix (last line), QUEUE_INCOMPLETE, MEMORY_STOP.
cd /home/user/strike-a-pose
mkdir -p data
exec 9> data/smpl_queue.lock
flock -n 9 || { echo "[$(date -u +%H:%M:%S)] another queue holds the lock; exiting"; exit 0; }
U="uv run --locked"
MEM_NEED_MB=8192   # spec 028 Q6: peak RSS of an arm D run 6.05-6.17 GB (026) + 2 GB headroom
c=configs/smpl_proc_v3
R=ae-l128-direct-ref026-smpl_proc_v3
S=ae-l128-direct-e30-smpl_proc_v3
PER=pose-errors-ref026
PES=pose-errors-e30
R_REC=docs/results/026-pose-limit/ae-l128-direct-ref026-smpl_proc_v3-20261220T055754Z
TRAIN_BASE=d16a744   # training code of the 026 runs (spec 028 FR-003)
CONTENT_SHA=d3cc3594061d300552d9050f250bbd1c3bdbe5fc113033160d42d0c4a27b88f7   # splits/smpl_proc_v3.json manifest_content_sha256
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
train() {  # $1 config, $2 run_name prefix
  d=$(latest "$2")
  if [ -n "$d" ] && [ -f "$d/aborted.json" ]; then log "ABORTED $d (see aborted.json); skipping"; return 0; fi
  if [ -n "$d" ] && [ -f "$d/metrics.json" ]; then return 0; fi
  if [ -n "$d" ] && [ ! -f "$d/checkpoint.pt" ]; then
    # killed before its first checkpoint (e.g. the 2-hour task cap): nothing to resume and not an OOM
    mkdir -p runs/stale028 && mv "$d" runs/stale028/ && log "STALE $d had no checkpoint.pt; moved to runs/stale028/; starting fresh (not counted as OOM)"
    d=""
  fi
  memcheck "$2"
  if [ -z "$d" ]; then log "start $2"; $U strike-a-pose-train --config "$1"; rc=$?
  else
    # OOM guard: a second failed resume of the same run on the same boot -> terminal stop
    bid=$(cat /proc/sys/kernel/random/boot_id)
    if [ -f "$d/resume_tried" ] && [ "$(cat "$d/resume_tried")" = "$bid" ]; then memstop "$d unfinished after a resume (likely OOM)"; fi
    echo "$bid" > "$d/resume_tried"; log "resume $d"; $U strike-a-pose-train --resume "$d"; rc=$?
  fi
  [ "$rc" = 137 ] && memstop "$2 trainer killed (exit 137)"
  [ "$rc" != 0 ] && log "train exit $rc for $2"
}
errors() {  # $1 training run_name prefix, $2 analysis run_name (spec 028 Q3)
  t=$(latest "$1")
  if [ -z "$t" ] || [ ! -f "$t/metrics.json" ] || [ ! -f "$t/checkpoint.pt" ]; then log "skip $2: no finished $1 with checkpoint.pt"; return 0; fi
  e=$(latest "$2")
  if [ -n "$e" ] && [ -f "$e/pose_errors.json" ]; then return 0; fi
  if [ -n "$e" ]; then
    mkdir -p runs/stale028 && mv "$e" runs/stale028/ && log "STALE $e had no pose_errors.json; moved to runs/stale028/; starting fresh"
  fi
  memcheck "$2"
  log "start $2 on $t"; $U strike-a-pose-eval pose-errors --run-dir "$t" --run-name "$2"; rc=$?
  [ "$rc" = 137 ] && memstop "$2 analysis killed (exit 137)"
  [ "$rc" != 0 ] && log "pose-errors exit $rc for $2"
}
# preflight (spec 028 FR-005): every check before any compute
memcheck "the preflight"
ps -eo cmd | grep -q "[s]trike-a-pose-train" && { log "QUEUE_INCOMPLETE: a strike-a-pose-train process is already running (one owner per heavy job)"; exit 1; }
ps -eo cmd | grep -q "[s]trike-a-pose-eval" && { log "QUEUE_INCOMPLETE: a strike-a-pose-eval process is already running (one owner per heavy job)"; exit 1; }
[ -f data/generated/smpl_proc_v3/manifest.json ] && grep -q '"complete": true' data/generated/smpl_proc_v3/manifest.json && [ -f splits/smpl_proc_v3.json ] || { log "QUEUE_INCOMPLETE: smpl_proc_v3 data incomplete or split missing (finish the regeneration first)"; exit 1; }
$U python -c "import json,sys;from strike_a_pose.data import manifest_content_sha256 as h;from strike_a_pose.datagen.io import load_manifest as m;s=json.load(open('splits/smpl_proc_v3.json'))['manifest_content_sha256'];sys.exit(0 if h(m('data/generated/smpl_proc_v3'))==s=='$CONTENT_SHA' else 1)" >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: regenerated smpl_proc_v3 manifest content != split pin $CONTENT_SHA"; exit 1; }
grep -q ANCHOR_OK data/headz022_anchor.ok 2>/dev/null || { log "QUEUE_INCOMPLETE: environment anchor not passed (runbook step 5)"; exit 1; }
$U python - >/dev/null 2>&1 <<'EOF' || { log "QUEUE_INCOMPLETE: slice 028 configs missing or wrong (block B first)"; exit 1; }
import sys
from strike_a_pose.train.config import load_config
r = load_config("configs/smpl_proc_v3/ae_l128_direct_ref026.yaml")
s = load_config("configs/smpl_proc_v3/ae_l128_direct_e30.yaml")
ok = (r.epochs, s.epochs) == (10, 30)
for a in (r, s):
    ok = ok and a.seed == 0 and a.variational is False and a.pose_weight == 10000.0
    ok = ok and a.select_weights == "final" and a.score_train_pose is True
    ok = ok and a.lr_schedule == "cosine" and a.pose_head_hidden == (256, 256)
    ok = ok and a.train_pose_fraction == 1.0 and a.early_stop is None
sys.exit(0 if ok else 1)
EOF
git diff --quiet HEAD -- src/ uv.lock pyproject.toml || { log "QUEUE_INCOMPLETE: src/ or lock files dirty (commit or stash first)"; exit 1; }
# spec 028 FR-003: training code and dependencies identical to the 026 runs (R is reused or retrained as recorded)
git diff --quiet $TRAIN_BASE HEAD -- src/strike_a_pose/train uv.lock pyproject.toml || { log "QUEUE_INCOMPLETE: training code or dependencies changed since $TRAIN_BASE (spec 028 FR-003)"; exit 1; }
[ -f "$R_REC/metrics.json" ] || { log "QUEUE_INCOMPLETE: reference record $R_REC missing"; exit 1; }
[ -f assets/smpl/SMPL_NEUTRAL.npz ] || { log "QUEUE_INCOMPLETE: SMPL model file missing"; exit 1; }
$U strike-a-pose-eval pose-errors --help >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: pose-errors subcommand missing (block B first)"; exit 1; }
done_one() { d=$(latest $1); [ -n "$d" ] && { [ -f "$d/aborted.json" ] || [ -f "$d/metrics.json" ]; }; }
done_pe() { t=$(latest $1); [ -n "$t" ] && [ -f "$t/aborted.json" ] && return 0; e=$(latest $2); [ -n "$e" ] && [ -f "$e/pose_errors.json" ]; }
pending() { done_one $R || return 0; done_pe $R $PER || return 0; done_one $S || return 0; done_pe $S $PES || return 0; return 1; }
pass=0
while [ $pass -lt 2 ]; do
pass=$((pass+1)); log "pass $pass"
train $c/ae_l128_direct_ref026.yaml $R
d=$(latest $R); [ -n "$d" ] && [ -f "$d/run_info.json" ] && peak "$d"
errors $R $PER
train $c/ae_l128_direct_e30.yaml $S
d=$(latest $S); [ -n "$d" ] && [ -f "$d/run_info.json" ] && peak "$d"
errors $S $PES
pending || break
done
pending && { log "QUEUE_INCOMPLETE after $pass passes (see exit lines)"; exit 1; }
log "QUEUE_DONE"
