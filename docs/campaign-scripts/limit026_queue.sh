#!/bin/sh
# Spec 026 pose limit (specs/026-pose-limit/): four arm-D runs (plain AE, pose weight 10000, final
# weights, seed 0, 8000 optimizer steps each, train fit scored): R (rerun of 025 D seed 0 under the
# 026 code), Q50 (50 % of the train poses, 20 epochs), H (pose head 1024 x 3), Q25 (25 %, 40 epochs).
# About 236-272 min in all: three (at most four) tracked tasks.
# Run as ONE tracked background task (timeout 2 h); keep the session active.
# Copy to data/limit026_queue.sh; run: sh data/limit026_queue.sh >> data/limit026_queue.log 2>&1
# Idempotent: finished arms are skipped, unfinished ones resume from checkpoint.pt; a run dir killed
# before its first checkpoint is moved to runs/stale026/ and restarted fresh (spec 026 FR-005).
# Terminal lines: the final "DONE" line with the QUEUE prefix (last line), QUEUE_INCOMPLETE, MEMORY_STOP.
# No sampling, no probe, no round trip, no watchdog.
cd /home/user/strike-a-pose
mkdir -p data
exec 9> data/smpl_queue.lock
flock -n 9 || { echo "[$(date -u +%H:%M:%S)] another queue holds the lock; exiting"; exit 0; }
U="uv run --locked"
MEM_NEED_MB=8192   # spec 026 Q6: peak RSS of an arm ~6.1 GB + 2 GB headroom (15 GB machine, shared)
c=configs/smpl_proc_v3
R=ae-l128-direct-ref026-smpl_proc_v3
Q50=ae-l128-direct-poses50-smpl_proc_v3
H=ae-l128-direct-head1024x3-smpl_proc_v3
Q25=ae-l128-direct-poses25-smpl_proc_v3
REF_RUN=docs/results/025-direct-regression/ae-l128-direct-e10-seed0-smpl_proc_v3-20261219T231459Z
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
    # spec 026 FR-005 (025 defect): killed before its first checkpoint (e.g. the 2-hour task cap):
    # nothing to resume and not an OOM, so move it aside and start fresh
    mkdir -p runs/stale026 && mv "$d" runs/stale026/ && log "STALE $d had no checkpoint.pt; moved to runs/stale026/; starting fresh (not counted as OOM)"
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
# preflight (spec 026 FR-005): every check before any compute
memcheck "the preflight"
ps -eo cmd | grep -q "[s]trike-a-pose-train" && { log "QUEUE_INCOMPLETE: a strike-a-pose-train process is already running (one owner per heavy job)"; exit 1; }
[ -f data/generated/smpl_proc_v3/manifest.json ] && grep -q '"complete": true' data/generated/smpl_proc_v3/manifest.json && [ -f splits/smpl_proc_v3.json ] || { log "QUEUE_INCOMPLETE: smpl_proc_v3 data incomplete or split missing (finish the regeneration first)"; exit 1; }
$U python -c "import json,sys;from strike_a_pose.data import manifest_content_sha256 as h;from strike_a_pose.datagen.io import load_manifest as m;s=json.load(open('splits/smpl_proc_v3.json'))['manifest_content_sha256'];sys.exit(0 if h(m('data/generated/smpl_proc_v3'))==s=='$CONTENT_SHA' else 1)" >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: regenerated smpl_proc_v3 manifest content != split pin $CONTENT_SHA"; exit 1; }
grep -q ANCHOR_OK data/headz022_anchor.ok 2>/dev/null || { log "QUEUE_INCOMPLETE: environment anchor not passed (runbook step 5)"; exit 1; }
$U python - >/dev/null 2>&1 <<'EOF' || { log "QUEUE_INCOMPLETE: slice 026 configs missing or wrong (block B first)"; exit 1; }
import sys
from strike_a_pose.train.config import load_config
want = {"ref026": (10, 1.0, (256, 256)), "poses50": (20, 0.5, (256, 256)),
        "head1024x3": (10, 1.0, (1024, 1024, 1024)), "poses25": (40, 0.25, (256, 256))}
ok = True
for k, w in want.items():
    a = load_config(f"configs/smpl_proc_v3/ae_l128_direct_{k}.yaml")
    ok = ok and (a.epochs, a.train_pose_fraction, a.pose_head_hidden) == w
    ok = ok and a.seed == 0 and a.variational is False and a.pose_weight == 10000.0
    ok = ok and a.select_weights == "final" and a.score_train_pose is True
sys.exit(0 if ok else 1)
EOF
git diff --quiet HEAD -- src/ uv.lock pyproject.toml || { log "QUEUE_INCOMPLETE: src/ or lock files dirty (commit or stash first)"; exit 1; }
# spec 026 Q4: dependencies unchanged since the recorded runs; training code changed (rule R0 checks it)
git diff --quiet c5d962c HEAD -- uv.lock pyproject.toml || { log "QUEUE_INCOMPLETE: uv.lock or pyproject.toml changed since c5d962c (spec 026 Q4)"; exit 1; }
log "training code changed since c5d962c (slice 026 keys; arm R checks reproduction):"
git diff --stat c5d962c HEAD -- src/
[ -f "$REF_RUN/metrics.json" ] || { log "QUEUE_INCOMPLETE: reference record $REF_RUN missing"; exit 1; }
[ -f assets/smpl/SMPL_NEUTRAL.npz ] || { log "QUEUE_INCOMPLETE: SMPL model file missing"; exit 1; }
done_one() { d=$(latest $1); [ -n "$d" ] && { [ -f "$d/aborted.json" ] || [ -f "$d/metrics.json" ]; }; }
pending() { for p in $R $Q50 $H $Q25; do done_one $p || return 0; done; return 1; }
pass=0
while [ $pass -lt 2 ]; do
pass=$((pass+1)); log "pass $pass"
train $c/ae_l128_direct_ref026.yaml $R
d=$(latest $R); [ -n "$d" ] && [ -f "$d/run_info.json" ] && peak "$d"
train $c/ae_l128_direct_poses50.yaml $Q50
d=$(latest $Q50); [ -n "$d" ] && [ -f "$d/run_info.json" ] && peak "$d"
train $c/ae_l128_direct_head1024x3.yaml $H
d=$(latest $H); [ -n "$d" ] && [ -f "$d/run_info.json" ] && peak "$d"
train $c/ae_l128_direct_poses25.yaml $Q25
d=$(latest $Q25); [ -n "$d" ] && [ -f "$d/run_info.json" ] && peak "$d"
pending || break
done
pending && { log "QUEUE_INCOMPLETE after $pass passes (see exit lines)"; exit 1; }
log "QUEUE_DONE"
