#!/bin/sh
# Spec 025 direct regression (specs/025-direct-regression/): arms D0, D1, D2 (plain AE, pose weight
# 10000, final weights, training seeds 0 / 1 / 2) and P (plain AE, pose weight 0.03, seed 0), each
# 10 epochs. The control (VAE, beta 0.1) is the recorded seed 0 / 1 / 2 run, reused only if training
# code is unchanged since its commit (spec 025 Q3). About 57 min per arm, about 228 min in all:
# two or three tracked tasks.
# Run as ONE tracked background task (timeout 2 h); keep the session active.
# Copy to data/direct025_queue.sh; run: sh data/direct025_queue.sh >> data/direct025_queue.log 2>&1
# Idempotent: every step skips if done and resumes if unfinished; re-run in a second tracked task
# if the first ended early. Terminal lines: the final "DONE" line with the QUEUE prefix (last line), QUEUE_INCOMPLETE, MEMORY_STOP.
# No sampling, no probe, no round trip, no watchdog.
cd /home/user/strike-a-pose
mkdir -p data
exec 9> data/smpl_queue.lock
flock -n 9 || { echo "[$(date -u +%H:%M:%S)] another queue holds the lock; exiting"; exit 0; }
U="uv run --locked"
MEM_LIMIT_MB=12288
c=configs/smpl_proc_v3
D0=ae-l128-direct-e10-seed0-smpl_proc_v3
D1=ae-l128-direct-e10-seed1-smpl_proc_v3
D2=ae-l128-direct-e10-seed2-smpl_proc_v3
PP=ae-l128-pose-l0.03-e10-smpl_proc_v3
CTRL_RUN=docs/results/022-head-on-z/ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T223100Z
CONTENT_SHA=d3cc3594061d300552d9050f250bbd1c3bdbe5fc113033160d42d0c4a27b88f7   # splits/smpl_proc_v3.json manifest_content_sha256
latest() { ls -d runs/$1-2026* 2>/dev/null | sort | tail -1; }
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
memstop() { log "MEMORY_STOP $*"; exit 0; }
peak() {  # $1 run dir with run_info.json: log its peak RSS (informational; one train run only)
  p=$($U python -c "import json;print(json.load(open('$1/run_info.json')).get('peak_rss_mb') or 0)" 2>/dev/null)
  log "peak_rss_mb $1 ${p:-?} (limit $MEM_LIMIT_MB)"
}
train() {  # $1 config, $2 run_name prefix (no probe in the short campaign)
  d=$(latest "$2")
  if [ -n "$d" ] && [ -f "$d/aborted.json" ]; then log "ABORTED $d (see aborted.json); skipping"; return 0; fi
  if [ -z "$d" ]; then log "start $2"; $U strike-a-pose-train --config "$1"; rc=$?
  elif [ ! -f "$d/metrics.json" ]; then
    # OOM guard: a second failed attempt on the same boot without metrics -> terminal stop
    bid=$(cat /proc/sys/kernel/random/boot_id)
    if [ -f "$d/resume_tried" ] && [ "$(cat "$d/resume_tried")" = "$bid" ]; then memstop "$d unfinished after a resume (likely OOM)"; fi
    echo "$bid" > "$d/resume_tried"; log "resume $d"; $U strike-a-pose-train --resume "$d"; rc=$?
  else rc=0; fi
  # watchdog SIGTERM (143) is not OOM: drop the resume marker so the next pass does not MEMORY_STOP
  if [ "$rc" = 143 ]; then d=$(latest "$2"); [ -n "$d" ] && rm -f "$d/resume_tried"; log "trainer terminated by watchdog (exit 143); not counted as OOM"; fi
  [ "$rc" = 137 ] && memstop "$2 trainer killed (exit 137)"
  [ "$rc" != 0 ] && log "train exit $rc for $2"
}
# preflight (spec 022 FR-008): every check before any compute
avail=$(awk '/^MemAvailable:/{print int($2/1024)}' /proc/meminfo)
[ "${avail:-0}" -ge "$MEM_LIMIT_MB" ] || memstop "MemAvailable ${avail:-?} MB < $MEM_LIMIT_MB MB before launch"
[ -f data/generated/smpl_proc_v3/manifest.json ] && grep -q '"complete": true' data/generated/smpl_proc_v3/manifest.json && [ -f splits/smpl_proc_v3.json ] || { log "QUEUE_INCOMPLETE: smpl_proc_v3 data incomplete or split missing (finish the regeneration first)"; exit 1; }
$U python -c "import json,sys;from strike_a_pose.data import manifest_content_sha256 as h;from strike_a_pose.datagen.io import load_manifest as m;s=json.load(open('splits/smpl_proc_v3.json'))['manifest_content_sha256'];sys.exit(0 if h(m('data/generated/smpl_proc_v3'))==s=='$CONTENT_SHA' else 1)" >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: regenerated smpl_proc_v3 manifest content != split pin $CONTENT_SHA"; exit 1; }
grep -q ANCHOR_OK data/headz022_anchor.ok 2>/dev/null || { log "QUEUE_INCOMPLETE: environment anchor not passed (tasks C001: baselines must reproduce the committed numbers)"; exit 1; }
$U python -c "import sys;from strike_a_pose.train.config import load_config as f;d=[f('$c/ae_l128_direct_e10_seed%d.yaml'%s) for s in (0,1,2)];p=f('$c/ae_l128_pose_l0.03_e10.yaml');ok=(d[0].seed,d[1].seed,d[2].seed)==(0,1,2) and all(a.variational is False and a.pose_weight==10000.0 and a.select_weights=='final' for a in d) and p.variational is False and p.pose_weight==0.03 and p.select_weights=='best_val';sys.exit(0 if ok else 1)" >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: slice 025 configs missing or wrong (B1 first)"; exit 1; }
git diff --quiet HEAD -- src/ uv.lock pyproject.toml || { log "QUEUE_INCOMPLETE: src/ or lock files dirty (commit or stash first)"; exit 1; }
# spec 025 Q3: recorded control (seed 0 record; seeds 1 / 2 are 024 runs at the same code)
CTRL_COMMIT=$($U python -c "import json;print(json.load(open('$CTRL_RUN/run_info.json'))['git']['commit'])" 2>/dev/null)
[ -n "$CTRL_COMMIT" ] || { log "QUEUE_INCOMPLETE: cannot read control commit from $CTRL_RUN/run_info.json"; exit 1; }
if git diff --quiet "$CTRL_COMMIT" HEAD -- src/ uv.lock pyproject.toml; then
  log "control reused: no diff in src/ uv.lock pyproject.toml since $CTRL_COMMIT"
else
  log "QUEUE_INCOMPLETE: training code changed since $CTRL_COMMIT; recorded control not reusable (spec 025 Q3)"
  git diff --stat "$CTRL_COMMIT" HEAD -- src/ uv.lock pyproject.toml; exit 1
fi
[ -f assets/smpl/SMPL_NEUTRAL.npz ] || { log "QUEUE_INCOMPLETE: SMPL model file missing"; exit 1; }
done_one() { d=$(latest $1); [ -n "$d" ] && { [ -f "$d/aborted.json" ] || [ -f "$d/metrics.json" ]; }; }
pending() { for p in $D0 $D1 $D2 $PP; do done_one $p || return 0; done; return 1; }
pass=0
while [ $pass -lt 2 ]; do
pass=$((pass+1)); log "pass $pass"
train $c/ae_l128_direct_e10_seed0.yaml $D0
d=$(latest $D0); [ -n "$d" ] && [ -f "$d/run_info.json" ] && peak "$d"
train $c/ae_l128_direct_e10_seed1.yaml $D1
d=$(latest $D1); [ -n "$d" ] && [ -f "$d/run_info.json" ] && peak "$d"
train $c/ae_l128_direct_e10_seed2.yaml $D2
d=$(latest $D2); [ -n "$d" ] && [ -f "$d/run_info.json" ] && peak "$d"
train $c/ae_l128_pose_l0.03_e10.yaml $PP
d=$(latest $PP); [ -n "$d" ] && [ -f "$d/run_info.json" ] && peak "$d"
pending || break
done
pending && { log "QUEUE_INCOMPLETE after $pass passes (see exit lines)"; exit 1; }
log "QUEUE_DONE"
