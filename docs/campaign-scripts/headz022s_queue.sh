#!/bin/sh
# Spec 022 amendment-short (specs/022-head-on-z/amendment-short.md; operator 2026-12-02: shorten,
# the container reboots when the session idles, so the 60-epoch V3 cannot finish). PAIRED short
# schedule, 10 epochs each, cosine horizon 10, seed 0: V3-short (pose_input z) FIRST, then V1-short
# (pose_input mu), then N(0, I) samples of both (n 1024, seed 0). No probe, no round trip (budget).
# ~2.2 h (train 2 x ~62 min incl. end-of-run eval, sample 2 x ~3 min). Keep the session alive.
# Preflight as headz022_queue.sh (data + content pin, anchor data/headz022_anchor.ok, 022 code, SMPL).
# Same per-machine lock data/smpl_queue.lock; OOM guard with boot id; watchdog exit 143 not OOM.
# Copy to data/headz022s_queue.sh; run: sh data/headz022s_queue.sh 2>&1 | tee -a data/headz022s_queue.log
# Idempotent: every step skips if done and resumes if unfinished. Re-run after any restart.
# Terminal lines: QUEUE_DONE (last line), QUEUE_INCOMPLETE, MEMORY_STOP.
# Do NOT run headz022_queue.sh meanwhile: it would resume the abandoned 60-epoch V3 run.
cd /home/user/strike-a-pose
mkdir -p data
exec 9> data/smpl_queue.lock
flock -n 9 || { echo "[$(date -u +%H:%M:%S)] another queue holds the lock; exiting"; exit 0; }
U="uv run --locked"
MEM_LIMIT_MB=12288
c=configs/smpl_proc_v3
V3=ae-l128-vae-beta0.1-pose-l0.03-headz-e10-smpl_proc_v3
S3=sample-l128-vae-beta0.1-pose-l0.03-headz-e10-smpl_proc_v3
V1=ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3
S1=sample-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3
CONTENT_SHA=d3cc3594061d300552d9050f250bbd1c3bdbe5fc113033160d42d0c4a27b88f7   # splits/smpl_proc_v3.json manifest_content_sha256
latest() { ls -d runs/$1-2026* 2>/dev/null | sort | tail -1; }
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
memstop() { log "MEMORY_STOP $*"; exit 0; }
selected() {  # $1 train run dir -> its scored checkpoint path
  ck=$($U python -c "import json;print(json.load(open('$1/metrics.json'))['selection']['checkpoint'])" 2>/dev/null)
  [ -n "$ck" ] && echo "$1/$ck"
}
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
sample() {  # $1 sample config, $2 train prefix, $3 sample run_name prefix (no reference AE: spec 022 FR-006)
  v=$(latest "$2"); [ -n "$v" ] && [ -f "$v/metrics.json" ] || { log "SAMPLE SKIPPED (no finished $2)"; return 0; }
  s=$(latest "$3"); [ -n "$s" ] && [ -f "$s/samples.json" ] && return 0
  log "sample $3"
  $U strike-a-pose-eval sample --config "$1" --checkpoint "$(selected "$v")" >> data/headz022s_queue_sample.log 2>&1 || log "SAMPLE FAILED $3"
}
# preflight (spec 022 FR-008): every check before any compute
[ -f data/generated/smpl_proc_v3/manifest.json ] && grep -q '"complete": true' data/generated/smpl_proc_v3/manifest.json && [ -f splits/smpl_proc_v3.json ] || { log "QUEUE_INCOMPLETE: smpl_proc_v3 data incomplete or split missing (finish the regeneration first)"; exit 1; }
$U python -c "import json,sys;from strike_a_pose.data import manifest_content_sha256 as h;from strike_a_pose.datagen.io import load_manifest as m;s=json.load(open('splits/smpl_proc_v3.json'))['manifest_content_sha256'];sys.exit(0 if h(m('data/generated/smpl_proc_v3'))==s=='$CONTENT_SHA' else 1)" >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: regenerated smpl_proc_v3 manifest content != split pin $CONTENT_SHA"; exit 1; }
grep -q ANCHOR_OK data/headz022_anchor.ok 2>/dev/null || { log "QUEUE_INCOMPLETE: environment anchor not passed (tasks C001: baselines must reproduce the committed numbers)"; exit 1; }
grep -q -- "--versus" scripts/generative.py && $U python -c "import sys;from strike_a_pose.train.config import load_config as f;sys.exit(0 if f('$c/ae_l128_vae_beta0.1_pose_l0.03_headz_e10.yaml').pose_input=='z' else 1)" >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: slice 022 code missing (implement B1-B2 first)"; exit 1; }
[ -f assets/smpl/SMPL_NEUTRAL.npz ] || { log "QUEUE_INCOMPLETE: SMPL model file missing"; exit 1; }
done_pair() {  # $1 train prefix, $2 sample prefix: trained (or aborted) and sampled
  d=$(latest $1); [ -z "$d" ] && return 1; [ -f "$d/aborted.json" ] && return 0
  [ -f "$d/metrics.json" ] || return 1
  s=$(latest $2); [ -n "$s" ] && [ -f "$s/samples.json" ]
}
pending() { done_pair $V3 $S3 && done_pair $V1 $S1 && return 1; return 0; }
pass=0
while [ $pass -lt 5 ]; do
pass=$((pass+1)); log "pass $pass"
train $c/ae_l128_vae_beta0.1_pose_l0.03_headz_e10.yaml $V3
d=$(latest $V3); [ -n "$d" ] && [ -f "$d/run_info.json" ] && peak "$d"
sample $c/sample_l128_vae_beta0.1_pose_l0.03_headz_e10.yaml $V3 $S3
train $c/ae_l128_vae_beta0.1_pose_l0.03_e10.yaml $V1
sample $c/sample_l128_vae_beta0.1_pose_l0.03_e10.yaml $V1 $S1
pending || break
done
pending && { log "QUEUE_INCOMPLETE after $pass passes (see FAILED/exit lines)"; exit 1; }
log "QUEUE_DONE"
