#!/bin/sh
# Spec 022 campaign queue (operator 2026-12-02: "do the next phase" = 021's pre-fixed next step
# "head on z"): on smpl_proc_v3 (regenerated from seed 0 on a fresh machine), V3 = V1 with the
# pose head on the sampled z (configs/smpl_proc_v3/ae_l128_vae_beta0.1_pose_l0.03_headz.yaml),
# probed (configs/smpl_proc_v3/probe.yaml), N(0, I) samples (n 1024, no reference AE), probe
# round trip. ~7.1 h (train 6.4 h, probe 0.6 h, sample 0.05 h, round trip 0.1 h).
# Preflight: data complete + split + manifest content hash pinned by the split (d3cc3594...),
# environment anchor passed (data/headz022_anchor.ok, tasks C001), slice 022 code present, SMPL.
# Same per-machine lock data/smpl_queue.lock as every smpl queue (exits 0 while held; re-run).
# OOM guard with boot id, watchdog SIGTERM (exit 143) not counted as OOM (vae021_queue.sh).
# Copy to data/headz022_queue.sh; watchdog: LOG=data/headz022_queue.log
# QUEUE=data/headz022_queue.sh data/watchdog.sh
# Idempotent: every step skips if done and resumes if unfinished. Re-run after any restart.
# Terminal lines: the done marker (printed once, last line), QUEUE_INCOMPLETE, MEMORY_STOP.
cd /home/user/strike-a-pose
mkdir -p data
exec 9> data/smpl_queue.lock
flock -n 9 || { echo "[$(date -u +%H:%M:%S)] another queue holds the lock; exiting"; exit 0; }
U="uv run --locked"
MEM_LIMIT_MB=12288
c=configs/smpl_proc_v3
V3=ae-l128-vae-beta0.1-pose-l0.03-headz-smpl_proc_v3
S3=sample-l128-vae-beta0.1-pose-l0.03-headz-smpl_proc_v3
CONTENT_SHA=d3cc3594061d300552d9050f250bbd1c3bdbe5fc113033160d42d0c4a27b88f7   # splits/smpl_proc_v3.json manifest_content_sha256
latest() { ls -d runs/$1-2026* 2>/dev/null | sort | tail -1; }
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
memstop() { log "MEMORY_STOP $*"; exit 0; }
selected() {  # $1 train run dir -> its scored checkpoint path
  ck=$($U python -c "import json;print(json.load(open('$1/metrics.json'))['selection']['checkpoint'])" 2>/dev/null)
  [ -n "$ck" ] && echo "$1/$ck"
}
probe_of() {  # $1 train run dir -> its probe run dir (first word of probed.txt)
  [ -f "$1/probed.txt" ] && cut -d' ' -f1 "$1/probed.txt"
}
probe_run() {  # $1 train run dir, $2 probe config
  [ -f "$1/metrics.json" ] || return 0; [ -f "$1/probed.txt" ] && return 0
  ck=$(selected "$1")
  out=$($U strike-a-pose-eval probe --config "$2" --checkpoint "$ck" 2>&1 | tee -a data/headz022_queue_probe.log | grep -o "runs/probe-[a-z0-9_.]*-[0-9TZ]*" | head -1)
  [ -n "$out" ] && { echo "$out ($ck)" > "$1/probed.txt"; log "probed $1 -> $out"; } || log "PROBE FAILED for $1"
}
peak() {  # $1 run dir with run_info.json: log its peak RSS (informational; one train run only)
  p=$($U python -c "import json;print(json.load(open('$1/run_info.json')).get('peak_rss_mb') or 0)" 2>/dev/null)
  log "peak_rss_mb $1 ${p:-?} (limit $MEM_LIMIT_MB)"
}
train() {  # $1 config, $2 run_name prefix, $3 probe config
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
  d=$(latest "$2"); [ -n "$d" ] && probe_run "$d" "$3"
}
sample() {  # $1 sample config, $2 train prefix, $3 sample run_name prefix (no reference AE: spec 022 FR-006)
  v=$(latest "$2"); [ -n "$v" ] && [ -f "$v/metrics.json" ] || { log "SAMPLE SKIPPED (no finished $2)"; return 0; }
  s=$(latest "$3"); [ -n "$s" ] && [ -f "$s/samples.json" ] && return 0
  log "sample $3"
  $U strike-a-pose-eval sample --config "$1" --checkpoint "$(selected "$v")" >> data/headz022_queue_sample.log 2>&1 || log "SAMPLE FAILED $3"
}
roundtrip() {  # $1 round-trip config, $2 sample run dir, $3 probe run dir: marker roundtripped.txt in the sample run
  [ -n "$2" ] && [ -f "$2/samples.json" ] && [ -n "$3" ] || { log "ROUND-TRIP SKIPPED $1 (sample or probe missing)"; return 0; }
  [ -f "$2/roundtripped.txt" ] && return 0
  out=$($U strike-a-pose-eval round-trip --config "$1" --sample-run "$2" --probe-run "$3" 2>&1 | tee -a data/headz022_queue_roundtrip.log | grep -o "runs/roundtrip-[a-z0-9_.-]*-[0-9]\{8\}T[0-9]\{6\}Z" | head -1)
  [ -n "$out" ] && { echo "$out ($3)" > "$2/roundtripped.txt"; log "round trip $2 -> $out"; } || log "ROUND-TRIP FAILED for $2"
}
# preflight (spec 022 FR-008): every check before any compute
[ -f data/generated/smpl_proc_v3/manifest.json ] && grep -q '"complete": true' data/generated/smpl_proc_v3/manifest.json && [ -f splits/smpl_proc_v3.json ] || { log "QUEUE_INCOMPLETE: smpl_proc_v3 data incomplete or split missing (finish the regeneration first)"; exit 1; }
$U python -c "import json,sys;from strike_a_pose.data import manifest_content_sha256 as h;from strike_a_pose.datagen.io import load_manifest as m;s=json.load(open('splits/smpl_proc_v3.json'))['manifest_content_sha256'];sys.exit(0 if h(m('data/generated/smpl_proc_v3'))==s=='$CONTENT_SHA' else 1)" >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: regenerated smpl_proc_v3 manifest content != split pin $CONTENT_SHA"; exit 1; }
grep -q ANCHOR_OK data/headz022_anchor.ok 2>/dev/null || { log "QUEUE_INCOMPLETE: environment anchor not passed (tasks C001: baselines must reproduce the committed numbers)"; exit 1; }
grep -q -- "--versus" scripts/generative.py && $U python -c "import sys;from strike_a_pose.train.config import load_config as f;sys.exit(0 if f('$c/ae_l128_vae_beta0.1_pose_l0.03_headz.yaml').pose_input=='z' else 1)" >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: slice 022 code missing (implement B1-B2 first)"; exit 1; }
[ -f assets/smpl/SMPL_NEUTRAL.npz ] || { log "QUEUE_INCOMPLETE: SMPL model file missing"; exit 1; }
pending() {  # V3 trained (or aborted) and probed; sampled; round-tripped
  d=$(latest $V3); [ -z "$d" ] && return 0; [ -f "$d/aborted.json" ] && return 1
  [ -f "$d/metrics.json" ] && [ -f "$d/probed.txt" ] || return 0
  s=$(latest $S3); [ -n "$s" ] && [ -f "$s/roundtripped.txt" ] || return 0
  return 1
}
pass=0
while [ $pass -lt 5 ]; do
pass=$((pass+1)); log "pass $pass"
train $c/ae_l128_vae_beta0.1_pose_l0.03_headz.yaml $V3 $c/probe.yaml
d=$(latest $V3); [ -n "$d" ] && [ -f "$d/run_info.json" ] && peak "$d"
sample $c/sample_l128_vae_beta0.1_pose_l0.03_headz.yaml $V3 $S3
roundtrip $c/roundtrip_l128_vae_beta0.1_pose_l0.03_headz.yaml "$(latest $S3)" "$(probe_of "$(latest $V3)")"
pending || break
done
pending && { log "QUEUE_INCOMPLETE after $pass passes (see FAILED/exit lines)"; exit 1; }
log "QUEUE_DONE"
