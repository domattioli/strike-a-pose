#!/bin/sh
# Spec 023 beta-up (specs/023-beta-up/): paired SHORT runs, 10 epochs, seed 0: arm A beta 0.3
# FIRST (train, then 1024 N(0, I) samples), then arm B beta 0.2 (or the control rerun if training
# code changed since the recorded control, spec 023 Q4). Control = recorded V1-short (022).
# ~113 min. Run as ONE tracked background task (timeout 2 h); keep the session active.
# Copy to data/beta023_queue.sh; run: sh data/beta023_queue.sh 2>&1 | tee -a data/beta023_queue.log
# Idempotent: every step skips if done and resumes if unfinished; re-run in a second tracked task
# if the first ended during arm B. Terminal lines: the final "DONE" line with the QUEUE prefix (last line), QUEUE_INCOMPLETE, MEMORY_STOP.
# No probe, no round trip, no watchdog.
cd /home/user/strike-a-pose
mkdir -p data
exec 9> data/smpl_queue.lock
flock -n 9 || { echo "[$(date -u +%H:%M:%S)] another queue holds the lock; exiting"; exit 0; }
U="uv run --locked"
MEM_LIMIT_MB=12288
c=configs/smpl_proc_v3
A=ae-l128-vae-beta0.3-pose-l0.03-e10-smpl_proc_v3
SA=sample-l128-vae-beta0.3-pose-l0.03-e10-smpl_proc_v3
CTRL_RUN=docs/results/022-head-on-z/ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T223100Z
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
  $U strike-a-pose-eval sample --config "$1" --checkpoint "$(selected "$v")" >> data/beta023_queue_sample.log 2>&1 || log "SAMPLE FAILED $3"
}
# preflight (spec 022 FR-008): every check before any compute
[ -f data/generated/smpl_proc_v3/manifest.json ] && grep -q '"complete": true' data/generated/smpl_proc_v3/manifest.json && [ -f splits/smpl_proc_v3.json ] || { log "QUEUE_INCOMPLETE: smpl_proc_v3 data incomplete or split missing (finish the regeneration first)"; exit 1; }
$U python -c "import json,sys;from strike_a_pose.data import manifest_content_sha256 as h;from strike_a_pose.datagen.io import load_manifest as m;s=json.load(open('splits/smpl_proc_v3.json'))['manifest_content_sha256'];sys.exit(0 if h(m('data/generated/smpl_proc_v3'))==s=='$CONTENT_SHA' else 1)" >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: regenerated smpl_proc_v3 manifest content != split pin $CONTENT_SHA"; exit 1; }
grep -q ANCHOR_OK data/headz022_anchor.ok 2>/dev/null || { log "QUEUE_INCOMPLETE: environment anchor not passed (tasks C001: baselines must reproduce the committed numbers)"; exit 1; }
$U python -c "import sys;from strike_a_pose.train.config import load_config as f;sys.exit(0 if (f('$c/ae_l128_vae_beta0.3_pose_l0.03_e10.yaml').beta,f('$c/ae_l128_vae_beta0.2_pose_l0.03_e10.yaml').beta)==(0.3,0.2) else 1)" >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: slice 023 configs missing or wrong (B1 first)"; exit 1; }
git diff --quiet HEAD -- src/ uv.lock pyproject.toml || { log "QUEUE_INCOMPLETE: src/ or lock files dirty (commit or stash first)"; exit 1; }
# spec 023 Q3: control record docs/results/022-head-on-z/ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T223100Z/run_info.json
CTRL_COMMIT=$($U python -c "import json;print(json.load(open('$CTRL_RUN/run_info.json'))['git']['commit'])" 2>/dev/null)
[ -n "$CTRL_COMMIT" ] || { log "QUEUE_INCOMPLETE: cannot read control commit from $CTRL_RUN/run_info.json"; exit 1; }
# spec 023 Q3/Q4: reuse the recorded control only if training code is unchanged since its commit
if git diff --quiet "$CTRL_COMMIT" HEAD -- src/ uv.lock pyproject.toml; then
  log "control reused: no diff in src/ uv.lock pyproject.toml since $CTRL_COMMIT; second arm = B (beta 0.2)"
  T2=$c/ae_l128_vae_beta0.2_pose_l0.03_e10.yaml; P2=ae-l128-vae-beta0.2-pose-l0.03-e10-smpl_proc_v3
  ST2=$c/sample_l128_vae_beta0.2_pose_l0.03_e10.yaml; SP2=sample-l128-vae-beta0.2-pose-l0.03-e10-smpl_proc_v3
else
  log "CONTROL_RERUN: training code changed since $CTRL_COMMIT; second arm = control rerun, B not run"
  git diff --stat "$CTRL_COMMIT" HEAD -- src/ uv.lock pyproject.toml
  T2=$c/ae_l128_vae_beta0.1_pose_l0.03_e10_c023.yaml; P2=ae-l128-vae-beta0.1-pose-l0.03-e10-c023-smpl_proc_v3
  ST2=$c/sample_l128_vae_beta0.1_pose_l0.03_e10_c023.yaml; SP2=sample-l128-vae-beta0.1-pose-l0.03-e10-c023-smpl_proc_v3
fi
[ -f assets/smpl/SMPL_NEUTRAL.npz ] || { log "QUEUE_INCOMPLETE: SMPL model file missing"; exit 1; }
done_pair() {  # $1 train prefix, $2 sample prefix: trained (or aborted) and sampled
  d=$(latest $1); [ -z "$d" ] && return 1; [ -f "$d/aborted.json" ] && return 0
  [ -f "$d/metrics.json" ] || return 1
  s=$(latest $2); [ -n "$s" ] && [ -f "$s/samples.json" ]
}
pending() { done_pair $A $SA && done_pair $P2 $SP2 && return 1; return 0; }
pass=0
while [ $pass -lt 2 ]; do
pass=$((pass+1)); log "pass $pass"
train $c/ae_l128_vae_beta0.3_pose_l0.03_e10.yaml $A
d=$(latest $A); [ -n "$d" ] && [ -f "$d/run_info.json" ] && peak "$d"
sample $c/sample_l128_vae_beta0.3_pose_l0.03_e10.yaml $A $SA
train "$T2" $P2
d=$(latest $P2); [ -n "$d" ] && [ -f "$d/run_info.json" ] && peak "$d"
sample "$ST2" $P2 $SP2
pending || break
done
pending && { log "QUEUE_INCOMPLETE after $pass passes (see FAILED/exit lines)"; exit 1; }
log "QUEUE_DONE"
