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
