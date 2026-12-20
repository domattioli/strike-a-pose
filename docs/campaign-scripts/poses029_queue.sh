#!/bin/sh
# Spec 029 more poses (specs/029-more-poses/): generate smpl_proc_v4 (v3's generator, 14400 poses,
# seed 0: poses 0-7999 are v3's), write the superset split (v3's val and test kept, every new pose
# to train: 12800 train poses), check that v3's samples inside v4 are byte-identical (rule C0), score
# S30's checkpoint on v4 (rule X0) and again on v3 (lead ruling 9 regression check: test 65.6568,
# train 43.8194), train arm P24 (arm D recipe, seed 0, 15 epochs = 24000 steps =
# S30's step budget, train fit scored) and run the pose-error analyses of P24 on v4 and on v3.
# About 3.7-4.3 h: three (at most four) tracked tasks.
# Run as ONE tracked background task (timeout 2 h); keep the session active; run nothing else meanwhile.
# Copy to data/poses029_queue.sh; run: sh data/poses029_queue.sh >> data/poses029_queue.log 2>&1
# Idempotent: finished steps are skipped; a generation killed part-way (manifest not complete) is
# redone with --overwrite; unfinished training resumes from checkpoint.pt; a training dir killed
# before its first checkpoint, or an analysis dir without pose_errors.json, is moved to
# runs/stale029/ and restarted fresh (not counted as OOM).
# Terminal lines: the final "DONE" line with the QUEUE prefix (last line), QUEUE_INCOMPLETE, MEMORY_STOP.
cd /home/user/strike-a-pose
mkdir -p data
exec 9> data/smpl_queue.lock
flock -n 9 || { echo "[$(date -u +%H:%M:%S)] another queue holds the lock; exiting"; exit 0; }
U="uv run --locked"
MEM_NEED_MB=10752  # spec 029 Q9: P24 peak RSS upper bound 8.7 GB (6.17 GB + 2.52 GB more train images) + 2 GB
DISK_NEED_MB=6144  # spec 029: smpl_proc_v4 about 2.5 GB, run dirs, headroom
c4=configs/smpl_proc_v4
V3=data/generated/smpl_proc_v3
V4=data/generated/smpl_proc_v4
SP3=splits/smpl_proc_v3.json
SP4=splits/smpl_proc_v4.json
C0=data/superset029.json
P=ae-l128-direct-p24-smpl_proc_v4
S=ae-l128-direct-e30-smpl_proc_v3
PES=pose-errors-e30-on-v4
PER=pose-errors-e30-regress029
PEP=pose-errors-p24
PEX=pose-errors-p24-on-v3
S_REC=docs/results/028-schedule-ambiguity/ae-l128-direct-e30-smpl_proc_v3-20261220T112428Z
TRAIN_BASE=d16a744   # training code of the 026 and 028 runs (spec 029 FR-004)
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
gen() {  # spec 029 Q2: the generator is not resumable; an incomplete dataset is regenerated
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
split4() {  # spec 029 Q3: superset split (validates the dataset first)
  [ -f $SP4 ] && return 0
  memcheck "extend-split"
  log "start extend-split"; $U strike-a-pose-data extend-split $V4 --base-split $SP3 --out $SP4 || { log "QUEUE_INCOMPLETE: extend-split failed (invalid smpl_proc_v4 or split error)"; exit 1; }
}
pin4() {  # the split pins the generated manifest content; 12800 train poses = 24000 steps in 15 epochs
  $U python -c "import json,math,sys;from strike_a_pose.data import manifest_content_sha256 as h;from strike_a_pose.datagen.io import load_manifest as m;s=json.load(open('$SP4'));n=s['counts']['train']['poses'];sys.exit(0 if h(m('$V4'))==s['manifest_content_sha256'] and s['algorithm']=='superset-v1' and n==12800 and math.ceil(n*8/64)*15==24000 else 1)" >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: $SP4 does not pin the generated smpl_proc_v4 (or is not the 12800-pose superset split)"; exit 1; }
}
c0() {  # spec 029 rule C0: v3's test and val samples byte-identical inside v4, before any training
  if [ ! -f $C0 ]; then
    memcheck "check-superset"
    log "start check-superset"; $U strike-a-pose-data check-superset --base-dir $V3 --base-split $SP3 --dir $V4 --split $SP4 --out $C0 || { log "QUEUE_INCOMPLETE: check-superset failed"; exit 1; }
  fi
  grep -q '"common_test": true' $C0 && return 0
  if [ -f data/superset029.override ]; then log "C0 NOT_COMMON; lead ruling in data/superset029.override: going on (rescored fallback)"; return 0; fi
  log "QUEUE_INCOMPLETE: C0 NOT_COMMON (v3's test or val samples differ inside v4; see $C0); the lead rules before any training"
  exit 1
}
train() {  # $1 config, $2 run_name prefix
  d=$(latest "$2")
  if [ -n "$d" ] && [ -f "$d/aborted.json" ]; then log "ABORTED $d (see aborted.json); skipping"; return 0; fi
  if [ -n "$d" ] && [ -f "$d/metrics.json" ]; then return 0; fi
  if [ -n "$d" ] && [ ! -f "$d/checkpoint.pt" ]; then
    # killed before its first checkpoint (e.g. the 2-hour task cap): nothing to resume and not an OOM
    mkdir -p runs/stale029 && mv "$d" runs/stale029/ && log "STALE $d had no checkpoint.pt; moved to runs/stale029/; starting fresh (not counted as OOM)"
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
errors() {  # $1 training run_name prefix, $2 analysis run_name, then extra pose-errors arguments (spec 029 Q6)
  t=$(latest "$1"); r=$2; shift 2
  if [ -z "$t" ] || [ ! -f "$t/metrics.json" ] || [ ! -f "$t/checkpoint.pt" ]; then log "skip $r: no finished $1 with checkpoint.pt"; return 0; fi
  e=$(latest "$r")
  if [ -n "$e" ] && [ -f "$e/pose_errors.json" ]; then return 0; fi
  if [ -n "$e" ]; then
    mkdir -p runs/stale029 && mv "$e" runs/stale029/ && log "STALE $e had no pose_errors.json; moved to runs/stale029/; starting fresh"
  fi
  memcheck "$r"
  log "start $r on $t"; $U strike-a-pose-eval pose-errors --run-dir "$t" --run-name "$r" "$@"; rc=$?
  [ "$rc" = 137 ] && memstop "$r analysis killed (exit 137)"
  [ "$rc" != 0 ] && log "pose-errors exit $rc for $r"
}
# preflight (spec 029 FR-006): every check before any compute
memcheck "the preflight"
ps -eo cmd | grep -q "[s]trike-a-pose-train" && { log "QUEUE_INCOMPLETE: a strike-a-pose-train process is already running (one owner per heavy job)"; exit 1; }
ps -eo cmd | grep -q "[s]trike-a-pose-eval" && { log "QUEUE_INCOMPLETE: a strike-a-pose-eval process is already running (one owner per heavy job)"; exit 1; }
ps -eo cmd | grep -q "[s]trike-a-pose-data" && { log "QUEUE_INCOMPLETE: a strike-a-pose-data process is already running (one owner per heavy job)"; exit 1; }
free_mb=$(df -Pm . | awk 'NR==2{print $4}')
[ "${free_mb:-0}" -ge "$DISK_NEED_MB" ] || { log "QUEUE_INCOMPLETE: ${free_mb:-?} MB disk free < $DISK_NEED_MB MB"; exit 1; }
[ -f $V3/manifest.json ] && grep -q '"complete": true' $V3/manifest.json && [ -f $SP3 ] || { log "QUEUE_INCOMPLETE: smpl_proc_v3 data incomplete or split missing (runbook step 4 first)"; exit 1; }
$U python -c "import json,sys;from strike_a_pose.data import manifest_content_sha256 as h;from strike_a_pose.datagen.io import load_manifest as m;s=json.load(open('$SP3'))['manifest_content_sha256'];sys.exit(0 if h(m('$V3'))==s=='$CONTENT_SHA' else 1)" >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: regenerated smpl_proc_v3 manifest content != split pin $CONTENT_SHA"; exit 1; }
grep -q ANCHOR_OK data/headz022_anchor.ok 2>/dev/null || { log "QUEUE_INCOMPLETE: environment anchor not passed (runbook step 5)"; exit 1; }
$U python - >/dev/null 2>&1 <<'EOF' || { log "QUEUE_INCOMPLETE: slice 029 configs missing or wrong (block B first)"; exit 1; }
import dataclasses
import sys
from strike_a_pose.datagen.config import load_config as load_gen
from strike_a_pose.train.config import load_config
g3 = load_gen("configs/smpl_proc_v3/generate.yaml")
g4 = load_gen("configs/smpl_proc_v4/generate.yaml")
ok = g4 == dataclasses.replace(g3, dataset_name="smpl_proc_v4", num_poses=14400)
s = load_config("configs/smpl_proc_v3/ae_l128_direct_e30.yaml")
p = load_config("configs/smpl_proc_v4/ae_l128_direct_p24.yaml")
ok = ok and p == dataclasses.replace(
    s, run_name="ae-l128-direct-p24-smpl_proc_v4", dataset_dir="data/generated/smpl_proc_v4",
    split_file="splits/smpl_proc_v4.json", epochs=15)
ok = ok and (s.epochs, p.epochs) == (30, 15) and p.seed == 0 and p.variational is False
ok = ok and p.pose_weight == 10000.0 and p.select_weights == "final" and p.score_train_pose is True
ok = ok and p.lr_schedule == "cosine" and p.pose_head_hidden == (256, 256) and p.early_stop is None
sys.exit(0 if ok else 1)
EOF
git diff --quiet HEAD -- src/ uv.lock pyproject.toml configs/ || { log "QUEUE_INCOMPLETE: src/, configs/ or lock files dirty (commit or stash first)"; exit 1; }
# spec 029 FR-004: training code and dependencies identical to the 026 / 028 runs
git diff --quiet $TRAIN_BASE HEAD -- src/strike_a_pose/train uv.lock pyproject.toml || { log "QUEUE_INCOMPLETE: training code or dependencies changed since $TRAIN_BASE (spec 029 FR-004)"; exit 1; }
[ -f "$S_REC/metrics.json" ] || { log "QUEUE_INCOMPLETE: reference record $S_REC missing"; exit 1; }
[ -f assets/smpl/SMPL_NEUTRAL.npz ] || { log "QUEUE_INCOMPLETE: SMPL model file missing"; exit 1; }
$U strike-a-pose-eval pose-errors --help 2>/dev/null | grep -q -- "--dataset-dir" || { log "QUEUE_INCOMPLETE: pose-errors --dataset-dir missing (block B first)"; exit 1; }
$U strike-a-pose-data extend-split --help >/dev/null 2>&1 && $U strike-a-pose-data check-superset --help >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: extend-split or check-superset subcommand missing (block B first)"; exit 1; }
done_one() { d=$(latest $1); [ -n "$d" ] && { [ -f "$d/aborted.json" ] || [ -f "$d/metrics.json" ]; }; }
done_pe() { t=$(latest $1); { [ -z "$t" ] || [ ! -f "$t/metrics.json" ] || [ ! -f "$t/checkpoint.pt" ]; } && return 0; e=$(latest $2); [ -n "$e" ] && [ -f "$e/pose_errors.json" ]; }
pending() { done_pe $S $PES || return 0; done_pe $S $PER || return 0; done_one $P || return 0; done_pe $P $PEP || return 0; done_pe $P $PEX || return 0; return 1; }
pass=0
while [ $pass -lt 2 ]; do
pass=$((pass+1)); log "pass $pass"
gen
split4
pin4
c0
errors $S $PES --dataset-dir $V4 --split-file $SP4 --splits test val
errors $S $PER
train $c4/ae_l128_direct_p24.yaml $P
d=$(latest $P); [ -n "$d" ] && [ -f "$d/run_info.json" ] && peak "$d"
errors $P $PEP
errors $P $PEX --dataset-dir $V3 --split-file $SP3 --splits test val train
pending || break
done
pending && { log "QUEUE_INCOMPLETE after $pass passes (see exit lines)"; exit 1; }
log "QUEUE_DONE"
