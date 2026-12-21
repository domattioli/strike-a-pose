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
