#!/bin/sh
# Spec 034 beta 0.2 on v5 (specs/034-beta-up-v5/). Order: C0 (the pixels of smpl_proc_v3 and smpl_proc_v5 are the
# recorded ones); H0 (the sampler reproduces the recorded 10-epoch control, 211/1024), tied to this boot and CPU and
# repeated whenever either changes, always before prior samples are drawn; K0 (4 x 1024 fresh prior samples of K48v5
# at sampling seeds 1 to 4, first because its best.pt lives only in runs/); arm K48b2 = K48v5's config with beta 0.2
# (15 epochs = 48000 steps, seed 0, disk loader); then the same 4 x 1024 fresh samples of K48b2, its seed-0 samples,
# probe and round trip, all on smpl_proc_v3 (smpl_proc_v5's train split is never loaded by an eval step).
# About 8 h: four or five (at most six) tracked tasks.
# Run as ONE tracked background task (timeout 2 h); keep the session active; run nothing else meanwhile.
# Copy to data/beta034_queue.sh; run: sh data/beta034_queue.sh >> data/beta034_queue.log 2>&1
# Idempotent: finished steps are skipped; a generation killed part-way (manifest not complete) is redone with
# --overwrite; unfinished training resumes from checkpoint.pt (saved every epoch; the train images are repacked
# each session); a training dir killed before its first checkpoint, or an evaluation dir without its result
# file, is moved to runs/stale034/ and restarted fresh (not counted as OOM). The probe cannot resume: it starts
# only in the first PROBE_LATEST_S seconds of a task.
# data/beta034_steps.tsv records, per step start and end: time, boot id, CPU model, kernel, step, detail.
# Terminal lines: the final "DONE" line with the QUEUE prefix (last line), QUEUE_INCOMPLETE, MEMORY_STOP.
cd /home/user/strike-a-pose
mkdir -p data
exec 9> data/smpl_queue.lock
flock -n 9 || { echo "[$(date -u +%H:%M:%S)] another queue holds the lock; exiting"; exit 0; }
T0=$(date +%s)
U="uv run --locked"
MEM_NEED_MB=9728     # as 030 to 033 (K48v5 peak 6618.3 MB, sample 5331.2 MB)
DISK_NEED_MB=17408   # the 9600 MiB train-image pack + a regenerated smpl_proc_v5 (4.7 GB) + headroom
PROBE_LATEST_S=3600  # 033: probe 2403 s + round trip 728 s = 3131 s, with 15 % on top, inside the 7200 s task
BOOT=$(cat /proc/sys/kernel/random/boot_id)
CPU=$(awk -F': ' '/^model name/{print $2; exit}' /proc/cpuinfo)
KERNEL=$(uname -r)
LAUNCH="$BOOT-$$"    # resume guard per queue launch (as spec 030 decision 5)
SEEDS="1 2 3 4"      # spec 034 rule S: sampling seeds of the fresh draws; never 0 (K48v5's 341 was seen at seed 0)
STEPS=data/beta034_steps.tsv
H0OK=data/beta034_h0.tsv
c3=configs/smpl_proc_v3
c5=configs/smpl_proc_v5
V3=data/generated/smpl_proc_v3
V5=data/generated/smpl_proc_v5
SP3=splits/smpl_proc_v3.json
SP5=splits/smpl_proc_v5.json
PIX3=df56a6425851fae85ce593d54fd053521dcf746d884fcd30037d6eabd8e2d59e   # V1's dataset.checksums_sha256 (the pixels)
PIX5=79b3433aa32f28cd4e1d2d91631bae69499b435f74d9448a049040f7b3851eb0   # K48v5's dataset.checksums_sha256
N=ae-l128-vae-beta0.2-pose-l0.03-k48b2-smpl_proc_v5
K=ae-l128-vae-beta0.1-pose-l0.03-k48v5-smpl_proc_v5
S=ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3
FN=sample-k48b2-fresh034
FK=sample-k48v5-fresh034
SN=sample-k48b2-on-v3
SR=sample-v1short-repro034
PN=probe-k48b2-on-v3
RN=roundtrip-k48b2-on-v3
K_REC=docs/results/033-kept-model-v5/sample-k48v5-on-v3-20261222T044056Z
S_REC=docs/results/022-head-on-z/sample-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T232503Z
TRAIN_BASE=5020624   # training code of the 031 disk loader (guard base since 031)
latest() { ls -d runs/$1-202[0-9]* 2>/dev/null | sort | tail -1; }
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
mark() { printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$BOOT" "$CPU" "$KERNEL" "$1" "$2" >> $STEPS; }  # $1 step, $2 detail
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
stale() {  # $1 run dir, $2 the file it lacks: keep it out of the way and start fresh
  mkdir -p runs/stale034 && mv "$1" runs/stale034/ && log "STALE $1 had no $2; moved to runs/stale034/; starting fresh (not counted as OOM)"
}
selected() {  # $1 finished train run dir -> its scored checkpoint path
  ck=$($U python -c "import json;print(json.load(open('$1/metrics.json'))['selection']['checkpoint'])" 2>/dev/null)
  [ -n "$ck" ] && [ -f "$1/$ck" ] && echo "$1/$ck"
}
gen() {  # $1 generator config, $2 dataset dir: not resumable; a missing or incomplete dataset is regenerated
  if [ -f $2/manifest.json ] && grep -q '"complete": true' $2/manifest.json; then return 0; fi
  memcheck "generation of $2"
  ow=""
  if [ -e $2 ]; then ow="--overwrite"; log "STALE $2 incomplete (generation killed part-way); regenerating with --overwrite"; fi
  log "start generation $2"; $U strike-a-pose-data generate --config $1 --seed 0 $ow; rc=$?
  [ "$rc" = 137 ] && memstop "generation of $2 killed (exit 137)"
  [ "$rc" != 0 ] && { log "QUEUE_INCOMPLETE: generation of $2 exit $rc"; exit 1; }
  return 0
}
c0() {  # spec 034 rule C0; $1 dataset dir, $2 committed split, $3 recorded checksums.json SHA-256, $4 train poses
  $U python -c "import json,sys;from strike_a_pose.data import manifest_content_sha256 as h;from strike_a_pose.datagen.io import load_manifest as m;s=json.load(open('$2'));sys.exit(0 if h(m('$1'))==s['manifest_content_sha256'] and s['counts']['train']['poses']==$4 else 1)" >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: C0: $2 does not pin the generated $1 (or has not $4 train poses)"; exit 1; }
  [ "$(sha256sum $1/checksums.json | cut -d' ' -f1)" = "$3" ] || { log "QUEUE_INCOMPLETE: C0 PIXELS_DIFFER ($1/checksums.json is not the recorded $3); the lead rules"; exit 1; }
}
h0() {  # spec 034 rule H0: V1-short's recorded prior samples, counts and area band exact, once per boot and CPU
  key="$BOOT|$CPU|$KERNEL"
  if [ -f $H0OK ] && cut -f1 $H0OK | grep -qxF "$key"; then return 0; fi
  t=$(latest $S)
  if [ -z "$t" ] || [ ! -f "$t/best.pt" ]; then log "H0 not checked: no V1-short best.pt in runs/"; return 0; fi
  old=$(latest $SR)
  memcheck "$SR"
  log "start $SR (boot $BOOT, $CPU)"; mark "$SR" start
  $U strike-a-pose-eval sample --config $c3/sample_repro034.yaml --checkpoint "$t/best.pt"; rc=$?
  mark "$SR" "end rc=$rc"
  [ "$rc" = 137 ] && memstop "$SR killed (exit 137)"
  e=$(latest $SR)
  [ "$rc" != 0 ] && { log "QUEUE_INCOMPLETE: $SR exit $rc (a crash, not a rule result; read the traceback)"; exit 1; }
  # an older run must never answer for this boot
  [ -n "$e" ] && [ "$e" != "$old" ] || { log "QUEUE_INCOMPLETE: $SR left no new run dir"; exit 1; }
  if $U python - "$e/samples.json" "$S_REC/samples.json" >/dev/null 2>&1 <<'EOF'
import json
import sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
keys = ("n", "fail_empty", "fail_area", "fail_components")
same = all(a["sets"][s][k] == b["sets"][s][k] for s in ("vae_prior", "vae_recon_val") for k in keys)
ok = same and a["criteria"] == b["criteria"] and a["checkpoint"]["sha256"] == b["checkpoint"]["sha256"]
sys.exit(0 if ok else 1)
EOF
  then printf '%s\t%s\n' "$key" "$e" >> $H0OK; log "H0 REPRODUCED ($e, boot $BOOT, $CPU)"; return 0; fi
  if grep -qsF "$BOOT" data/repro034.override; then  # the ruling names the boot it is for
    log "H0 NOT_REPRODUCED ($e); lead ruling in data/repro034.override: going on (provisional)"
    printf '%s\t%s\n' "$key" "$e NOT_REPRODUCED" >> $H0OK
    return 0
  fi
  log "QUEUE_INCOMPLETE: H0 NOT_REPRODUCED ($e against $S_REC, boot $BOOT, $CPU); the lead rules before any prior sample"
  exit 1
}
train() {  # $1 config, $2 run_name prefix
  d=$(latest "$2")
  if [ -n "$d" ] && [ -f "$d/aborted.json" ]; then log "ABORTED $d (see aborted.json); skipping"; return 0; fi
  if [ -n "$d" ] && [ -f "$d/metrics.json" ]; then return 0; fi
  if [ -n "$d" ] && [ ! -f "$d/checkpoint.pt" ]; then stale "$d" checkpoint.pt; d=""; fi
  memcheck "$2"
  if [ -z "$d" ]; then log "start $2"; mark "$2" "start new"; $U strike-a-pose-train --config "$1"; rc=$?
  else
    # OOM guard: a second failed resume of the same run in the same queue launch -> terminal stop (per launch, as spec 030).
    if [ -f "$d/resume_tried" ] && [ "$(cat "$d/resume_tried")" = "$LAUNCH" ]; then memstop "$d unfinished after a resume (likely OOM)"; fi
    echo "$LAUNCH" > "$d/resume_tried"; log "resume $d"; mark "$2" "start resume"; $U strike-a-pose-train --resume "$d"; rc=$?
  fi
  mark "$2" "end rc=$rc"
  [ "$rc" = 137 ] && memstop "$2 trainer killed (exit 137)"
  [ "$rc" != 0 ] && log "train exit $rc for $2"
  d=$(latest "$2"); [ -n "$d" ] && [ -f "$d/metrics.json" ] && peak "$d"
}
finished() {  # $1 run_name prefix, $2 result file: done, else a dir without the file is moved away
  e=$(latest "$1")
  [ -n "$e" ] && [ -f "$e/$2" ] && return 0
  [ -n "$e" ] && stale "$e" "$2"
  return 1
}
seedrun() {  # $1 run_name prefix, $2 sampling seed -> the finished sample run with that seed (run_info.json is written last)
  for e in runs/$1-202[0-9]*; do
    [ -f "$e/samples.json" ] && [ -f "$e/run_info.json" ] && grep -qE "^  \"seed\": $2,?\$" "$e/run_info.json" && { echo "$e"; return 0; }
  done
  return 1
}
allseeds() { for s in $SEEDS; do seedrun "$1" "$s" >/dev/null || return 1; done; }
fresh() {  # spec 034 rule S: $1 run_name prefix, $2 config, $3 checkpoint; one run per sampling seed, H0 of this boot first
  allseeds "$1" && return 0
  h0
  for s in $SEEDS; do
    seedrun "$1" "$s" >/dev/null && continue
    memcheck "$1 seed $s"
    log "start $1 seed $s on $3"; mark "$1" "start seed=$s"
    $U strike-a-pose-eval sample --config $2 --checkpoint "$3" --seed "$s"; rc=$?
    mark "$1" "end seed=$s rc=$rc"
    [ "$rc" = 137 ] && memstop "$1 seed $s killed (exit 137)"
    [ "$rc" != 0 ] && { log "sample exit $rc ($1 seed $s)"; return 1; }
  done
  return 0
}
k0() {  # spec 034 step K0: fresh samples of the comparison model, before any training
  allseeds $FK && return 0
  k=$(latest $K); ck=""
  [ -n "$k" ] && [ -f "$k/metrics.json" ] && ck=$(selected "$k")
  want=$($U python -c "import json;print(json.load(open('$K_REC/samples.json'))['checkpoint']['sha256'])" 2>/dev/null)
  if [ -z "$ck" ] || [ -z "$want" ] || [ "$(sha256sum "$ck" | cut -d' ' -f1)" != "$want" ]; then
    if [ -f data/nofresh034.override ]; then log "K0 not drawn: K48v5's recorded best.pt is not in runs/; lead ruling in data/nofresh034.override: going on"; return 0; fi
    log "QUEUE_INCOMPLETE: K0: K48v5's recorded best.pt is not in runs/ (missing or another file); the lead rules before any training"
    exit 1
  fi
  fresh $FK $c3/sample_k48v5_fresh034.yaml "$ck" || { log "QUEUE_INCOMPLETE: K0 failed (see the sample exit line); no training before it is done"; exit 1; }
  log "K0 done: K48v5 sampled at seeds $SEEDS"
}
evaluate() {  # K48b2's scored weights: fresh samples (rule S), seed-0 samples, probe, round trip; all on smpl_proc_v3
  n=$(latest $N)
  if [ -z "$n" ] || [ ! -f "$n/metrics.json" ]; then log "skip evaluation: no finished $N"; return 0; fi
  ck=$(selected "$n")
  [ -n "$ck" ] || { log "QUEUE_INCOMPLETE: scored weights of $n missing"; exit 1; }
  fresh $FN $c3/sample_k48b2_fresh034.yaml "$ck" || return 0
  if ! finished $SN run_info.json; then
    h0
    memcheck "$SN"
    log "start $SN on $ck"; mark "$SN" start; $U strike-a-pose-eval sample --config $c3/sample_k48b2.yaml --checkpoint "$ck"; rc=$?
    mark "$SN" "end rc=$rc"
    [ "$rc" = 137 ] && memstop "$SN killed (exit 137)"
    [ "$rc" != 0 ] && { log "sample exit $rc"; return 0; }
  fi
  if ! finished $PN metrics.json; then
    used=$(($(date +%s) - T0))
    [ "$used" -gt "$PROBE_LATEST_S" ] && { log "QUEUE_INCOMPLETE: $used s used, too late to start the probe in this task; start the next task (expected, not a failure)"; exit 1; }
    memcheck "$PN"
    log "start $PN on $ck"; mark "$PN" start; $U strike-a-pose-eval probe --config $c3/probe_k48b2.yaml --checkpoint "$ck"; rc=$?
    mark "$PN" "end rc=$rc"
    [ "$rc" = 137 ] && memstop "$PN killed (exit 137)"
    [ "$rc" != 0 ] && { log "probe exit $rc"; return 0; }
  fi
  if ! finished $RN samples.json; then
    memcheck "$RN"
    log "start $RN"; mark "$RN" start; $U strike-a-pose-eval round-trip --config $c3/roundtrip_k48b2.yaml --sample-run "$(latest $SN)" --probe-run "$(latest $PN)"; rc=$?
    mark "$RN" "end rc=$rc"
    [ "$rc" = 137 ] && memstop "$RN killed (exit 137)"
    [ "$rc" != 0 ] && log "round-trip exit $rc"
  fi
  return 0
}
# preflight (spec 034 FR-002): every check before any compute
memcheck "the preflight"
for n in train eval data; do
  ps -eo cmd | grep -q "[s]trike-a-pose-$n" && { log "QUEUE_INCOMPLETE: a strike-a-pose-$n process is already running (one owner per heavy job)"; exit 1; }
done
free_mb=$(df -Pm . | awk 'NR==2{print $4}')
[ "${free_mb:-0}" -ge "$DISK_NEED_MB" ] || { log "QUEUE_INCOMPLETE: ${free_mb:-?} MB disk free < $DISK_NEED_MB MB"; exit 1; }
git ls-files --error-unmatch $SP3 $SP5 >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: $SP3 or $SP5 is not committed"; exit 1; }
grep -q ANCHOR_OK data/headz022_anchor.ok 2>/dev/null || { log "QUEUE_INCOMPLETE: environment anchor not passed (runbook step 5)"; exit 1; }
$U python - >/dev/null 2>&1 <<'EOF' || { log "QUEUE_INCOMPLETE: slice 034 configs missing or wrong (block B first)"; exit 1; }
import dataclasses
import sys
from strike_a_pose.eval import probe_config, roundtrip_config, sample_config
from strike_a_pose.train.config import load_config
c3, c5 = "configs/smpl_proc_v3/", "configs/smpl_proc_v5/"
k = load_config(c5 + "ae_l128_vae_beta0.1_pose_l0.03_k48v5.yaml")
n = load_config(c5 + "ae_l128_vae_beta0.2_pose_l0.03_k48b2.yaml")
ok = n == dataclasses.replace(k, run_name="ae-l128-vae-beta0.2-pose-l0.03-k48b2-smpl_proc_v5", beta=0.2)
ok = ok and (k.beta, k.epochs, k.seed, k.train_images, k.select_weights) == (0.1, 15, 0, "disk", "best_val")
s = sample_config.load_config(c3 + "sample_k48v5.yaml")
drop = dict(run_name="x", checkpoint="x")
for f, seed in (("sample_k48b2", 0), ("sample_repro034", 0), ("sample_k48v5_fresh034", 1), ("sample_k48b2_fresh034", 1)):
    ok = ok and dataclasses.replace(sample_config.load_config(c3 + f + ".yaml"), **drop) == dataclasses.replace(s, seed=seed, **drop)
p, q = (probe_config.load_config(c3 + f) for f in ("probe_k48v5.yaml", "probe_k48b2.yaml"))
ok = ok and dataclasses.replace(p, **drop) == dataclasses.replace(q, **drop)
r, t = (roundtrip_config.load_config(c3 + f) for f in ("roundtrip_k48v5.yaml", "roundtrip_k48b2.yaml"))
drop = dict(run_name="x", sample_run="x", probe_run="x")
ok = ok and dataclasses.replace(r, **drop) == dataclasses.replace(t, **drop)
sys.exit(0 if ok else 1)
EOF
git diff --quiet HEAD -- src/ uv.lock pyproject.toml configs/ splits/ || { log "QUEUE_INCOMPLETE: src/, configs/, splits/ or lock files dirty (commit or stash first)"; exit 1; }
# spec 034 FR-003: training code and dependencies identical to the 031 disk loader (guard base 5020624)
git diff --quiet $TRAIN_BASE HEAD -- src/strike_a_pose/train uv.lock pyproject.toml || { log "QUEUE_INCOMPLETE: training code or dependencies changed since $TRAIN_BASE (spec 034 FR-003)"; exit 1; }
[ -f "$K_REC/samples.json" ] && [ -f "$S_REC/samples.json" ] || { log "QUEUE_INCOMPLETE: reference record $K_REC or $S_REC missing"; exit 1; }
[ -f assets/smpl/SMPL_NEUTRAL.npz ] || { log "QUEUE_INCOMPLETE: SMPL model file missing"; exit 1; }
has() { e=$(latest $1); [ -n "$e" ] && [ -f "$e/$2" ]; }
pending() {
  d=$(latest $N); [ -n "$d" ] && [ -f "$d/aborted.json" ] && return 1
  allseeds $FK || [ -f data/nofresh034.override ] || return 0
  has $N metrics.json && allseeds $FN && has $SN run_info.json && has $PN metrics.json && has $RN samples.json && return 1
  return 0
}
mark queue "launch $$ commit $(git rev-parse --short HEAD)"
log "boot $BOOT, $CPU, $KERNEL"
pass=0
while [ $pass -lt 2 ]; do
pass=$((pass+1)); log "pass $pass"
gen $c3/generate.yaml $V3
c0 $V3 $SP3 $PIX3 6400
k0
gen $c5/generate.yaml $V5
c0 $V5 $SP5 $PIX5 25600
train $c5/ae_l128_vae_beta0.2_pose_l0.03_k48b2.yaml $N
evaluate
pending || break
done
pending && { log "QUEUE_INCOMPLETE after $pass passes (see exit lines)"; exit 1; }
log "QUEUE_DONE"
