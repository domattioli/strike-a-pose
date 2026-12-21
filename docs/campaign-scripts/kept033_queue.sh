#!/bin/sh
# Spec 033 kept model on v5 (specs/033-kept-model-v5/). Checks first: C0 (the pixels of smpl_proc_v3 and
# smpl_proc_v5 are the recorded ones), H0 (the sampler reproduces the recorded 10-epoch control, 211/1024) and
# B0 (V1's recipe, with train_images: disk, for epoch 1 only, against row 1 of V1's recorded history). Then
# arm K48v5: V1's recipe (128-d VAE, beta 0.1, pose head 0.03 on mu, seed 0) on smpl_proc_v5 (25600 train
# poses, disk loader), 15 epochs = 48000 steps = V1's step budget; then its prior samples, probe and round
# trip, all on smpl_proc_v3 (V1's reference images; smpl_proc_v5's train split is never loaded by an eval step).
# About 6.5 h: four (at most six) tracked tasks.
# Run as ONE tracked background task (timeout 2 h); keep the session active; run nothing else meanwhile.
# Copy to data/kept033_queue.sh; run: sh data/kept033_queue.sh >> data/kept033_queue.log 2>&1
# Idempotent: finished steps are skipped; a generation killed part-way (manifest not complete) is redone with
# --overwrite; unfinished training resumes from checkpoint.pt (saved every epoch; the train images are repacked
# each session); a training dir killed before its first checkpoint, or an evaluation dir without its result
# file, is moved to runs/stale033/ and restarted fresh (not counted as OOM). The probe cannot resume: it starts
# only in the first PROBE_LATEST_S seconds of a task.
# Terminal lines: the final "DONE" line with the QUEUE prefix (last line), QUEUE_INCOMPLETE, MEMORY_STOP.
cd /home/user/strike-a-pose
mkdir -p data
exec 9> data/smpl_queue.lock
flock -n 9 || { echo "[$(date -u +%H:%M:%S)] another queue holds the lock; exiting"; exit 0; }
T0=$(date +%s)
U="uv run --locked"
MEM_NEED_MB=9728     # spec 033 Q6: as 030 to 032 (P48v5 peak 6192.0 MB, V1 6222.8 MB, sample 5538.3 MB)
DISK_NEED_MB=17408   # spec 033 Q6: the 9600 MiB train-image pack + a regenerated smpl_proc_v5 (4.7 GB) + headroom
PROBE_LATEST_S=3900  # spec 033 Q7: slowest recorded v3 probe 2791 s + round trip 378 s inside the 7200 s task
LAUNCH="$(cat /proc/sys/kernel/random/boot_id)-$$"  # resume guard per queue launch (as spec 030 decision 5)
c3=configs/smpl_proc_v3
c5=configs/smpl_proc_v5
V3=data/generated/smpl_proc_v3
V5=data/generated/smpl_proc_v5
SP3=splits/smpl_proc_v3.json
SP5=splits/smpl_proc_v5.json
PIX3=df56a6425851fae85ce593d54fd053521dcf746d884fcd30037d6eabd8e2d59e   # V1's dataset.checksums_sha256 (the pixels)
PIX5=79b3433aa32f28cd4e1d2d91631bae69499b435f74d9448a049040f7b3851eb0   # P48v5's dataset.checksums_sha256
K=ae-l128-vae-beta0.1-pose-l0.03-k48v5-smpl_proc_v5
B=ae-l128-vae-beta0.1-pose-l0.03-v1disk1-smpl_proc_v3
S=ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3
SK=sample-k48v5-on-v3
SR=sample-v1short-repro033
PK=probe-k48v5-on-v3
RK=roundtrip-k48v5-on-v3
V1_REC=docs/results/021-generative-pose-vae/ae-l128-vae-beta0.1-pose-l0.03-smpl_proc_v3-20261103T023050Z
S_REC=docs/results/022-head-on-z/sample-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T232503Z
TRAIN_BASE=5020624   # spec 033 FR-003: training code of the 031 disk loader (guard base since 031)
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
stale() {  # $1 run dir, $2 the file it lacks: keep it out of the way and start fresh
  mkdir -p runs/stale033 && mv "$1" runs/stale033/ && log "STALE $1 had no $2; moved to runs/stale033/; starting fresh (not counted as OOM)"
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
c0() {  # spec 033 rule C0; $1 dataset dir, $2 committed split, $3 recorded checksums.json SHA-256, $4 train poses
  $U python -c "import json,sys;from strike_a_pose.data import manifest_content_sha256 as h;from strike_a_pose.datagen.io import load_manifest as m;s=json.load(open('$2'));sys.exit(0 if h(m('$1'))==s['manifest_content_sha256'] and s['counts']['train']['poses']==$4 else 1)" >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: C0: $2 does not pin the generated $1 (or has not $4 train poses)"; exit 1; }
  [ "$(sha256sum $1/checksums.json | cut -d' ' -f1)" = "$3" ] || { log "QUEUE_INCOMPLETE: C0 PIXELS_DIFFER ($1/checksums.json is not the recorded $3); the lead rules"; exit 1; }
}
h0() {  # spec 033 rule H0: V1-short's recorded prior samples, counts and area band exact, before any training
  t=$(latest $S)
  if [ -z "$t" ] || [ ! -f "$t/best.pt" ]; then log "H0 not checked: no V1-short best.pt in runs/"; return 0; fi
  e=$(latest $SR)
  if [ -n "$e" ] && [ ! -f "$e/samples.json" ]; then stale "$e" samples.json; e=""; fi
  if [ -z "$e" ]; then
    memcheck "$SR"
    log "start $SR"; $U strike-a-pose-eval sample --config $c3/sample_repro033.yaml --checkpoint "$t/best.pt"; rc=$?
    [ "$rc" = 137 ] && memstop "$SR killed (exit 137)"
    e=$(latest $SR)
  fi
  if [ -n "$e" ] && $U python - "$e/samples.json" "$S_REC/samples.json" >/dev/null 2>&1 <<'EOF'
import json
import sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
keys = ("n", "fail_empty", "fail_area", "fail_components")
same = all(a["sets"][s][k] == b["sets"][s][k] for s in ("vae_prior", "vae_recon_val") for k in keys)
ok = same and a["criteria"] == b["criteria"] and a["checkpoint"]["sha256"] == b["checkpoint"]["sha256"]
sys.exit(0 if ok else 1)
EOF
  then log "H0 REPRODUCED ($e)"; return 0; fi
  if [ -f data/repro033.override ]; then log "H0 NOT_REPRODUCED; lead ruling in data/repro033.override: going on (provisional)"; return 0; fi
  log "QUEUE_INCOMPLETE: H0 NOT_REPRODUCED (${e:-no run} against $S_REC); the lead rules before any training"
  exit 1
}
b0() {  # spec 033 rule B0: epoch 1 of V1's config with train_images disk (48000-step cosine kept), row 1 against V1's
  d=$(latest $B)
  if [ -n "$d" ] && [ ! -f "$d/checkpoint.pt" ]; then stale "$d" checkpoint.pt; d=""; fi
  if [ -z "$d" ]; then
    memcheck "$B"
    log "start $B (epoch 1 only, rule B0)"
    $U python - $c3/ae_l128_vae_beta0.1_pose_l0.03.yaml $B <<'EOF'
import sys
from strike_a_pose.train.config import load_config
from strike_a_pose.train.trainer import run_training
cfg = load_config(sys.argv[1]).with_overrides(run_name=sys.argv[2], train_images="disk")
log = lambda m: print(m, flush=True)
run_training(cfg, argv=["kept033_queue", *sys.argv[1:]], log=log, stop_after_epoch=1)
EOF
    rc=$?
    [ "$rc" = 137 ] && memstop "$B killed (exit 137)"
    [ "$rc" != 0 ] && { log "QUEUE_INCOMPLETE: $B exit $rc"; exit 1; }
    d=$(latest $B)
  fi
  rm -f "${d:?}/train_images.u8"  # a run stopped after an epoch leaves its pack (2400 MiB)
  r=$($U python - "$d/history.csv" "$V1_REC/history.csv" 2>/dev/null <<'EOF'
import csv
import sys
a, b = (next(csv.DictReader(open(p))) for p in sys.argv[1:3])
keys = ("train_loss", "val_loss", "train_recon", "train_kl", "train_pose")
rel = max(abs(float(a[k]) / float(b[k]) - 1) for k in keys)
exact = all(a[k] == b[k] for k in (*keys, "lr", "train_grad"))
print("EXACT" if exact else "NEAR" if a["lr"] == b["lr"] and rel <= 0.03 else "DIFFERS", f"max_rel={rel:.2e}")
EOF
)
  case "$r" in
    EXACT*|NEAR*) log "B0 $r ($d)"; return 0;;
  esac
  if [ -f data/base033.override ]; then log "B0 ${r:-DIFFERS}; lead ruling in data/base033.override: going on (provisional)"; return 0; fi
  log "QUEUE_INCOMPLETE: B0 ${r:-DIFFERS (no row)} (row 1 of $d against V1's); the lead rules before any training"
  exit 1
}
train() {  # $1 config, $2 run_name prefix
  d=$(latest "$2")
  if [ -n "$d" ] && [ -f "$d/aborted.json" ]; then log "ABORTED $d (see aborted.json); skipping"; return 0; fi
  if [ -n "$d" ] && [ -f "$d/metrics.json" ]; then return 0; fi
  if [ -n "$d" ] && [ ! -f "$d/checkpoint.pt" ]; then stale "$d" checkpoint.pt; d=""; fi
  memcheck "$2"
  if [ -z "$d" ]; then log "start $2"; $U strike-a-pose-train --config "$1"; rc=$?
  else
    # OOM guard: a second failed resume of the same run in the same queue launch -> terminal stop (per launch, as spec 030).
    if [ -f "$d/resume_tried" ] && [ "$(cat "$d/resume_tried")" = "$LAUNCH" ]; then memstop "$d unfinished after a resume (likely OOM)"; fi
    echo "$LAUNCH" > "$d/resume_tried"; log "resume $d"; $U strike-a-pose-train --resume "$d"; rc=$?
  fi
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
evaluate() {  # spec 033 Q4, Q5: sample, probe and round trip of K48v5's scored weights, all on smpl_proc_v3
  k=$(latest $K)
  if [ -z "$k" ] || [ ! -f "$k/metrics.json" ]; then log "skip evaluation: no finished $K"; return 0; fi
  ck=$(selected "$k")
  [ -n "$ck" ] || { log "QUEUE_INCOMPLETE: scored weights of $k missing"; exit 1; }
  if ! finished $SK samples.json; then
    memcheck "$SK"
    log "start $SK on $ck"; $U strike-a-pose-eval sample --config $c3/sample_k48v5.yaml --checkpoint "$ck"; rc=$?
    [ "$rc" = 137 ] && memstop "$SK killed (exit 137)"
    [ "$rc" != 0 ] && { log "sample exit $rc"; return 0; }
  fi
  if ! finished $PK metrics.json; then
    used=$(($(date +%s) - T0))
    [ "$used" -gt "$PROBE_LATEST_S" ] && { log "QUEUE_INCOMPLETE: $used s used, too late to start the probe in this task; start the next task (expected, not a failure)"; exit 1; }
    memcheck "$PK"
    log "start $PK on $ck"; $U strike-a-pose-eval probe --config $c3/probe_k48v5.yaml --checkpoint "$ck"; rc=$?
    [ "$rc" = 137 ] && memstop "$PK killed (exit 137)"
    [ "$rc" != 0 ] && { log "probe exit $rc"; return 0; }
  fi
  if ! finished $RK samples.json; then
    memcheck "$RK"
    log "start $RK"; $U strike-a-pose-eval round-trip --config $c3/roundtrip_k48v5.yaml --sample-run "$(latest $SK)" --probe-run "$(latest $PK)"; rc=$?
    [ "$rc" = 137 ] && memstop "$RK killed (exit 137)"
    [ "$rc" != 0 ] && log "round-trip exit $rc"
  fi
  return 0
}
# preflight (spec 033 FR-002): every check before any compute
memcheck "the preflight"
for n in train eval data; do
  ps -eo cmd | grep -q "[s]trike-a-pose-$n" && { log "QUEUE_INCOMPLETE: a strike-a-pose-$n process is already running (one owner per heavy job)"; exit 1; }
done
free_mb=$(df -Pm . | awk 'NR==2{print $4}')
[ "${free_mb:-0}" -ge "$DISK_NEED_MB" ] || { log "QUEUE_INCOMPLETE: ${free_mb:-?} MB disk free < $DISK_NEED_MB MB"; exit 1; }
git ls-files --error-unmatch $SP3 $SP5 >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: $SP3 or $SP5 is not committed"; exit 1; }
grep -q ANCHOR_OK data/headz022_anchor.ok 2>/dev/null || { log "QUEUE_INCOMPLETE: environment anchor not passed (runbook step 5)"; exit 1; }
$U python - >/dev/null 2>&1 <<'EOF' || { log "QUEUE_INCOMPLETE: slice 033 configs missing or wrong (block B first)"; exit 1; }
import dataclasses
import math
import sys
from strike_a_pose.eval import probe_config, roundtrip_config, sample_config
from strike_a_pose.train.config import load_config
c3 = "configs/smpl_proc_v3/"
v1 = load_config(c3 + "ae_l128_vae_beta0.1_pose_l0.03.yaml")
k = load_config("configs/smpl_proc_v5/ae_l128_vae_beta0.1_pose_l0.03_k48v5.yaml")
ok = k == dataclasses.replace(
    v1, run_name="ae-l128-vae-beta0.1-pose-l0.03-k48v5-smpl_proc_v5", dataset_dir="data/generated/smpl_proc_v5",
    split_file="splits/smpl_proc_v5.json", epochs=15, early_stop=None, score_train_pose=True, train_images="disk")
ok = ok and (k.variational, k.beta, k.pose_weight, k.pose_input, k.latent_dim) == (True, 0.1, 0.03, "mu", 128)
ok = ok and (k.seed, k.select_weights, k.lr_schedule, k.context_pca_k) == (0, "best_val", "cosine", None)
ok = ok and k.epochs * math.ceil(25600 * 8 / 64) == 48000 == v1.epochs * math.ceil(6400 * 8 / 64)
s = sample_config.load_config(c3 + "sample_l128_vae_beta0.1_pose_l0.03_e10.yaml")
drop = dict(run_name="x", checkpoint="x")
for f in ("sample_k48v5.yaml", "sample_repro033.yaml"):
    ok = ok and dataclasses.replace(sample_config.load_config(c3 + f), **drop) == dataclasses.replace(s, **drop)
p, q = (probe_config.load_config(c3 + f) for f in ("probe.yaml", "probe_k48v5.yaml"))
ok = ok and dataclasses.replace(p, **drop) == dataclasses.replace(q, **drop)
r, t = (roundtrip_config.load_config(c3 + f) for f in ("roundtrip_l128_vae_beta0.1_pose_l0.03.yaml", "roundtrip_k48v5.yaml"))
drop = dict(run_name="x", sample_run="x", probe_run="x")
ok = ok and dataclasses.replace(r, **drop) == dataclasses.replace(t, **drop)
sys.exit(0 if ok else 1)
EOF
git diff --quiet HEAD -- src/ uv.lock pyproject.toml configs/ splits/ || { log "QUEUE_INCOMPLETE: src/, configs/, splits/ or lock files dirty (commit or stash first)"; exit 1; }
# spec 033 FR-003: training code and dependencies identical to the 031 disk loader (guard base 5020624)
git diff --quiet $TRAIN_BASE HEAD -- src/strike_a_pose/train uv.lock pyproject.toml || { log "QUEUE_INCOMPLETE: training code or dependencies changed since $TRAIN_BASE (spec 033 FR-003)"; exit 1; }
[ -f "$V1_REC/history.csv" ] && [ -f "$S_REC/samples.json" ] || { log "QUEUE_INCOMPLETE: reference record $V1_REC or $S_REC missing"; exit 1; }
[ -f assets/smpl/SMPL_NEUTRAL.npz ] || { log "QUEUE_INCOMPLETE: SMPL model file missing"; exit 1; }
has() { e=$(latest $1); [ -n "$e" ] && [ -f "$e/$2" ]; }
pending() {
  d=$(latest $K); [ -n "$d" ] && [ -f "$d/aborted.json" ] && return 1
  has $K metrics.json && has $SK samples.json && has $PK metrics.json && has $RK samples.json && return 1
  return 0
}
pass=0
while [ $pass -lt 2 ]; do
pass=$((pass+1)); log "pass $pass"
gen $c3/generate.yaml $V3
c0 $V3 $SP3 $PIX3 6400
h0
b0
gen $c5/generate.yaml $V5
c0 $V5 $SP5 $PIX5 25600
train $c5/ae_l128_vae_beta0.1_pose_l0.03_k48v5.yaml $K
evaluate
pending || break
done
pending && { log "QUEUE_INCOMPLETE after $pass passes (see exit lines)"; exit 1; }
log "QUEUE_DONE"
