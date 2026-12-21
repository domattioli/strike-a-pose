#!/bin/sh
# Spec 031 disk loader (specs/031-disk-loader/): run L = P24's config (arm D on smpl_proc_v4, 15
# epochs = 24000 steps, seed 0) with train_images: disk, against P24's record (58.1753 / 59.9739 /
# 48.9917, exact). Before it: R1 (the in-memory path at the new code, epoch 1 only) and L1 (epoch 1
# of L), each row 1 against P24's row 1; either differing stops the queue. After L: the read probe
# P1 (a 204800-row file, page cache dropped, two passes of random batch reads).
# About 3.7 h: two (at most four) tracked tasks.
# Run as ONE tracked background task (timeout 2 h); keep the session active; run nothing else meanwhile.
# Copy to data/loader031_queue.sh; run: sh data/loader031_queue.sh >> data/loader031_queue.log 2>&1
# Idempotent: finished steps are skipped; a generation killed part-way is redone with --overwrite;
# unfinished training resumes from checkpoint.pt (saved every epoch); a run dir killed before its
# first checkpoint is moved to runs/stale031/ and restarted fresh (not counted as OOM).
# Terminal lines: the final "DONE" line with the QUEUE prefix (last line), QUEUE_INCOMPLETE, MEMORY_STOP.
cd /home/user/strike-a-pose
mkdir -p data
exec 9> data/smpl_queue.lock
flock -n 9 || { echo "[$(date -u +%H:%M:%S)] another queue holds the lock; exiting"; exit 0; }
U="uv run --locked"
MEM_NEED_MB=9728    # spec 031 Q6: R1 is P24's in-memory recipe, measured peak RSS 7436.6 MB + 2048 MB, rounded up
DISK_NEED_MB=12288  # spec 031: P1's 9600 MiB file (L's 4800 MiB pack is deleted by then) + headroom
LAUNCH="$(cat /proc/sys/kernel/random/boot_id)-$$"  # resume guard per queue launch (as spec 030 decision 5)
c4=configs/smpl_proc_v4
V4=data/generated/smpl_proc_v4
SP4=splits/smpl_proc_v4.json
PD=$c4/ae_l128_direct_p24_disk.yaml
L=ae-l128-direct-p24disk-smpl_proc_v4
R1=ae-l128-direct-p24mem1-smpl_proc_v4
PROBE=data/probe031.json
Q_REC=docs/results/029-more-poses/ae-l128-direct-p24-smpl_proc_v4-20261220T155809Z
IMPL=5020624   # spec 031: training code of this slice (block B1 commit)
PIX=1ef459d2df83acca1e39041823c0f43b3e51a8407f6dcd364904d11cccd3ca49   # P24's dataset.checksums_sha256 (the pixels)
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
gen() {  # as spec 030: the generator is not resumable; a missing or incomplete dataset is regenerated
  if [ -f $V4/manifest.json ] && grep -q '"complete": true' $V4/manifest.json; then return 0; fi
  memcheck "generation"
  ow=""
  if [ -e $V4 ]; then ow="--overwrite"; log "STALE $V4 incomplete (generation killed part-way); regenerating with --overwrite"; fi
  log "start generation smpl_proc_v4"; $U strike-a-pose-data generate --config $c4/generate.yaml --seed 0 $ow; rc=$?
  [ "$rc" = 137 ] && memstop "generation killed (exit 137)"
  [ "$rc" != 0 ] && { log "QUEUE_INCOMPLETE: generation exit $rc"; exit 1; }
  return 0
}
pin4() {  # the committed split pins the generated manifest content; 12800 train poses = 24000 steps in 15 epochs
  $U python -c "import json,math,sys;from strike_a_pose.data import manifest_content_sha256 as h;from strike_a_pose.datagen.io import load_manifest as m;s=json.load(open('$SP4'));n=s['counts']['train']['poses'];sys.exit(0 if h(m('$V4'))==s['manifest_content_sha256'] and s['algorithm']=='superset-v1' and n==12800 and math.ceil(n*8/64)*15==24000 else 1)" >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: $SP4 does not pin the generated smpl_proc_v4 (or is not the 12800-pose superset split)"; exit 1; }
}
pix() {  # spec 031: the pixels must be P24's (checksums.json SHA-256), else no exactness test is possible
  [ "$(sha256sum $V4/checksums.json | cut -d' ' -f1)" = "$PIX" ] && return 0
  log "QUEUE_INCOMPLETE: smpl_proc_v4 pixels differ from P24's (checksums.json SHA-256 != $PIX); the lead rules"
  exit 1
}
row1() {  # $1 run dir: history.csv row 1 equals P24's row 1 on every column but epoch_s (spec 031 R1, L1)
  $U python - "$1/history.csv" "$Q_REC/history.csv" >/dev/null 2>&1 <<'EOF'
import csv
import sys
a, b = (list(csv.DictReader(open(p))) for p in sys.argv[1:3])
drop = lambda r: {k: v for k, v in r.items() if k != "epoch_s"}
sys.exit(0 if a and drop(a[0]) == drop(b[0]) else 1)
EOF
}
e1() {  # $1 config, $2 run_name, $3 rule, $4 override file: epoch 1 only (24000-step cosine kept), then row 1 vs P24
  d=$(latest "$2")
  if [ -n "$d" ] && [ ! -f "$d/checkpoint.pt" ]; then
    mkdir -p runs/stale031 && mv "$d" runs/stale031/ && log "STALE $d had no checkpoint.pt; moved to runs/stale031/; starting fresh (not counted as OOM)"
    d=""
  fi
  if [ -z "$d" ]; then
    memcheck "$2 epoch 1"
    log "start $2 (epoch 1 only, rule $3)"
    $U python - "$1" "$2" <<'EOF'
import sys
from strike_a_pose.train.config import load_config
from strike_a_pose.train.trainer import run_training
cfg = load_config(sys.argv[1]).with_overrides(run_name=sys.argv[2])
log = lambda m: print(m, flush=True)
run_training(cfg, argv=["loader031_queue", *sys.argv[1:]], log=log, stop_after_epoch=1)
EOF
    rc=$?
    [ "$rc" = 137 ] && memstop "$2 epoch 1 killed (exit 137)"
    [ "$rc" != 0 ] && { log "QUEUE_INCOMPLETE: $2 epoch 1 exit $rc"; exit 1; }
    d=$(latest "$2")
  fi
  if [ -n "$d" ] && row1 "$d"; then log "$3 SAME (row 1 of $d equals P24's row 1)"; return 0; fi
  if [ -f "$4" ]; then log "$3 DIFFERS; lead ruling in $4: going on (labelled)"; return 0; fi
  log "QUEUE_INCOMPLETE: $3 DIFFERS (row 1 of ${d:-?} is not P24's row 1); the lead rules before any further training"
  exit 1
}
train() {  # $1 config, $2 run_name prefix
  d=$(latest "$2")
  if [ -n "$d" ] && [ -f "$d/aborted.json" ]; then log "ABORTED $d (see aborted.json); skipping"; return 0; fi
  if [ -n "$d" ] && [ -f "$d/metrics.json" ]; then return 0; fi
  if [ -n "$d" ] && [ ! -f "$d/checkpoint.pt" ]; then
    mkdir -p runs/stale031 && mv "$d" runs/stale031/ && log "STALE $d had no checkpoint.pt; moved to runs/stale031/; starting fresh (not counted as OOM)"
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
probe() {  # spec 031 P1: a 204800-row file (v5's train size), page cache dropped, cold and warm random-batch reads
  [ -f $PROBE ] && return 0
  memcheck "probe"
  log "start probe P1 (writes a 9600 MiB file, drops the page cache, reads it twice, deletes it)"
  $U python - $PROBE <<'EOF' || { log "QUEUE_INCOMPLETE: probe P1 failed"; exit 1; }
import json
import os
import sys
import time
import numpy as np
import torch
from strike_a_pose.train.disk_images import DiskImages
n, row, bs, path = 204800, (1, 256, 192), 64, "data/probe031.u8"
t = time.monotonic()
img = DiskImages.create(path, (n, *row))
block = torch.from_numpy((np.arange(bs * 49152) % 251).astype(np.uint8).reshape(bs, *row))
for i in range(0, n, bs):
    img[i : i + bs] = block
os.sync()
out = {"rows": n, "row_bytes": 49152, "batch_size": bs, "write_s": round(time.monotonic() - t, 1)}
try:
    with open("/proc/sys/vm/drop_caches", "w") as fh:
        fh.write("3\n")
    out["cache_dropped"] = True
except OSError:
    out["cache_dropped"] = False
g = torch.Generator().manual_seed(0)
for name in ("cold_read_s", "warm_read_s"):
    if name == "cold_read_s" and not out["cache_dropped"]:
        out[name] = "not measured"  # lead ruling 3: no cache drop, no cold figure; never a failure
        continue
    perm = torch.randperm(n, generator=g)
    t = time.monotonic()
    for i in range(0, n, bs):
        img[perm[i : i + bs]]
    out[name] = round(time.monotonic() - t, 1)
img.close()
os.remove(path)
with open(sys.argv[1], "w") as fh:
    json.dump(out, fh, indent=2)
print("probe P1", out, flush=True)
EOF
}
# preflight (spec 031 FR-006): every check before any compute
memcheck "the preflight"
ps -eo cmd | grep -q "[s]trike-a-pose-train" && { log "QUEUE_INCOMPLETE: a strike-a-pose-train process is already running (one owner per heavy job)"; exit 1; }
ps -eo cmd | grep -q "[s]trike-a-pose-eval" && { log "QUEUE_INCOMPLETE: a strike-a-pose-eval process is already running (one owner per heavy job)"; exit 1; }
ps -eo cmd | grep -q "[s]trike-a-pose-data" && { log "QUEUE_INCOMPLETE: a strike-a-pose-data process is already running (one owner per heavy job)"; exit 1; }
free_mb=$(df -Pm . | awk 'NR==2{print $4}')
[ "${free_mb:-0}" -ge "$DISK_NEED_MB" ] || { log "QUEUE_INCOMPLETE: ${free_mb:-?} MB disk free < $DISK_NEED_MB MB"; exit 1; }
grep -q ANCHOR_OK data/headz022_anchor.ok 2>/dev/null || { log "QUEUE_INCOMPLETE: environment anchor not passed (runbook step 5)"; exit 1; }
$U python - >/dev/null 2>&1 <<'EOF' || { log "QUEUE_INCOMPLETE: slice 031 code or config missing or wrong (block B first)"; exit 1; }
import dataclasses
import sys
from strike_a_pose.train.config import load_config
from strike_a_pose.train.disk_images import PACKED, DiskImages
q = load_config("configs/smpl_proc_v4/ae_l128_direct_p24.yaml")
p = load_config("configs/smpl_proc_v4/ae_l128_direct_p24_disk.yaml")
ok = p == dataclasses.replace(q, run_name="ae-l128-direct-p24disk-smpl_proc_v4", train_images="disk")
ok = ok and q.train_images == "memory" and q.epochs == 15 and q.seed == 0 and q.context_pca_k is None
ok = ok and q.pose_weight == 10000.0 and q.select_weights == "final" and q.score_train_pose is True
ok = ok and q.shift_px == 0 and q.dropout == 0.0 and q.variational is False and PACKED == "train_images.u8"
sys.exit(0 if ok else 1)
EOF
git diff --quiet HEAD -- src/ uv.lock pyproject.toml configs/ splits/ || { log "QUEUE_INCOMPLETE: src/, configs/, splits/ or lock files dirty (commit or stash first)"; exit 1; }
# spec 031 guard: training code and dependencies identical to the block B1 commit
git diff --quiet $IMPL HEAD -- src/strike_a_pose/train uv.lock pyproject.toml || { log "QUEUE_INCOMPLETE: training code or dependencies changed since $IMPL (spec 031 guard)"; exit 1; }
git ls-files --error-unmatch $SP4 >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: $SP4 is not committed (it is 029's committed superset split)"; exit 1; }
[ -f "$Q_REC/metrics.json" ] && [ -f "$Q_REC/history.csv" ] || { log "QUEUE_INCOMPLETE: reference record $Q_REC missing"; exit 1; }
[ -f assets/smpl/SMPL_NEUTRAL.npz ] || { log "QUEUE_INCOMPLETE: SMPL model file missing"; exit 1; }
done_one() { d=$(latest $1); [ -n "$d" ] && { [ -f "$d/aborted.json" ] || [ -f "$d/metrics.json" ]; }; }
pending() { done_one $L || return 0; [ -f $PROBE ] || return 0; return 1; }
pass=0
while [ $pass -lt 2 ]; do
pass=$((pass+1)); log "pass $pass"
gen
pin4
pix
e1 $c4/ae_l128_direct_p24.yaml $R1 R1 data/default031.override
e1 $PD $L L1 data/loader031.override
train $PD $L
d=$(latest $L); [ -n "$d" ] && [ -f "$d/run_info.json" ] && peak "$d"
done_one $L && probe
pending || break
done
pending && { log "QUEUE_INCOMPLETE after $pass passes (see exit lines)"; exit 1; }
log "QUEUE_DONE"
