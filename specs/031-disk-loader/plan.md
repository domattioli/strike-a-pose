# Implementation Plan: Disk loader for the train images

Spec: [spec.md](spec.md). Branch `031-disk-loader` from `030-long-run-v4` (`193c012`). Block B1:
code and tests (commit `IMPL`). Block B2: one config, one queue, one file test (naming `IMPL`).
Block C: the queue and the write-up.

## Files

| File | Block | New | Content |
|---|---|---|---|
| `src/strike_a_pose/train/disk_images.py` | B1 | yes | `DiskImages`, `PACKED` (full text below) |
| `src/strike_a_pose/train/trainer.py` | B1 | no | `load_split(..., images_to=None)`; pack path and delete in `_train_and_evaluate` |
| `src/strike_a_pose/train/config.py` | B1 | no | key `train_images`, legacy value, two checks |
| `tests/test_disk_images.py` | B1 | yes | unit, equivalence and default-path tests (tasks T010) |
| `tests/test_fitted_prior.py`, `tests/test_pose_errors.py`, `tests/test_pose_errors_cross.py`, `tests/test_longrun030_files.py` | B1 | no | guard pathspec only (spec FR-005) |
| `configs/smpl_proc_v4/ae_l128_direct_p24_disk.yaml` | B2 | yes | run L |
| `docs/campaign-scripts/loader031_queue.sh` | B2 | yes | queue (full text below) |
| `tests/test_loader031_files.py` | B2 | yes | config and queue file tests (tasks T020) |
| `specs/031-disk-loader/plan.md` | B2 | no | `IMPL_COMMIT` replaced by the B1 commit (7 hex) |
| `docs/results/031-disk-loader/` | C | yes | records + README |

Nothing else under `src/`, `scripts/`, `configs/`, `tests/`, `splits/` or
`docs/campaign-scripts/` changes; never `uv.lock` or `pyproject.toml`; no new dependency (only
`os`, `numpy`, `torch`, all present). Never `uv sync`; every command `uv run --locked`. If block B
finds another change under `src/` truly needed, stop and hand back to the lead.

## Code (block B1)

### `src/strike_a_pose/train/disk_images.py` (new; full text)

    """Train images in a packed file, read per batch (spec 031).

    With ``train_images: disk`` the train split's uint8 images ``[n, 1, H, W]`` are written, in
    dataset order, to ``<run_dir>/train_images.u8`` by the same ``load_split`` pass that otherwise
    fills a tensor (once per session), and read back row by row with ``os.preadv``. No memory map:
    rows read this way sit in the page cache, not in the process's resident set (``peak_rss_mb``).
    Indexing returns the bytes the in-memory tensor would, so training is bit-identical.
    """

    import os
    from pathlib import Path

    import numpy as np
    import torch

    PACKED = "train_images.u8"  # spec 031: per-session pack in the run directory


    class DiskImages:
        """uint8 rows ``[n, *row]`` in a file. ``x[i:j]`` (step 1) and ``x[idx]`` (1-D integer
        tensor, any order, repeats allowed) return new uint8 tensors equal to the same indexing of
        the in-memory tensor; ``x[i:j] = t`` writes rows; ``x.reshape(n, -1)`` is a flat-row view
        for slices (``image_mean``)."""

        dtype = torch.uint8

        def __init__(self, path: str | Path, shape: tuple[int, ...], create: bool = False):
            self._fd = -1
            self.path = Path(path)
            self.shape = torch.Size(shape)
            self._row = tuple(self.shape[1:])
            self._row_bytes = int(np.prod(self._row, dtype=np.int64))
            size = self.shape[0] * self._row_bytes
            flags = os.O_RDWR | (os.O_CREAT | os.O_TRUNC if create else 0)
            self._fd = os.open(self.path, flags, 0o644)
            if create:
                os.ftruncate(self._fd, size)
            elif os.fstat(self._fd).st_size != size:
                self.close()
                raise ValueError(f"{self.path}: size is not {size} bytes ({tuple(self.shape)} uint8)")

        @classmethod
        def create(cls, path: str | Path, shape: tuple[int, ...]) -> "DiskImages":
            """A new (or truncated) file of ``shape`` uint8 rows, to be filled by slices."""
            return cls(path, shape, create=True)

        def _range(self, key: slice) -> tuple[int, int]:
            start, stop, step = key.indices(self.shape[0])
            if step != 1:
                raise ValueError("DiskImages: slices must have step 1")
            return start, max(start, stop)

        def _pread_all(self, out: np.ndarray, row: int) -> None:
            buf, off, got = memoryview(out.reshape(-1)), row * self._row_bytes, 0
            while got < len(buf):
                k = os.preadv(self._fd, [buf[got:]], off + got)
                if k == 0:
                    raise OSError(f"{self.path}: short read at row {row}")
                got += k

        def __getitem__(self, key) -> torch.Tensor:
            if isinstance(key, slice):
                start, stop = self._range(key)
                out = np.empty((stop - start, *self._row), dtype=np.uint8)
                self._pread_all(out, start)
                return torch.from_numpy(out)
            idx = torch.as_tensor(key)
            if idx.dim() != 1 or idx.dtype.is_floating_point or idx.dtype == torch.bool:
                raise TypeError("DiskImages: index with a slice or a 1-D integer tensor")
            rows = idx.tolist()
            out = np.empty((len(rows), *self._row), dtype=np.uint8)
            for j, k in enumerate(rows):
                if not 0 <= k < self.shape[0]:
                    raise IndexError(f"DiskImages: row {k} outside [0, {self.shape[0]})")
                self._pread_all(out[j], k)
            return torch.from_numpy(out)

        def __setitem__(self, key: slice, value: torch.Tensor) -> None:
            start, stop = self._range(key)
            a = np.ascontiguousarray(value.detach().cpu().numpy())
            if a.dtype != np.uint8 or a.shape != (stop - start, *self._row):
                raise ValueError(f"DiskImages: expected uint8 {(stop - start, *self._row)}")
            buf, off, put = memoryview(a.reshape(-1)), start * self._row_bytes, 0
            while put < len(buf):
                put += os.pwrite(self._fd, buf[put:], off + put)

        def reshape(self, n: int, cols: int) -> "_Rows":
            if n != self.shape[0] or cols not in (-1, self._row_bytes):
                raise ValueError("DiskImages: only reshape(n, -1) (flat rows)")
            return _Rows(self)

        def close(self) -> None:
            if self._fd >= 0:
                os.close(self._fd)
                self._fd = -1

        def __del__(self) -> None:
            self.close()


    class _Rows:
        """``DiskImages.reshape(n, -1)``: rows flattened to ``[n, H*W]``, read by slices."""

        dtype = torch.uint8

        def __init__(self, images: DiskImages):
            self.images = images
            self.shape = torch.Size((images.shape[0], images._row_bytes))

        def __getitem__(self, key: slice) -> torch.Tensor:
            return self.images[key].reshape(-1, self.shape[1])

### `src/strike_a_pose/train/trainer.py` (three edits)

1. Import, after `from .config import ...`:

        from .disk_images import PACKED, DiskImages

2. `load_split`: signature gains `images_to: Path | None = None` (last parameter); docstring
   gains the sentence "With ``images_to`` (spec 031) the images go to that file instead
   (:class:`DiskImages`, the same loader pass and bytes), read back per batch."; the image
   allocation becomes

        a["image"] = (
            torch.empty((n, 1, h, w), dtype=torch.uint8)
            if images_to is None
            else DiskImages.create(images_to, (n, 1, h, w))  # spec 031
        )

   Every other line of `load_split` stays as it is (the loop writes `a["image"][i : i + m] = ...`
   into either).

3. `_train_and_evaluate`: the train load becomes

        packed = run_dir / PACKED if cfg.train_images == "disk" else None  # spec 031
        train = load_split(train_ds, cfg.batch_size, joints=jt, images_to=packed)

   and right after `del train  # with it the joints (spec 018)`:

        if packed is not None:  # spec 031: rewritten by every session; not read past this point
            packed.unlink(missing_ok=True)

   Nothing else in `trainer.py` changes: `train_epoch`, `pose_head_scores`, the `image_mean`
   call, the val and test loads and the module docstring stay as they are. A session that stops
   early (`stop_after_epoch`, a kill, `RunAborted`) leaves the pack; the next session overwrites
   it (`O_TRUNC`).

### `src/strike_a_pose/train/config.py`

- After `WEIGHT_SELECTIONS`: `TRAIN_IMAGES = ("memory", "disk")  # spec 031: where the train
  images wait between batches`.
- `LEGACY_VALUES`, appended: `"train_images": "memory",  # spec 031: runs before it held them in
  memory`.
- `TrainConfig`, appended last: `# spec 031 train images: "memory" (the pre-031 trainer, bit for
  bit) or "disk" (a packed file in the run directory, read per batch)` and `train_images: str =
  "memory"`.
- `_STRS`: append `"train_images"`.
- `_check`, appended:

        if cfg.train_images not in TRAIN_IMAGES:
            raise ConfigError(f"train_images: one of {list(TRAIN_IMAGES)}, got {cfg.train_images!r}")
        if cfg.train_images == "disk" and cfg.context_pca_k is not None:
            raise ConfigError(
                "train_images: 'disk' needs context_pca_k: null (the PCA column holds every train "
                "image in memory)"
            )

### Guard tests (spec FR-005; pathspec only)

In `tests/test_fitted_prior.py` (line 532), `tests/test_pose_errors.py` (line 315) and
`tests/test_pose_errors_cross.py` (line 180) the `d16a744` diff becomes

    ["git", "diff", "--quiet", "d16a744", "--", "src/strike_a_pose/train/__init__.py",
     "src/strike_a_pose/train/cli.py", "src/strike_a_pose/train/guards.py",
     "src/strike_a_pose/train/objective.py", "uv.lock", "pyproject.toml"],  # spec 031: config.py, trainer.py, disk_images.py may change

(the comment on its own line above if ruff's line length requires). In
`tests/test_longrun030_files.py::test_no_code_change_030` the `61946c8` diff becomes `"diff",
"--quiet", "61946c8", "--", "src/", ":(exclude)src/strike_a_pose/train", "uv.lock",
"pyproject.toml", "splits/"` and the `d16a744` diff the file list above. Test names stay.

## Config (block B2; spec Q2)

`configs/smpl_proc_v4/ae_l128_direct_p24_disk.yaml` = `configs/smpl_proc_v4/ae_l128_direct_p24.yaml`
with its two top comment lines replaced by

    # spec 031 run L: P24's config (ae_l128_direct_p24.yaml) with the train images read per batch from a
    # packed file in the run directory; must reproduce P24's record exactly (spec 031 rule E).

the `run_name` line replaced by

    run_name: ae-l128-direct-p24disk-smpl_proc_v4

and, appended after the last line,

    # spec 031 (specs/031-disk-loader/)
    train_images: disk                     # spec 031: packed uint8 file per session, read per batch (default memory)

Every other line byte-identical. Glob safety: `ae-l128-direct-p24disk-smpl_proc_v4` and
`ae-l128-direct-p24mem1-smpl_proc_v4`, each followed by `-2026`, are not a prefix of any other
run name (`ae-l128-direct-p24-smpl_proc_v4`, `ae-l128-direct-p48-smpl_proc_v4`, the `pose-errors-*`
names), nor the reverse.

## Queue (`docs/campaign-scripts/loader031_queue.sh`; full text, POSIX `sh`)

Modelled on `longrun030_queue.sh`: the same lock, markers, memory check, `gen`, `pin4` (horizon 15
epochs = 24,000 steps), `train`, resume guard per launch; new `pix` (pixels equal P24's), `row1`,
`e1` (R1 and L1) and `probe` (P1). `IMPL_COMMIT` is replaced in block B2 by the 7-hex B1 commit,
here and in the queue alike.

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

Notes for the implementer: the heredoc body lines and every `EOF` start at column 0 in the real
file (the 4-space indent above is Markdown only). Keep `QUEUE_DONE` exactly once, as `log
"QUEUE_DONE"`, on the last line. `e1` on a run dir that already has a checkpoint only re-checks
row 1 (a few seconds); for L the queue then resumes it in `train` (the first resume of a launch).
R1's run dir stays unfinished (stopped after epoch 1) by design. `uv run --locked python - ARGS`
reads the script from the heredoc and sees `ARGS` as `sys.argv[1:]`.

## Time

Measured: P24 (029) mean epoch 722.1 s (656–788 s), load about 150 s per session, final train fit
and scoring about 340 s; P48 (030) mean epoch 697.75 s (602–801 s), reload on resume about 147 s.

| Step | Estimate |
|---|---|
| Preflight, two or three launches | ≈ 3 min |
| R1: load + epoch 1 + val | ≈ 15 min |
| L1: pack + epoch 1 + val | ≈ 15 min |
| L: repack at each of two or three resumes | ≈ 6–9 min |
| L epochs 2 to 15: 14 × 722 s (656–788 s) | ≈ 168 min (153–184) |
| L train fit and scoring | ≈ 6 min |
| Partial epochs lost at one or two task caps | ≈ 5–20 min |
| P1 probe (write, drop, two read passes) | ≈ 5–15 min |
| Total | ≈ 225–270 min (3.7–4.5 h) |

Task 1: preflight, R1, L1, resume, epochs 2 to about 8 (the cap cuts the next). Task 2: repack,
epochs to 15, scoring, P1. At 788 s per epoch or a slow loader (ρ up to 1.5): three tasks. **Two
expected; at most four.** After a container rebuild, runbook steps 2–5 first in a task of their
own (≈ 50 min, no queue, not counted).

## Run (block C; lead's run agent only, one owner)

`cp docs/campaign-scripts/loader031_queue.sh data/`, then ONE tracked background Bash command,
`run_in_background: true`, `timeout: 7200000`:

    cd /home/user/strike-a-pose && sh data/loader031_queue.sh >> data/loader031_queue.log 2>&1

Before each launch: `free -m` (available ≥ 9,728 MB), `df -h .` (≥ 12 GB free), `flock -n
data/smpl_queue.lock true` (exit 0), `git status --short` empty, no `strike-a-pose-*` process and no
queue shell (`ps -eo pid,lstart,cmd | grep -E "[s]trike-a-pose|[l]oader031_queue"`). Run
nothing else while the queue runs, tests included. When a task ends without `QUEUE_DONE`, start
the same command again in a new tracked task, at once. `QUEUE_INCOMPLETE: R1 DIFFERS`, `L1
DIFFERS` or `pixels differ`: stop and report to the lead; only the lead writes
`data/default031.override` or `data/loader031.override`. `QUEUE_INCOMPLETE: MemAvailable`: another
job holds memory; tell the lead. At most four tasks; on `MEMORY_STOP` or a fourth task without
`QUEUE_DONE`, stop and report to the lead. If a task was killed during P1, delete
`data/probe031.u8` before reporting (9,600 MiB).

## Results

Copy into `docs/results/031-disk-loader/` (never `.pt`, never `train_images.u8`): L's `config.yaml
history.csv metrics.json recon_val.png run_info.json`; R1's `config.yaml history.csv
run_info.json`; `data/probe031.json` as `probe.json`. Numbers (run with nothing else running):

    uv run --locked python - <<'EOF'
    import csv, glob, json, os, re
    import torch
    R31 = "docs/results/031-disk-loader"
    Q_REC = "docs/results/029-more-poses/ae-l128-direct-p24-smpl_proc_v4-20261220T155809Z"
    Q_RUN = "runs/ae-l128-direct-p24-smpl_proc_v4-20261220T155809Z"
    U = 2.09
    Q_TEST, Q_VAL, Q_FIT, Q_EPOCH_S, Q_PEAK = 58.1753, 59.9739, 48.9917, 722.1133, 7436.6
    MEM_IDLE, GUARD, PACK5, LABELS5 = 15555, 2048, 9600, 410
    one = lambda p: (sorted(glob.glob(p)) or [None])[-1]
    hist = lambda d: list(csv.DictReader(open(d + "/history.csv")))
    drop = lambda r: {k: v for k, v in r.items() if k != "epoch_s"}
    qh = hist(Q_REC)
    assert len(qh) == 15 and abs(sum(float(r["epoch_s"]) for r in qh) / 15 - Q_EPOCH_S) < 1e-3
    r1 = one(f"{R31}/ae-l128-direct-p24mem1-smpl_proc_v4-2026*")
    r1h = hist(r1) if r1 else []
    R1 = "INCOMPLETE" if not r1h else "DEFAULT_SAME" if drop(r1h[0]) == drop(qh[0]) else "DEFAULT_DIFFERS"
    l = one(f"{R31}/ae-l128-direct-p24disk-smpl_proc_v4-2026*")
    lh = hist(l) if l else []
    L1 = "INCOMPLETE" if not lh else "E1_SAME" if drop(lh[0]) == drop(qh[0]) else "E1_DIFFERS"
    print("R1", R1, "| L1", L1)
    E = W = S = M5V = "INCOMPLETE"
    if l and os.path.exists(l + "/metrics.json"):
        m = json.load(open(l + "/metrics.json"))
        test = m["splits"]["test"]["pose_head"]["mpjpe_mm"]
        val = m["splits"]["val"]["pose_head"]["mpjpe_mm"]
        fit = m["train_fit"]["pose_head"]["mpjpe_mm"]
        rec_eq = open(l + "/metrics.json", "rb").read() == open(Q_REC + "/metrics.json", "rb").read()
        hist_eq = len(lh) == 15 and [drop(r) for r in lh] == [drop(r) for r in qh]
        W = "not checked"
        lr = one("runs/ae-l128-direct-p24disk-smpl_proc_v4-2026*")
        if lr and os.path.exists(Q_RUN + "/checkpoint.pt") and os.path.exists(lr + "/checkpoint.pt"):
            a = torch.load(Q_RUN + "/checkpoint.pt", map_location="cpu", weights_only=True)
            b = torch.load(lr + "/checkpoint.pt", map_location="cpu", weights_only=True)
            same = all(a[k].keys() == b[k].keys() and all(torch.equal(a[k][n], b[k][n]) for n in a[k])
                       for k in ("model", "pose_head"))
            W = "WEIGHTS_EQUAL" if same else "WEIGHTS_DIFFER"
        d = {"test": test - Q_TEST, "val": val - Q_VAL, "fit": fit - Q_FIT}
        if rec_eq and hist_eq and W != "WEIGHTS_DIFFER":
            E = "LOADER_EXACT"
        elif all(abs(x) <= U for x in d.values()):
            E = "LOADER_WITHIN_U"
        else:
            E = "LOADER_DIFFERS"
        print("E", E, "| metrics.json byte-equal", rec_eq, "| history equal (but epoch_s)", hist_eq,
              "| W", W, "| L", (test, val, fit), "| delta", d)
        e_disk = sum(float(r["epoch_s"]) for r in lh) / len(lh)
        rho = e_disk / Q_EPOCH_S
        S = "SPEED_OK" if rho <= 1.5 else "SPEED_SLOW"
        print("S", S, "| mean epoch_s L", e_disk, "P24", Q_EPOCH_S, "| rho", rho,
              "(within run-to-run spread)" if rho <= 1.10 else "",
              "| L epoch_s range", min(float(r["epoch_s"]) for r in lh), max(float(r["epoch_s"]) for r in lh))
        info = json.load(open(l + "/run_info.json"))
        peak = info["peak_rss_mb"]
        m5 = peak + LABELS5
        M5V = "MEM5_FITS" if m5 + GUARD <= MEM_IDLE else "MEM5_TIGHT"
        print("M5", M5V, "| L peak RSS", peak, "(P24", Q_PEAK, ") | M5", m5, "| M5 + guard", m5 + GUARD,
              "| v5 pack fits the page cache", m5 + PACK5 <= MEM_IDLE)
        print("D2 sessions", [s["start_epoch"] for s in info["sessions"]], "| train wall", info["train_wall_s"],
              "| run wall", info["wall_s"])
        loads = [float(x) for x in re.findall(r"loaded train 102400 / val 6400 images \((\d+) s\)",
                                               open("data/loader031_queue.log").read())]
        print("D2 load lines (R1 first, then L's sessions)", loads)
        pr = json.load(open(R31 + "/probe.json")) if os.path.exists(R31 + "/probe.json") else None
        print("D2 probe", pr)
        lo = 2 * e_disk
        cold = pr["cold_read_s"] if pr else None
        hi = lo + (cold if isinstance(cold, (int, float)) else float("nan"))  # "not measured": nan
        pack5 = 2 * (sum(loads[1:]) / len(loads[1:])) if len(loads) > 1 else float("nan")
        for ep in (15, 30):
            print(f"D1 v5 {ep} epochs ({ep * 3200} steps): epochs {ep * lo / 3600:.2f}-{ep * hi / 3600:.2f} h,"
                  f" per-epoch {lo:.0f}-{hi:.0f} s, pack per session about {pack5:.0f} s,"
                  f" epoch time per 110-min task {ep * lo / 6600:.1f}-{ep * hi / 6600:.1f} tasks")
    label = " (environment differs)" if R1 == "DEFAULT_DIFFERS" else ""
    if R1 == "DEFAULT_DIFFERS" and E == "INCOMPLETE":
        nxt = "R1 DEFAULT_DIFFERS: environment first"
    elif L1 == "E1_DIFFERS" and E == "INCOMPLETE":
        nxt = "L1 E1_DIFFERS: fix the loader"
    elif E == "INCOMPLETE":
        nxt = "INCOMPLETE: relaunch the queue"
    elif E == "LOADER_DIFFERS":
        nxt = "LOADER_DIFFERS: defect, fix and repeat 031"
    elif E == "LOADER_WITHIN_U":
        nxt = "LOADER_WITHIN_U: find the cause before 032"
    elif M5V == "MEM5_TIGHT":
        nxt = "LOADER_EXACT + MEM5_TIGHT: memory first"
    elif S == "SPEED_SLOW":
        nxt = "LOADER_EXACT + SPEED_SLOW + MEM5_FITS: choose (032 at the longer wall time, or a read-speed slice)"
    else:
        nxt = "LOADER_EXACT + SPEED_OK + MEM5_FITS: 032 v5 superset with the disk loader; rebase the guard to IMPL"
    print("decision row:", nxt + label)
    EOF

Also confirm: L's `metrics.json` `selection.weights` final at epoch 15, `training.steps` 24,000,
`train_samples` 102,400, `train_fit.samples` 102,400; L's `config.yaml` has `train_images: disk`
and R1's `train_images: memory`; `history.csv` 15 rows (R1: 1 row); `run_info.json` every session
git commit the B2 commit (or a later docs-only commit) and dirty false; no `train_images.u8` left in
L's run dir; `data/probe031.u8` absent; `git diff --quiet IMPL HEAD -- src/strike_a_pose/train
uv.lock pyproject.toml` exit 0. Report every `STALE` / `resume` / `SAME` / `DIFFERS` /
`QUEUE_INCOMPLETE` line, the tasks used and the probe line.

README in the style of `docs/results/030-long-run-v4/README.md`, shorter: verdict lines (R1, L1,
E with W, S, M5 with numbers and any label); what ran; the equivalence table (P24 record against L:
test, val, train fit, final `train_pose`, `metrics.json` byte-equal, history equal, weights); the
speed and memory table (P24, P48, L: mean / min / max `epoch_s`, load per session, peak RSS); P1;
the D1 v5 projection table (15 and 30 epochs: per-epoch range, epoch hours, pack per session,
tasks); the decision-table row that fires (copied from the spec); what it says (copied); checks;
run log; limits (spec list); expectation vs outcome; **ELI5**. Ledger: no new arm; one "Disk loader
(031)" paragraph after the 030 one (verdicts, epoch time, peak RSS, the guard rebase if it
applies); L's epoch time and peak RSS in the timings line.

## Conflicts

None expected: 030 is committed at `193c012` and no other slice is in flight. The one change to
existing tests is the guard pathspec (spec FR-005). `specs/roadmap.md`,
`docs/reference/results-ledger.md`, `docs/HANDOFF-2026-12-10.md` and `.claude/handoffs/HANDOFF.md`
change only in block C, appended in the named places.
