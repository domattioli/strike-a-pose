# Implementation Plan: Pose limit

Spec: [spec.md](spec.md). Branch `026-pose-limit` from `025-direct-regression` (`5528474`).
Small opt-in code change (three `TrainConfig` keys), four configs, one queue, two test files,
then results.

## Files

| File | New | Content |
|---|---|---|
| `src/strike_a_pose/train/config.py` | edit | keys `pose_head_hidden`, `train_pose_fraction`, `score_train_pose` (below) |
| `src/strike_a_pose/data/split.py` | edit | `TRAIN_SUBSET_SEED`, `train_pose_subset` |
| `src/strike_a_pose/data/dataset.py` | edit | `PoseImageDataset.restrict_poses` |
| `src/strike_a_pose/train/trainer.py` | edit | subset in `_setup`, head width, train fit, metrics keys |
| `tests/test_train_pose_limit.py` | yes | code tests (tasks T010) |
| `tests/test_limit026_files.py` | yes | config and queue file tests (tasks T020) |
| `configs/smpl_proc_v3/ae_l128_direct_ref026.yaml` | yes | arm R |
| `configs/smpl_proc_v3/ae_l128_direct_poses50.yaml` | yes | arm Q50 |
| `configs/smpl_proc_v3/ae_l128_direct_head1024x3.yaml` | yes | arm H |
| `configs/smpl_proc_v3/ae_l128_direct_poses25.yaml` | yes | arm Q25 |
| `docs/campaign-scripts/limit026_queue.sh` | yes | queue (full text below) |
| `docs/results/026-pose-limit/` | yes | records + README after the run |

No other file under `src/`, `scripts/`, `configs/`, `tests/` or `docs/campaign-scripts/`
changes. Never `uv.lock`, `pyproject.toml`.

## Code (spec FR-001..FR-004)

### `src/strike_a_pose/data/split.py`

After `DEFAULT_FRACTIONS`, add `TRAIN_SUBSET_SEED = 0  # spec 026 FR-001: fixed pose-subset draw`.
After `make_split`, add:

    def train_pose_subset(
        train_poses: Iterable[int], fraction: float, seed: int = TRAIN_SUBSET_SEED
    ) -> list[int]:
        """Pose subset of a train split (spec 026 FR-001): the first ``round(fraction * n)`` poses
        of a ``numpy.random.default_rng(seed)`` permutation of the sorted poses, returned sorted.
        Nested in ``fraction`` for a fixed ``seed``; ``fraction`` 1.0 returns every pose. Draws
        from no global RNG. Raises ``SplitError`` for a fraction outside (0, 1] or no kept pose."""
        poses = sorted({int(p) for p in train_poses})
        if not (isinstance(fraction, int | float) and math.isfinite(fraction) and 0.0 < fraction <= 1.0):
            raise SplitError(f"fraction must be in (0, 1], got {fraction!r}")
        k = round(fraction * len(poses))
        if k < 1:
            raise SplitError(f"fraction {fraction} of {len(poses)} pose(s) keeps no pose")
        if k == len(poses):
            return poses
        perm = np.random.default_rng(seed).permutation(np.array(poses, dtype=np.int64)).tolist()
        return sorted(int(p) for p in perm[:k])

(`math`, `np` and `Iterable` are already imported; wrap the long `if` for ruff.) Do not add it
to `data/__init__.py`; import it from `strike_a_pose.data.split`.

### `src/strike_a_pose/data/dataset.py`

Add `import copy` and `Iterable` (from `collections.abc`), then a method after `__len__`:

    def restrict_poses(self, keep: Iterable[int]) -> "PoseImageDataset":
        """A shallow copy holding only the samples of the poses in ``keep`` (all their views; spec
        026 FR-001). ``self`` is unchanged. Raises ``ValueError`` for a pose not in ``self``."""
        keep = {int(p) for p in keep}
        missing = keep - {e.pose_index for e in self._entries}
        if missing:
            raise ValueError(f"poses not in this dataset: {sorted(missing)[:5]}")
        out = copy.copy(self)
        out._entries = [e for e in self._entries if e.pose_index in keep]
        out.sample_ids = [e.sample_id for e in out._entries]
        return out

### `src/strike_a_pose/train/config.py`

- Import `from strike_a_pose.models.pose_head import POSE_HEAD_HIDDEN`.
- `LEGACY_VALUES`, after `"pose_input": "mu",` add (comment `# spec 026: runs before it had a
  256 x 256 head, every train pose and no train fit`):
  `"pose_head_hidden": list(POSE_HEAD_HIDDEN)`, `"train_pose_fraction": 1.0`,
  `"score_train_pose": False`.
- `TrainConfig`, after `pose_input`, with the comment `# spec 026 pose-limit keys (the
  defaults are the pre-026 trainer, bit for bit)`:

      pose_head_hidden: tuple[int, ...] = POSE_HEAD_HIDDEN
      train_pose_fraction: float = 1.0
      score_train_pose: bool = False

- `to_dict`: convert `"pose_head_hidden"` to a list too (`for key in ("channels",
  "eval_splits", "pose_head_hidden")`).
- `config_from_dict`: after the `channels` block, the same block for `pose_head_hidden` with
  the message `"pose_head_hidden: must be a non-empty list of integers >= 1"` (store a tuple);
  add `"train_pose_fraction"` to `numbers`; after the `abort_on_divergence` check add
  `if "score_train_pose" in d and not isinstance(d["score_train_pose"], bool): raise
  ConfigError("score_train_pose: must be true or false")`.
- `_check`, at the end:

      if not 0.0 < cfg.train_pose_fraction <= 1.0:
          raise ConfigError("train_pose_fraction: must be in (0, 1]")
      if cfg.pose_head_hidden != POSE_HEAD_HIDDEN and cfg.pose_weight == 0:
          raise ConfigError("pose_head_hidden: needs pose_weight > 0")
      if cfg.score_train_pose and cfg.pose_weight == 0:
          raise ConfigError("score_train_pose: needs pose_weight > 0")

### `src/strike_a_pose/train/trainer.py`

- Import `from strike_a_pose.data.split import SplitError, train_pose_subset`.
- `_setup`: build the train dataset first into a local, then:

      train_ds = PoseImageDataset(cfg.dataset_dir, split="train", **kw)
      if cfg.train_pose_fraction < 1.0:  # spec 026 FR-001: nested pose subset, no global RNG draw
          poses = sorted({parse_sample_id(i)[0] for i in train_ds.sample_ids})
          try:
              keep = train_pose_subset(poses, cfg.train_pose_fraction)
          except SplitError as e:
              raise ConfigError(f"train_pose_fraction: {e}") from e
          train_ds = train_ds.restrict_poses(keep)

  and use `"train_ds": train_ds` in `s` (val / eval datasets unchanged, same order). This runs
  before `make_run_dir`, so a bad fraction leaves no run dir.
- `_setup`: `PoseHead(cfg.latent_dim, cfg.pose_head_hidden) if cfg.pose_weight > 0 else None`
  (comment: `# spec 018 FR-002 / 026 FR-002: ...`).
- `_train_and_evaluate`, right after `del pose`:

      train_fit = None
      if cfg.score_train_pose:  # spec 026 FR-003: the head on the run's own train images
          train_fit = {
              "samples": train["n"],
              "poses": int(train["pose_index"].unique().numel()),
              "pose_head": pose_head_scores(
                  model, head, stats, train["image"], train["joints_world"], cfg.batch_size
              ),
          }
          say(f"train fit ({train['n']}): head {train_fit['pose_head']['mpjpe_mm']:.1f} mm")

- `metrics["training"]`: after `"train_poses"`, add
  `**({"train_pose_fraction": cfg.train_pose_fraction} if cfg.train_pose_fraction < 1.0 else {})`
  (comment `# spec 026 FR-001`).
- `metrics["pose_head"]["hidden"]`: `list(head.hidden)` (was `list(POSE_HEAD_HIDDEN)`; drop the
  then-unused import if ruff says so).
- After the `if head is not None:` block that adds `metrics["pose_head"]`:
  `if train_fit is not None: metrics["train_fit"] = train_fit  # spec 026 FR-003`.

Bit-identity argument (FR-004): at the defaults `_setup` builds the same datasets and draws the
same parameters in the same order (`PoseHead(latent, (256, 256))` is the old call);
`train_epoch` is untouched; `metrics.json` gains no key. Rule R0 checks it on the real data.

## Configs (spec Q2)

Base: `configs/smpl_proc_v3/ae_l128_direct_e10_seed0.yaml` (`D0`). Each new file = `D0` with:
its three top comment lines replaced by the arm's two comment lines (below); `run_name`
changed; for Q50 / Q25 the `epochs` line changed (value and inline comment); every other
line byte-identical; then a block appended at the end of the file:

    # spec 026 (specs/026-pose-limit/): pose-limit keys (defaults = the pre-026 trainer)
    pose_head_hidden: [256, 256]           # spec 026 FR-002: pose head hidden widths (default [256, 256])
    train_pose_fraction: 1.0               # spec 026 FR-001: share of the train poses kept (nested, subset seed 0)
    score_train_pose: true                 # spec 026 FR-003: also score the head on the run's own train images

| File | Top comment | `run_name` | `epochs` line | Appended values |
|---|---|---|---|---|
| `ae_l128_direct_ref026.yaml` | `# spec 026 arm R: reference rerun of 025 arm D seed 0 under the 026 code (rule R0).` / `# Identical to ae_l128_direct_e10_seed0.yaml plus the spec 026 keys at their defaults and the train fit.` | `ae-l128-direct-ref026-smpl_proc_v3` | unchanged | `[256, 256]`, `1.0`, `true` |
| `ae_l128_direct_poses50.yaml` | `# spec 026 arm Q50: arm D on 50 % of the train poses (3,200), 20 epochs = 8,000 steps as R.` / `# Otherwise identical to ae_l128_direct_ref026.yaml.` | `ae-l128-direct-poses50-smpl_proc_v3` | `epochs: 20                             # spec 026: equal steps (20 x 400 = 8000, cosine horizon 8000)` | `[256, 256]`, `0.5`, `true` |
| `ae_l128_direct_head1024x3.yaml` | `# spec 026 arm H: arm D with a larger pose head (hidden 1024 x 1024 x 1024, 2,305,096 parameters).` / `# Otherwise identical to ae_l128_direct_ref026.yaml.` | `ae-l128-direct-head1024x3-smpl_proc_v3` | unchanged | `[1024, 1024, 1024]`, `1.0`, `true` |
| `ae_l128_direct_poses25.yaml` | `# spec 026 arm Q25: arm D on 25 % of the train poses (1,600), 40 epochs = 8,000 steps as R.` / `# Otherwise identical to ae_l128_direct_ref026.yaml.` | `ae-l128-direct-poses25-smpl_proc_v3` | `epochs: 40                             # spec 026: equal steps (40 x 200 = 8000, cosine horizon 8000)` | `[256, 256]`, `0.25`, `true` |

Keep the column alignment of `D0` (inline comments start at column 40). Values written exactly
as shown (`train_pose_fraction: 0.5`, `0.25`, `1.0`; `pose_head_hidden: [1024, 1024, 1024]`).

Steps: train = 6,400 poses × 8 views = 51,200 images, batch 64. R / H: 800 steps × 10. Q50:
3,200 × 8 / 64 = 400 × 20. Q25: 1,600 × 8 / 64 = 200 × 40. All 8,000.

Glob safety: none of `ae-l128-direct-ref026-smpl_proc_v3`, `…-poses50-…`, `…-head1024x3-…`,
`…-poses25-…` followed by `-2026` is a prefix of another run name (025's are
`ae-l128-direct-e10-seed{0,1,2}-smpl_proc_v3`).

## Queue (`docs/campaign-scripts/limit026_queue.sh`; full text, POSIX `sh`)

    #!/bin/sh
    # Spec 026 pose limit (specs/026-pose-limit/): four arm-D runs (plain AE, pose weight 10000, final
    # weights, seed 0, 8000 optimizer steps each, train fit scored): R (rerun of 025 D seed 0 under the
    # 026 code), Q50 (50 % of the train poses, 20 epochs), H (pose head 1024 x 3), Q25 (25 %, 40 epochs).
    # About 236-272 min in all: three (at most four) tracked tasks.
    # Run as ONE tracked background task (timeout 2 h); keep the session active.
    # Copy to data/limit026_queue.sh; run: sh data/limit026_queue.sh >> data/limit026_queue.log 2>&1
    # Idempotent: finished arms are skipped, unfinished ones resume from checkpoint.pt; a run dir killed
    # before its first checkpoint is moved to runs/stale026/ and restarted fresh (spec 026 FR-005).
    # Terminal lines: the final "DONE" line with the QUEUE prefix (last line), QUEUE_INCOMPLETE, MEMORY_STOP.
    # No sampling, no probe, no round trip, no watchdog.
    cd /home/user/strike-a-pose
    mkdir -p data
    exec 9> data/smpl_queue.lock
    flock -n 9 || { echo "[$(date -u +%H:%M:%S)] another queue holds the lock; exiting"; exit 0; }
    U="uv run --locked"
    MEM_NEED_MB=8192   # spec 026 Q6: peak RSS of an arm ~6.1 GB + 2 GB headroom (15 GB machine, shared)
    c=configs/smpl_proc_v3
    R=ae-l128-direct-ref026-smpl_proc_v3
    Q50=ae-l128-direct-poses50-smpl_proc_v3
    H=ae-l128-direct-head1024x3-smpl_proc_v3
    Q25=ae-l128-direct-poses25-smpl_proc_v3
    REF_RUN=docs/results/025-direct-regression/ae-l128-direct-e10-seed0-smpl_proc_v3-20261219T231459Z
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
    train() {  # $1 config, $2 run_name prefix
      d=$(latest "$2")
      if [ -n "$d" ] && [ -f "$d/aborted.json" ]; then log "ABORTED $d (see aborted.json); skipping"; return 0; fi
      if [ -n "$d" ] && [ -f "$d/metrics.json" ]; then return 0; fi
      if [ -n "$d" ] && [ ! -f "$d/checkpoint.pt" ]; then
        # spec 026 FR-005 (025 defect): killed before its first checkpoint (e.g. the 2-hour task cap):
        # nothing to resume and not an OOM, so move it aside and start fresh
        mkdir -p runs/stale026 && mv "$d" runs/stale026/ && log "STALE $d had no checkpoint.pt; moved to runs/stale026/; starting fresh (not counted as OOM)"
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
    # preflight (spec 026 FR-005): every check before any compute
    memcheck "the preflight"
    ps -eo cmd | grep -q "[s]trike-a-pose-train" && { log "QUEUE_INCOMPLETE: a strike-a-pose-train process is already running (one owner per heavy job)"; exit 1; }
    [ -f data/generated/smpl_proc_v3/manifest.json ] && grep -q '"complete": true' data/generated/smpl_proc_v3/manifest.json && [ -f splits/smpl_proc_v3.json ] || { log "QUEUE_INCOMPLETE: smpl_proc_v3 data incomplete or split missing (finish the regeneration first)"; exit 1; }
    $U python -c "import json,sys;from strike_a_pose.data import manifest_content_sha256 as h;from strike_a_pose.datagen.io import load_manifest as m;s=json.load(open('splits/smpl_proc_v3.json'))['manifest_content_sha256'];sys.exit(0 if h(m('data/generated/smpl_proc_v3'))==s=='$CONTENT_SHA' else 1)" >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: regenerated smpl_proc_v3 manifest content != split pin $CONTENT_SHA"; exit 1; }
    grep -q ANCHOR_OK data/headz022_anchor.ok 2>/dev/null || { log "QUEUE_INCOMPLETE: environment anchor not passed (runbook step 5)"; exit 1; }
    $U python - >/dev/null 2>&1 <<'EOF' || { log "QUEUE_INCOMPLETE: slice 026 configs missing or wrong (block B first)"; exit 1; }
    import sys
    from strike_a_pose.train.config import load_config
    want = {"ref026": (10, 1.0, (256, 256)), "poses50": (20, 0.5, (256, 256)),
            "head1024x3": (10, 1.0, (1024, 1024, 1024)), "poses25": (40, 0.25, (256, 256))}
    ok = True
    for k, w in want.items():
        a = load_config(f"configs/smpl_proc_v3/ae_l128_direct_{k}.yaml")
        ok = ok and (a.epochs, a.train_pose_fraction, a.pose_head_hidden) == w
        ok = ok and a.seed == 0 and a.variational is False and a.pose_weight == 10000.0
        ok = ok and a.select_weights == "final" and a.score_train_pose is True
    sys.exit(0 if ok else 1)
    EOF
    git diff --quiet HEAD -- src/ uv.lock pyproject.toml || { log "QUEUE_INCOMPLETE: src/ or lock files dirty (commit or stash first)"; exit 1; }
    # spec 026 Q4: dependencies unchanged since the recorded runs; training code changed (rule R0 checks it)
    git diff --quiet c5d962c HEAD -- uv.lock pyproject.toml || { log "QUEUE_INCOMPLETE: uv.lock or pyproject.toml changed since c5d962c (spec 026 Q4)"; exit 1; }
    log "training code changed since c5d962c (slice 026 keys; arm R checks reproduction):"
    git diff --stat c5d962c HEAD -- src/
    [ -f "$REF_RUN/metrics.json" ] || { log "QUEUE_INCOMPLETE: reference record $REF_RUN missing"; exit 1; }
    [ -f assets/smpl/SMPL_NEUTRAL.npz ] || { log "QUEUE_INCOMPLETE: SMPL model file missing"; exit 1; }
    done_one() { d=$(latest $1); [ -n "$d" ] && { [ -f "$d/aborted.json" ] || [ -f "$d/metrics.json" ]; }; }
    pending() { for p in $R $Q50 $H $Q25; do done_one $p || return 0; done; return 1; }
    pass=0
    while [ $pass -lt 2 ]; do
    pass=$((pass+1)); log "pass $pass"
    train $c/ae_l128_direct_ref026.yaml $R
    d=$(latest $R); [ -n "$d" ] && [ -f "$d/run_info.json" ] && peak "$d"
    train $c/ae_l128_direct_poses50.yaml $Q50
    d=$(latest $Q50); [ -n "$d" ] && [ -f "$d/run_info.json" ] && peak "$d"
    train $c/ae_l128_direct_head1024x3.yaml $H
    d=$(latest $H); [ -n "$d" ] && [ -f "$d/run_info.json" ] && peak "$d"
    train $c/ae_l128_direct_poses25.yaml $Q25
    d=$(latest $Q25); [ -n "$d" ] && [ -f "$d/run_info.json" ] && peak "$d"
    pending || break
    done
    pending && { log "QUEUE_INCOMPLETE after $pass passes (see exit lines)"; exit 1; }
    log "QUEUE_DONE"

Notes for the implementer: the heredoc body lines and `EOF` start at column 0 in the real file
(the 4-space indent above is Markdown only). Keep `QUEUE_DONE` exactly once as `log
"QUEUE_DONE"` and as the last line.

Run (lead's run agent only, one owner): `cp docs/campaign-scripts/limit026_queue.sh data/`,
then ONE tracked background Bash command, `run_in_background: true`, `timeout: 7200000`:

    cd /home/user/strike-a-pose && sh data/limit026_queue.sh >> data/limit026_queue.log 2>&1

Before each launch: `free -m` (available ≥ 8,192 MB), `flock -n data/smpl_queue.lock true`
(exit 0), `git status --short` empty, no `strike-a-pose-train` process
(`ps -eo pid,lstart,cmd | grep [s]trike-a-pose`). When a task ends without `QUEUE_DONE`
(time cap, or `QUEUE_INCOMPLETE … after 2 passes`), start the same command again in a new
tracked task. A `STALE` line is expected after a task cap hit before a first checkpoint. A
`QUEUE_INCOMPLETE: MemAvailable …` line means another job (slice 027) holds memory: tell the
lead and relaunch once it is free. At most four tasks; on `MEMORY_STOP` or a fourth task
without `QUEUE_DONE`, stop and report to the lead.

## Time

Measured (025 arm D): epoch ≈ 325–333 s at 800 steps (train steps + one val-loss pass over
6,400 images + checkpoint), run wall ≈ 3,430–3,500 s, data load ≈ 80–120 s. The per-epoch
overhead outside the train steps is not measured separately; estimate 12–47 s.

| Arm | Train | + eval, load, train fit | Total |
|---|---|---|---|
| R | 10 × ≈ 325 s | ≈ 6 min | ≈ 60 min |
| Q50 | 20 × (≈ 140–156 s + 12–47 s) | ≈ 5 min | ≈ 56–68 min |
| H | 10 × ≈ 325 s (the head is < 3 % of the multiply-adds) | ≈ 6 min | ≈ 60 min |
| Q25 | 40 × (≈ 70–78 s + 12–47 s) | ≈ 5 min | ≈ 60–84 min |

Total ≈ 236–272 min: task 1 ≈ R + most of Q50, task 2 ≈ rest of Q50 + H + part of Q25, task 3
the rest. CPU work of slice 027 running at the same time lengthens this; it does not change
the numbers.

## Results

Copy per train run `config.yaml history.csv metrics.json recon_val.png run_info.json` into
`docs/results/026-pose-limit/` (never `.pt`). Numbers:

    uv run --locked python - <<'EOF'
    import csv, glob, json
    R = "docs/results/026-pose-limit"
    D = {0: "docs/results/025-direct-regression/ae-l128-direct-e10-seed0-smpl_proc_v3-20261219T231459Z",
         1: "docs/results/025-direct-regression/ae-l128-direct-e10-seed1-smpl_proc_v3-20261220T001250Z",
         2: "docs/results/025-direct-regression/ae-l128-direct-e10-seed2-smpl_proc_v3-20261220T021236Z"}
    ARMS = {"R": "ae-l128-direct-ref026", "Q50": "ae-l128-direct-poses50",
            "H": "ae-l128-direct-head1024x3", "Q25": "ae-l128-direct-poses25"}
    M, U = 4.2, 2.09
    one = lambda p: (sorted(glob.glob(p)) or [None])[-1]
    hist = lambda d: [{k: v for k, v in r.items() if k != "epoch_s"} for r in csv.DictReader(open(d + "/history.csv"))]
    def row(d):
        if d is None or not glob.glob(d + "/metrics.json"):
            return None
        m = json.load(open(d + "/metrics.json"))
        h = list(csv.DictReader(open(d + "/history.csv")))
        sp, tf = m["splits"], m.get("train_fit")
        return {"test": sp["test"]["pose_head"]["mpjpe_mm"], "val": sp["val"]["pose_head"]["mpjpe_mm"],
                "train_fit": tf["pose_head"]["mpjpe_mm"] if tf else None,
                "train_fit_n": (tf["samples"], tf["poses"]) if tf else None,
                "epochs": m["training"]["epochs"], "steps": m["training"]["steps"],
                "train_poses": m["training"]["train_poses"], "train_samples": m["training"]["train_samples"],
                "hidden": m["pose_head"]["hidden"], "head_params": m["pose_head"]["parameters"],
                "weights": m["selection"]["weights"], "epoch": m["selection"]["epoch"],
                "final_train_pose": float(h[-1]["train_pose"]),
                "epoch_s": sum(float(r["epoch_s"]) for r in h) / len(h)}
    rd = {s: row(d) for s, d in D.items()}
    dirs = {k: one(f"{R}/{v}-smpl_proc_v3-2026*") for k, v in ARMS.items()}
    ra = {k: row(d) for k, d in dirs.items()}
    for k, v in [(f"D{s}", r) for s, r in rd.items()] + list(ra.items()):
        print(k, v)
    dbar = sum(r["test"] for r in rd.values()) / 3
    print("D mean", dbar, "(pre-registered 78.9645)")
    r = ra["R"]
    if r is None:
        ref, label = dbar, "provisional (reference not rerun)"
        print("R0 INCOMPLETE")
    else:
        diff = r["test"] - rd[0]["test"]
        exact = (hist(dirs["R"]) == hist(D[0]) and r["test"] == rd[0]["test"] and r["val"] == rd[0]["val"])
        if abs(diff) <= 1.0:
            ref, label = dbar, ""
            print("R0 REPRODUCED", "R - D0", diff, "exact", exact)
        else:
            ref, label = r["test"], "provisional (code change not verified)"
            print("R0 NOT_REPRODUCED", "R - D0", diff, "exact", exact)
    print("ref", ref, label)
    if ra["Q50"] is None:
        print("S1 INCOMPLETE")
    else:
        d50 = ra["Q50"]["test"] - ref
        print("S1", "POSES_MATTER" if d50 >= M else "POSES_DO_NOT" if d50 <= U else "UNCLEAR", "delta50", d50, label)
    if ra["H"] is None:
        print("S2 INCOMPLETE")
    else:
        dh = ra["H"]["test"] - ref
        v = "HEAD_MATTERS" if dh <= -M else "HEAD_DOES_NOT" if dh >= -U else "UNCLEAR"
        print("S2", v, "deltaH", dh, "(larger head trains worse)" if dh >= M else "", label)
    if ra["Q50"] is not None and ra["Q25"] is not None:
        d50, d25 = ra["Q50"]["test"] - ref, ra["Q25"]["test"] - ref
        if d50 > 0 and d25 > d50:
            rho = d50 / (d25 - d50)
            print("D1 delta25", d25, "rho", rho, "predicted gain at 12,800 poses", d50 * rho)
        else:
            print("D1 delta25", d25, "not estimable")
    for k, x in ra.items():
        if x is not None and x["train_fit"] is not None:
            print("D2", k, "gap test - train fit", x["test"] - x["train_fit"])
    EOF

Also confirm: every arm's `metrics.json` has `selection.weights` final at its last epoch
(10 / 20 / 10 / 40), `training.steps == 8000`, `train_poses` 6,400 / 3,200 / 6,400 / 1,600
(`training.train_pose_fraction` 0.5 / 0.25 present only for Q50 / Q25), `pose_head.hidden`
`[256, 256]` except H `[1024, 1024, 1024]` (parameters 117,320 / 2,305,096), `train_fit`
present with `samples` = the run's train samples; each `run_info.json` has git dirty false at
the block-B commit. Report the measured mean `epoch_s`, train wall, run wall and peak RSS per
arm, the tasks used and any `STALE` / `QUEUE_INCOMPLETE` line.

README in the style of `docs/results/025-direct-regression/README.md`: verdict lines (R0, S1,
S2 with the numbers and any provisional label), main table (D seeds 0 / 1 / 2 and mean, R,
Q50, H, Q25: train poses, epochs, steps, test head, val head, train fit, gap g, final
train_pose, Δ vs ref), D1 and D2 lines, the decision-table row that fires (copied from the
spec), what the outcome implies for suspects 3–5 (copied from the spec), checks, run log,
limits (spec list, verbatim in substance), expectation vs outcome, **ELI5**.

## Conflicts

The 027 worktree (`/home/user/sap-fp`) is not touched. `specs/roadmap.md`,
`docs/reference/results-ledger.md` and `docs/HANDOFF-2026-12-10.md` change only in block C,
appended in the named places.
