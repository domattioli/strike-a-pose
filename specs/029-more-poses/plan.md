# Implementation Plan: More poses

Spec: [spec.md](spec.md). Branch `029-more-poses` from `028-schedule-ambiguity` (`9c9ece1`).
One new data module with two `strike-a-pose-data` subcommands, a cross-dataset option for
`pose-errors` (no training-code change), two configs, one queue, three test files, then results.

## Files

| File | New | Content |
|---|---|---|
| `src/strike_a_pose/data/superset.py` | yes | superset split and superset check (below) |
| `src/strike_a_pose/datagen/cli.py` | edit | subcommands `extend-split`, `check-superset` |
| `src/strike_a_pose/eval/pose_errors.py` | edit | keyword arguments `dataset_dir`, `split_file` (cross-dataset scoring) |
| `src/strike_a_pose/eval/cli.py` | edit | `pose-errors --dataset-dir --split-file` |
| `tests/test_superset.py` | yes | code tests (tasks T010) |
| `tests/test_pose_errors_cross.py` | yes | code tests (tasks T011) |
| `tests/test_poses029_files.py` | yes | config and queue file tests (tasks T020) |
| `configs/smpl_proc_v4/generate.yaml` | yes | dataset `smpl_proc_v4` |
| `configs/smpl_proc_v4/ae_l128_direct_p24.yaml` | yes | arm P24 |
| `docs/campaign-scripts/poses029_queue.sh` | yes | queue (full text below) |
| `splits/smpl_proc_v4.json` | yes, block C | written by the queue, committed with the results |
| `docs/results/029-more-poses/` | yes, block C | records + README after the run |

No other file under `src/`, `scripts/`, `configs/`, `tests/`, `splits/` or
`docs/campaign-scripts/` changes. Never `src/strike_a_pose/train/`, `uv.lock`, `pyproject.toml`
(spec FR-004; guarded by `tests/test_fitted_prior.py::test_training_code_untouched` against
`d16a744`, by a new test and by the queue). No existing function in
`src/strike_a_pose/data/split.py` or `data/dataset.py` changes; do not add `superset` to
`data/__init__.py` (the CLI imports it lazily, so the trainer never loads it).

Why no training-code change is needed: the trainer takes `dataset_dir` and `split_file` from the
config; the loader checks the split's keys, content hash and pose coverage, not its `algorithm`
or `fractions` (`data/split.py` `load_split`, `check_split_for`). If block B finds that a change
under `train/` is truly needed anyway, stop and hand back to the lead: the fix must then be
opt-in with defaults bit-identical, and the 028 record re-reproduced before P24 runs by
retraining nothing but rescoring S30 through `pose-errors` on v3 (test 65.6568, train 43.8194,
exact) under the changed code.

## Code (spec FR-001..FR-003)

### `src/strike_a_pose/data/superset.py`

    """Superset datasets (spec 029): a split that keeps a base dataset's val and test poses and puts
    every new pose in train, and a check that the base samples inside the larger dataset are
    byte-identical (rule C0). Torch-free; not imported by ``strike_a_pose.data``."""

    from pathlib import Path

    from strike_a_pose.datagen.assets import sha256_file
    from strike_a_pose.datagen.io import load_manifest, read_json

    from .split import (
        SPLIT_VERSION, SPLITS, UNIT, SplitError, check_split_for, load_split,
        manifest_content_sha256, manifest_sha256, parse_sample_id,
    )  # fmt: skip

    SUPERSET_ALGORITHM = "superset-v1"
    SUPERSET_REPORT_VERSION = 1
    FREE_CONFIG_KEYS = ("dataset_name", "num_poses")  # spec 029 C0 (c): may differ
    SAME_KEYS = ("schema_version", "seed", "inputs", "skeleton", "cameras")  # must be equal


    def pose_counts(manifest: dict) -> dict[int, int]:
        """Samples per pose index of a manifest."""
        out: dict[int, int] = {}
        for s in manifest["samples"]:
            p, _ = parse_sample_id(s["id"])
            out[p] = out.get(p, 0) + 1
        return out


    def manifests_compatible(base: dict, other: dict) -> list[str]:
        """Why ``other`` would not render a pose as ``base`` does (spec 029 C0 (c)): ``config``
        must be equal except ``FREE_CONFIG_KEYS``, and every key in ``SAME_KEYS`` equal. Empty
        list: compatible."""
        errs = []
        bc = {k: v for k, v in base["config"].items() if k not in FREE_CONFIG_KEYS}
        oc = {k: v for k, v in other["config"].items() if k not in FREE_CONFIG_KEYS}
        for k in sorted(set(bc) | set(oc)):
            if bc.get(k) != oc.get(k):
                errs.append(f"config.{k} differs")
        for k in SAME_KEYS:
            if base.get(k) != other.get(k):
                errs.append(f"{k} differs")
        return errs


    def extend_split(base_split: dict, manifest: dict) -> dict:
        """Superset split of ``manifest`` (spec 029 Q3, algorithm ``superset-v1``): the base
        split's val and test poses unchanged, train = the base train poses plus every pose of
        ``manifest`` that is in no base split. ``split_version`` 2; ``seed`` copied from the base
        (the seed of the base permutation); ``fractions`` the actual pose shares. Raises
        ``SplitError`` when a base pose is not in ``manifest`` or the manifest has no new pose."""
        counts = pose_counts(manifest)
        base = {k: [int(p) for p in base_split["poses"][k]] for k in SPLITS}
        base_all = {p for k in SPLITS for p in base[k]}
        missing = sorted(base_all - set(counts))
        if missing:
            raise SplitError(f"{len(missing)} base pose(s) not in the dataset, e.g. {missing[:5]}")
        new = sorted(set(counts) - base_all)
        if not new:
            raise SplitError("the dataset has no pose outside the base split")
        assigned = {"train": sorted(base["train"] + new), "val": sorted(base["val"]),
                    "test": sorted(base["test"])}  # fmt: skip
        n = len(counts)
        return {
            "split_version": SPLIT_VERSION,
            "algorithm": SUPERSET_ALGORITHM,
            "unit": UNIT,
            "dataset_name": manifest["dataset_name"],
            "manifest_content_sha256": manifest_content_sha256(manifest),
            "manifest_code": dict(manifest["code"]),
            "seed": int(base_split["seed"]),
            "fractions": {k: len(assigned[k]) / n for k in SPLITS},
            "poses": assigned,
            "counts": {k: {"poses": len(v), "samples": sum(counts[p] for p in v)}
                       for k, v in assigned.items()},  # fmt: skip
        }

`superset_report(base_dir, base_split_path, dataset_dir, split_path) -> dict`, in this order:

1. `bm, m = load_manifest(base_dir), load_manifest(dataset_dir)`; `bs, s = load_split(base_split_path),
   load_split(split_path)`.
2. `split_problems` = `check_split_for(bs, manifest_sha256(base_dir), manifest_content_sha256(bm),
   pose_counts(bm))` prefixed `"base: "`, plus the same for `s` and `m` prefixed `"extended: "`.
3. `manifest_problems = manifests_compatible(bm, m)`.
4. `bp, mp = set(pose_counts(bm)), set(pose_counts(m))`; `new = sorted(mp - bp)`;
   `split_match = {"test": s["poses"]["test"] == bs["poses"]["test"], "val": … "val" …,
   "train": sorted(s["poses"]["train"]) == sorted(bs["poses"]["train"] + new),
   "base_poses_kept": bp <= mp, "new_poses": len(new), "new_first": new[0] if new else None,
   "new_last": new[-1] if new else None, "new_contiguous": new == list(range(new[0], new[-1] + 1))
   if new else False}`.
5. Samples. `by_id = {x["id"]: x for x in m["samples"]}`; `bck = read_json(Path(base_dir) /
   "checksums.json")`, `ck = read_json(Path(dataset_dir) / "checksums.json")`. For each split
   name of `SPLITS`: `ids` = the base manifest samples whose pose is in `bs["poses"][name]`;
   `deep = name in ("val", "test")`. Counter `{"compared": len(ids), "present": 0,
   "labels_equal": 0, "image_equal": 0, "mask_equal": 0, "files_hashed": deep}`. For each base
   sample `b` with `o = by_id.get(b["id"])` not None: `present += 1`; labels equal iff
   `o["labels_sha256"] == b["labels_sha256"]` and, when `deep`, `sha256_file` of both label
   files are equal; image (and mask) equal iff, when `deep`, `sha256_file(dataset_dir / o["image"])
   == sha256_file(base_dir / b["image"])`, else `ck.get(o["image"]) is not None and
   ck.get(o["image"]) == bck.get(b["image"])`.
6. `full(c) = c["compared"] == c["present"] == c["labels_equal"] == c["image_equal"] ==
   c["mask_equal"] and c["compared"] > 0` (for val: `> 0` is required too; v3 val has 6,400).
   `common_test = not split_problems and not manifest_problems and split_match["test"] and
   split_match["val"] and split_match["train"] and split_match["base_poses_kept"] and
   full(samples["test"]) and full(samples["val"])`; `superset = common_test and
   full(samples["train"])`.
7. Return `{"superset_report_version": 1, "base": {"dataset_dir": str(base_dir), "dataset_name":
   bm["dataset_name"], "manifest_content_sha256": manifest_content_sha256(bm), "split_file":
   str(base_split_path), "split_sha256": sha256_file(base_split_path)}, "extended": {the same
   for dataset_dir / split_path}, "manifest_problems": …, "split_problems": …, "split_match": …,
   "samples": …, "common_test": common_test, "superset": superset, "c0": "COMMON" if common_test
   else "NOT_COMMON"}`.

### `src/strike_a_pose/datagen/cli.py`

After the `split` parser:

    es = sub.add_parser(
        "extend-split", help="write a superset split: base val/test kept, new poses to train (spec 029)"
    )
    es.add_argument("dataset_dir")
    es.add_argument("--base-split", required=True, help="split file of the base dataset")
    es.add_argument("--out", required=True, help="split file to write (commit under splits/)")
    es.add_argument("--overwrite", action="store_true")
    cs = sub.add_parser(
        "check-superset", help="check a superset dataset against its base (spec 029 rule C0)"
    )
    cs.add_argument("--base-dir", required=True)
    cs.add_argument("--base-split", required=True)
    cs.add_argument("--dir", required=True)
    cs.add_argument("--split", required=True)
    cs.add_argument("--out", required=True, help="JSON report to write")
    cs.add_argument("--overwrite", action="store_true")

Dispatch `if a.cmd == "extend-split": return _extend_split(a)` and `if a.cmd ==
"check-superset": return _check_superset(a)` next to the `split` dispatch.

`_extend_split(a)`: as `_split` (validate the dataset first: print the problems and return 1),
then `from strike_a_pose.data.split import SPLITS, SplitError, load_split, write_split` and
`from strike_a_pose.data.superset import extend_split`; `split = extend_split(load_split(a.base_split),
load_manifest(a.dataset_dir))`; `write_split(split, a.out, overwrite=a.overwrite)`. `SplitError`
→ `split error: …`, `EXIT_CONFIG`; `FileExistsError` → `EXIT_EXISTS`. Print as `_split` plus
`f" (algorithm superset-v1, base {a.base_split})"`.

`_check_superset(a)`: `out = Path(a.out)`; existing and not `--overwrite` → `error: … exists`,
`EXIT_EXISTS`. `report = superset_report(a.base_dir, a.base_split, a.dir, a.split)`
(`SplitError`, `OSError` or `ValueError` → `error: …`, return 1); `out.parent.mkdir(parents=True,
exist_ok=True)`; `write_json(out, report)` (from `.io`); print
`f"C0 {report['c0']}; superset {report['superset']}"` and one line per split with its counter.
Return 0 whatever the verdict (the queue reads the file).

### `src/strike_a_pose/eval/pose_errors.py`

- Imports: add `from strike_a_pose.data.split import load_split as read_split_file` and
  `from strike_a_pose.data.superset import manifests_compatible`. (`load_split` stays the
  trainer's; the 028 tests monkeypatch `strike_a_pose.eval.pose_errors.load_split`.)
- `run_pose_errors(…, log=None, dataset_dir: str | Path | None = None, split_file: str | Path |
  None = None)`; docstring adds: "With ``dataset_dir`` and ``split_file`` (spec 029 FR-003) the
  run is scored on that dataset's split instead of its own; the dataset must render as the run's
  (``data.superset.manifests_compatible``); a split's ``recorded_mm`` applies only when its pose
  list is identical in both split files."
- After the split checks and `load_scored_run`: `cross = dataset_dir is not None`; if exactly
  one of `dataset_dir`, `split_file` is None → `ConfigError("dataset_dir and split_file go
  together (spec 029)")` (checked before `load_scored_run`, nothing created).
- Without `cross`: the existing code, byte for byte in behaviour (same datasets, same check, same
  `config.yaml` keys, same `pose_errors.json` keys).
- With `cross`:

      run_ds = PoseImageDataset(cfg.dataset_dir)
      if run_ds.manifest_sha256 != metrics["dataset"]["manifest_sha256"]:
          raise DatasetError("dataset manifest differs from the run's (regenerated since the run?)")
      datasets = {s: PoseImageDataset(dataset_dir, split=s, split_file=split_file) for s in splits}
      ds0 = datasets[splits[0]]
      problems = manifests_compatible(run_ds.manifest, ds0.manifest)
      if problems:
          raise ConfigError(f"{dataset_dir} does not render as the run's dataset: {problems[:3]}")
      own, other = read_split_file(cfg.split_file), read_split_file(split_file)
      same = {s: own["poses"][s] == other["poses"][s] for s in splits}

  then the same `pose_source` / `camera_jitter` / empty-split checks on `ds0`.
- `config.yaml` with `cross`: add `"dataset_dir": str(dataset_dir), "split_file": str(split_file)`.
- Per split with `cross`: `rec = recorded_mm(metrics, s) if same[s] else None`, and
  `r["same_poses_as_run"] = same[s]`.
- `record["dataset"]` describes the scored dataset (with `cross`: `ds0`'s name and raw manifest
  hash and `sha256_file(Path(split_file))`); with `cross` add `record["cross"] = {"run_dataset":
  run_ds.manifest["dataset_name"], "run_manifest_sha256": run_ds.manifest_sha256,
  "run_split_file_sha256": sha256_file(Path(cfg.split_file)), "same_poses": same}`.
- `POSE_ERRORS_VERSION` stays 1 (keys are only added under `cross`).

### `src/strike_a_pose/eval/cli.py`

In the `pose-errors` parser:

    e.add_argument("--dataset-dir", default=None, help="score on this dataset (with --split-file; spec 029)")
    e.add_argument("--split-file", default=None, help="split file of --dataset-dir (spec 029)")

Pass `dataset_dir=a.dataset_dir, split_file=a.split_file` to `run_pose_errors`. After the
per-split lines, when `"cross" in report`: print `f"  cross: run dataset
{report['cross']['run_dataset']}, same poses {report['cross']['same_poses']}"`. Help line of the
subparser unchanged. Wrap for ruff.

## Configs (spec Q2, Q5)

`configs/smpl_proc_v4/generate.yaml` (full text; data lines byte-identical to the v3 file except
the two named):

    # smpl_proc_v4 = smpl_proc_v3 with 14,400 poses (spec 029; config-only). Same seed (0): the
    # procedural sampler draws pose by pose from one stream, so poses 0-7999 are v3's poses and
    # 8000-14399 are new. Run: strike-a-pose-data generate --config configs/smpl_proc_v4/generate.yaml --seed 0
    # Split: strike-a-pose-data extend-split (v3's val and test kept, every new pose to train; spec 029).
    dataset_name: smpl_proc_v4
    output_root: data/generated
    smpl_model_path: assets/smpl/SMPL_NEUTRAL.npz
    pose_source: procedural
    num_poses: 14400                 # spec 029: v3's 8,000 + 6,400 new, all new ones to train (12,800 train = 2x v3)
    num_betas: 10
    image: {height: 256, width: 192}
    camera_ring: {count: 8, distance_m: 3.5, height_m: 0.0, focal_px: 320.0}

`configs/smpl_proc_v4/ae_l128_direct_p24.yaml` = `configs/smpl_proc_v3/ae_l128_direct_e30.yaml`
with its two top comment lines replaced by

    # spec 029 arm P24: arm D recipe (as ae_l128_direct_e30.yaml, arm S30) on smpl_proc_v4: 12,800 train
    # poses (2x), 15 epochs = 24,000 optimizer steps as S30, cosine LR to 0 over them; seed 0, train fit scored.

and these four lines (inline comments at column 40 as in the base file):

    run_name: ae-l128-direct-p24-smpl_proc_v4
    dataset_dir: data/generated/smpl_proc_v4
    split_file: splits/smpl_proc_v4.json
    epochs: 15                             # spec 029: equal steps with S30 (15 x 1600 = 24000, cosine horizon 24000)

Every other line byte-identical (all other comments, `early_stop: null` with its 026 comment,
the appended spec 026 block).

Steps: 12,800 poses × 8 views = 102,400 images / 64 = 1,600 per epoch; × 15 = 24,000 (S30: 800
× 30 = 24,000). Glob safety: `ae-l128-direct-p24-smpl_proc_v4`, `pose-errors-e30-on-v4`,
`pose-errors-p24`, `pose-errors-p24-on-v3`, each followed by `-2026`, are not a prefix of any
other run name (028's `pose-errors-e30`, `pose-errors-ref026`, the arm D names), nor the
reverse.

## Queue (`docs/campaign-scripts/poses029_queue.sh`; full text, POSIX `sh`)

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

Notes for the implementer: the heredoc body lines and `EOF` start at column 0 in the real file
(the 4-space indent above is Markdown only). Keep `QUEUE_DONE` exactly once, as `log
"QUEUE_DONE"`, on the last line. `splits/smpl_proc_v4.json` is untracked while the queue runs;
`git diff --quiet HEAD -- … configs/` ignores untracked files, and `git_info()` reports `dirty`
from tracked files only, so P24's `run_info.json` stays clean. With S30's checkpoint gone,
`errors $S $PES …` logs `skip` and `pending` treats the step as done.

## Time

Measured: v3 generation 18.7 min for 8,000 poses (`data/generated/smpl_proc_v3/run_info.json`);
S30 mean epoch 375.7 s for 800 steps (range about 320–440 s), Q50 / Q25 about 173 / 100 s for
400 / 200 steps (val pass ≈ 27 s, 0.36–0.44 s per step); dataset load ≈ 2 min for 51,200 + 6,400
images; 028 analyses 139–191 s for test + train (51,200).

| Step | Estimate |
|---|---|
| Preflight | ≈ 2 min |
| Generation of v4 (14,400 poses) | ≈ 34 min |
| extend-split, with validation of 115,200 samples | ≈ 5–10 min |
| check-superset (38,400 files of 12,800 val and test samples hashed in each dataset, JSON compare of 51,200 train entries) | ≈ 2 min |
| S30 on v4 (test + val) | ≈ 1 min |
| S30 on v3, regression check (test + train 51,200; lead ruling 9) | ≈ 3 min |
| P24: load ≈ 4 min, 15 × ≈ 610–730 s, train fit (102,400) + scoring + baselines ≈ 10 min | ≈ 166–197 min |
| P24 own analysis (test + train 102,400) | ≈ 5 min |
| P24 on v3 (test + val + train 51,200) | ≈ 4 min |
| Total | ≈ 219–255 min (3.7–4.3 h) |

Task 1: preflight, data stage (≈ 45–50 min), S30 on v4, P24 load and epochs 1 to about 5 (the
cap cuts epoch 6 part-way; up to one epoch, ≈ 12 min, is lost). Task 2: reload ≈ 4 min, epochs
about 6 to 14. Task 3: epoch 15, scoring, the two P24 analyses (≈ 30–40 min). Three tasks
expected; four if the epochs run at the slow end or anything shares the cores; at most four.
After a container rebuild, runbook steps 2–5 come first in a task of their own (≈ 50 min, no
queue), so at most five in all.

## Run (block C; lead's run agent only, one owner)

`cp docs/campaign-scripts/poses029_queue.sh data/`, then ONE tracked background Bash command,
`run_in_background: true`, `timeout: 7200000`:

    cd /home/user/strike-a-pose && sh data/poses029_queue.sh >> data/poses029_queue.log 2>&1

Before each launch: `free -m` (available ≥ 10,752 MB), `df -h .`, `flock -n data/smpl_queue.lock
true` (exit 0), `git status --short` lists nothing but `splits/smpl_proc_v4.json` (after the data
stage), no `strike-a-pose-train` / `-eval` / `-data` process (`ps -eo pid,lstart,cmd | grep
[s]trike-a-pose`). Run nothing else while the queue runs: no tests, no other job. When a task ends
without `QUEUE_DONE`, start the same command again in a new tracked task, at once. A
`QUEUE_INCOMPLETE: C0 NOT_COMMON` line: stop and report to the lead with `data/superset029.json`;
only the lead writes `data/superset029.override`. A `QUEUE_INCOMPLETE: MemAvailable …` line:
another job holds memory; tell the lead. At most four tasks; on `MEMORY_STOP` or a fourth task
without `QUEUE_DONE`, stop and report to the lead.

Container rebuilt (no `data/` or no `runs/`): runbook steps 2–5 first (branch, SMPL file, v3
dataset + content hash, anchor), then the same command. S30's checkpoint will then be gone: the
S30 cross run is skipped and logged; nothing is retrained for it.

## Results

Copy into `docs/results/029-more-poses/` (never `.pt`): P24 `config.yaml history.csv
metrics.json recon_val.png run_info.json`; per analysis run `config.yaml run_info.json
pose_errors.json`; `data/superset029.json` as `superset_check.json`. Stage
`splits/smpl_proc_v4.json` for the results commit. Numbers:

    uv run --locked python - <<'EOF'
    import csv, glob, hashlib, json
    R29 = "docs/results/029-more-poses"
    S_REC = "docs/results/028-schedule-ambiguity/ae-l128-direct-e30-smpl_proc_v3-20261220T112428Z"
    S_PE = "docs/results/028-schedule-ambiguity/pose-errors-e30-20261220T144400Z"
    M, U, FORECAST = 4.2, 2.09, -2.5
    S_TEST, S_VAL, S_FIT = 65.6568, 67.8919, 43.8194
    G_S = S_TEST - S_FIT
    one = lambda p: (sorted(glob.glob(p)) or [None])[-1]
    def band(v, hi, lo, up, down):
        return up if v >= hi else down if v <= lo else "UNCLEAR"
    def row(d):
        if d is None or not glob.glob(d + "/metrics.json"):
            return None
        m = json.load(open(d + "/metrics.json"))
        h = list(csv.DictReader(open(d + "/history.csv")))
        tf = m.get("train_fit")
        return {"test": m["splits"]["test"]["pose_head"]["mpjpe_mm"],
                "val": m["splits"]["val"]["pose_head"]["mpjpe_mm"],
                "train_fit": tf["pose_head"]["mpjpe_mm"] if tf else None,
                "fit_samples": tf["samples"] if tf else None,
                "epochs": m["training"]["epochs"], "steps": m["training"]["steps"],
                "train_poses": m["training"]["train_poses"], "split_sha": m["dataset"]["split_file_sha256"],
                "weights": m["selection"]["weights"], "epoch": m["selection"]["epoch"],
                "train_pose": [float(r["train_pose"]) for r in h], "lr": [float(r["lr"]) for r in h],
                "epoch_s": sum(float(r["epoch_s"]) for r in h) / len(h)}
    s = row(S_REC)
    assert (s["test"], s["val"], s["train_fit"], s["steps"]) == (S_TEST, S_VAL, S_FIT, 24000)
    c0 = json.load(open(f"{R29}/superset_check.json"))
    C0 = c0["c0"]
    print("C0", C0, "SUPERSET", c0["superset"], "manifest problems", c0["manifest_problems"],
          "split problems", c0["split_problems"], "split match", c0["split_match"])
    for k, v in c0["samples"].items():
        print("  samples", k, v)
    p_dir = one(f"{R29}/ae-l128-direct-p24-smpl_proc_v4-2026*")
    p = row(p_dir)
    print("P24", p_dir, {k: v for k, v in (p or {}).items() if k not in ("train_pose", "lr")})
    if p is not None:
        sha = hashlib.sha256(open("splits/smpl_proc_v4.json", "rb").read()).hexdigest()
        print("split file sha matches P24 record:", sha == p["split_sha"])
    pe = {}
    for name in ("pose-errors-e30-on-v4", "pose-errors-p24", "pose-errors-p24-on-v3"):
        d = one(f"{R29}/{name}-2026*")
        pe[name] = json.load(open(d + "/pose_errors.json")) if d else None
        if d is None:
            print("X0", name, "not checked (missing)")
            continue
        x = pe[name]
        print("X0", name, x["verdicts"]["A0"], "source", x["source"]["run_name"], "cross", x.get("cross"))
        for sp, r in x["splits"].items():
            print("   ", sp, r["samples"], "plain", r["plain_mm"], "recorded", r["recorded_mm"],
                  "exact", r["a0_exact"], "same poses", r.get("same_poses_as_run"))
    cross_bad = [n for n in ("pose-errors-e30-on-v4", "pose-errors-p24-on-v3")
                 if pe[n] is not None and pe[n]["verdicts"]["A0"] != "REPRODUCED"]
    label = ("rescored (C0 NOT_COMMON)" if C0 != "COMMON"
             else "provisional (cross-scoring differs)" if cross_bad else "")
    V = G = "INCOMPLETE"
    if p is not None:
        test = p["test"] if C0 == "COMMON" else pe["pose-errors-p24-on-v3"]["splits"]["test"]["plain_mm"]
        dV = test - S_TEST
        V = band(-dV, M, U, "POSES_HELP", "POSES_DO_NOT")
        gP = test - p["train_fit"]
        dg = gP - G_S
        G = "GAP_NARROWS" if dg <= -M else "GAP_WIDENS" if dg >= M else "GAP_SIMILAR"
        print("V", V, label, "dV", dV, "(P24", test, "- S30", S_TEST, ")", "more poses hurt" if dV >= M else "")
        print("G", G, label, "g(P24)", gP, "g(S30)", G_S, "dg", dg)
        x3 = pe["pose-errors-p24-on-v3"]
        if x3 is not None and "train" in x3["splits"]:
            f3 = x3["splits"]["train"]["plain_mm"]
            n3, na = x3["splits"]["train"]["samples"], p["fit_samples"]
            d1 = f3 - S_FIT
            print("D1 fit on S30's 51,200 images", f3, "dfit3", d1,
                  "worse" if d1 >= M else "better" if d1 <= -M else "about the same",
                  "new-pose fit", (na * p["train_fit"] - n3 * f3) / (na - n3) if c0["superset"] else "not estimable (SUPERSET no)")
        print("D2 dV", dV, "vs 026 forecast", FORECAST)
        print("D4 val", p["val"], "minus S30", p["val"] - S_VAL, "final train_pose", p["train_pose"][-1], "vs S30", s["train_pose"][-1])
        print("D4 train_pose at equal steps (P24 epoch k vs S30 epoch 2k):",
              [(k + 1, p["train_pose"][k], s["train_pose"][2 * k + 1]) for k in range(len(p["train_pose"]))])
        print("lr equal at equal steps (P24 epoch k vs S30 epoch 2k):",
              all(abs(p["lr"][k] - s["lr"][2 * k + 1]) <= 1e-12 for k in range(len(p["lr"]))))
    s_pe = json.load(open(S_PE + "/pose_errors.json"))
    keys = ("plain_mm", "mirror_gain_mm", "flip_fraction", "view_spread_mm", "worst_view", "best_view",
            "axis_minus_diagonal_mm", "depth_excess_mm", "axis_oracle_gain_mm", "axis_rms_mm")
    if pe["pose-errors-p24"] is not None:
        for sp in ("test", "train"):
            a, b = pe["pose-errors-p24"]["splits"][sp], s_pe["splits"][sp]
            print("D3", sp, {k: (a[k], b[k]) for k in keys})
            top = sorted(a["by_joint"].items(), key=lambda kv: -kv[1])[:5]
            print("   P24 top joints", top)
            print("   joint change P24 - S30", {j: a["by_joint"][j] - b["by_joint"][j] for j in a["by_joint"]})
        print("D3 module labels (descriptive; A3 uncalibrated)", pe["pose-errors-p24"]["verdicts"])
    if V == "INCOMPLETE":
        nxt = "INCOMPLETE: relaunch the queue"
    elif V == "UNCLEAR":
        nxt = "UNCLEAR: add seed 1 of P24 and of S30"
    elif V == "POSES_HELP":
        nxt = "POSES_HELP + GAP_WIDENS: more poses again (v5)" if G == "GAP_WIDENS" else "POSES_HELP: long run on more poses (P48)"
    else:
        nxt = "POSES_DO_NOT + GAP_NARROWS: capacity at the long horizon" if G == "GAP_NARROWS" else "POSES_DO_NOT: back to the 028 fired row (VAE control at 24,000 steps)"
    print("decision row:", nxt, label)
    EOF

Also confirm: P24 `metrics.json` `selection.weights` final at epoch 15, `training.steps` 24,000,
`train_poses` 12,800, `train_samples` 102,400, `pose_head.hidden` [256, 256],
`train_fit.samples` 102,400, `dataset.name` smpl_proc_v4; `history.csv` last `lr` ≈ 0 and the
"lr equal at equal steps" line true (same per-step schedule as S30); `run_info.json` git dirty
false at the block-B commit; every `pose_errors.json` `complete: true`, source epoch = the run's
last epoch, `by_view` with 8 views; the cross runs' `same_poses` true for test and val and false
for train; `superset_check.json` `new_poses` 6,400, `new_first` 8000, `new_last` 14399. Report
generation wall, mean `epoch_s`, train wall, run wall and peak RSS of P24 (against the 8.7 GB
bound), analysis walls and peak RSS, tasks used and any `STALE` / `QUEUE_INCOMPLETE` line.

README in the style of `docs/results/028-schedule-ambiguity/README.md`: verdict lines (C0, X0,
V, G with numbers and any label), the "why this slice" paragraph (departure from the 028 row,
from the spec), what ran, main table (S30, P24: dataset, train poses, epochs, steps, test head,
val head, train fit, gap g, final train_pose, ΔV), D1 (fit on S30's images, new-pose fit), D2,
D3 table (P24 test / train against S30 test / train), D4, the decision-table row that fires
(copied from the spec), what it says (copied), checks, run log, limits (spec list), expectation
vs outcome, **ELI5**. Ledger: rename the group "30 epochs, arm D" to "24,000 steps, arm D
(horizon comparison with the 10-epoch table only)" and add P24 beside S30; a "More poses (029)"
paragraph; a regularity bullet if V is POSES_HELP or POSES_DO_NOT.

## Conflicts

None expected: 028 is committed at `9c9ece1` and no other slice is in flight.
`specs/roadmap.md`, `docs/reference/results-ledger.md`, `docs/HANDOFF-2026-12-10.md` and
`.claude/handoffs/HANDOFF.md` change only in block C, appended in the named places.
