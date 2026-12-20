# Implementation Plan: Schedule and ambiguity

Spec: [spec.md](spec.md). Branch `028-schedule-ambiguity` from `026-pose-limit` (`73698f3`).
One new eval module and CLI subcommand (no training-code change), one config, one queue, two
test files, then results.

## Files

| File | New | Content |
|---|---|---|
| `src/strike_a_pose/eval/pose_errors.py` | yes | the analysis (below) |
| `src/strike_a_pose/eval/cli.py` | edit | subcommand `pose-errors` |
| `tests/test_pose_errors.py` | yes | code tests (tasks T010) |
| `tests/test_sched028_files.py` | yes | config and queue file tests (tasks T020) |
| `configs/smpl_proc_v3/ae_l128_direct_e30.yaml` | yes | arm S30 |
| `docs/campaign-scripts/sched028_queue.sh` | yes | queue (full text below) |
| `docs/results/028-schedule-ambiguity/` | yes | records + README after the run |

No other file under `src/`, `scripts/`, `configs/`, `tests/` or `docs/campaign-scripts/`
changes. Never `src/strike_a_pose/train/`, `uv.lock`, `pyproject.toml` (spec FR-003; guarded by
`tests/test_fitted_prior.py::test_training_code_untouched` against `d16a744` and by the queue).
Do not add `pose_errors` to `eval/__init__.py` (the CLI imports it lazily, as the other
subcommands do).

## Code (spec FR-001, FR-002)

### `src/strike_a_pose/eval/pose_errors.py`

Module docstring:
`"""Pose-error breakdown of a finished run's pose head (spec 028): by camera view, by joint, a
left-right mirror-tolerant and a label-swap-tolerant error, and a camera-frame axis
decomposition. No training; CPU; reads the run's checkpoint.pt."""`

Imports:

    import json
    import os
    import sys
    import time
    from collections.abc import Callable, Iterable
    from pathlib import Path

    import torch

    from strike_a_pose.data import DatasetError, PoseImageDataset, parse_sample_id
    from strike_a_pose.datagen.assets import sha256_file
    from strike_a_pose.datagen.skeleton import SMPL24_JOINT_NAMES
    from strike_a_pose.models import PoseHead, PoseTargetStats, load_checkpoint
    from strike_a_pose.models.pose_head import POSE_TARGET, root_relative
    from strike_a_pose.runlog import (
        dumps_exact, environment_summary, git_info, make_run_dir, peak_rss_mb, round_sig,
        utc_now, write_json_exact, write_yaml,
    )
    from strike_a_pose.train.config import load_run_config
    from strike_a_pose.train.trainer import CL, load_split, to_float

    from .config import ConfigError
    from .metrics import mpjpe

(Format with ruff; `load_split` must be a module-level name of `pose_errors`, because the tests
monkeypatch `strike_a_pose.eval.pose_errors.load_split`.)

Constants:

    POSE_ERRORS_VERSION = 1
    MARGIN_MM, NOISE_MM = 4.2, 2.09  # spec 028 rules: M and U of 025 / 026
    A0_TOL_MM = 0.01  # spec 028 A0: |plain - recorded| bound
    RANGE8 = 2.85  # expected range of 8 standard normal means, in standard errors (spec 028 A2)
    SPLITS_OK = ("train", "val", "test")
    AXES = ("image_x", "image_y", "depth")  # camera frame (OpenCV): x right, y down, z forward


    def mirror_perm(names: Iterable[str] = SMPL24_JOINT_NAMES) -> tuple[int, ...]:
        """Index of each joint's left-right partner (spec 028): ``left_*`` <-> ``right_*``,
        unpaired joints map to themselves. Raises ``ValueError`` for a side without a partner."""
        names = list(names)
        idx = {n: i for i, n in enumerate(names)}
        out = []
        for n in names:
            if n.startswith("left_"):
                m = "right_" + n[5:]
            elif n.startswith("right_"):
                m = "left_" + n[6:]
            else:
                m = n
            if m not in idx:
                raise ValueError(f"joint {n!r} has no partner {m!r}")
            out.append(idx[m])
        return tuple(out)


    MIRROR_PERM = mirror_perm()
    LATERAL = torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float64)  # world x = the body's left


    def mirror_joints(j: torch.Tensor) -> torch.Tensor:
        """``Mir``: reflect world x and swap left / right labels; ``[n, 24, 3]`` (spec 028)."""
        return j[:, list(MIRROR_PERM)] * LATERAL.to(j.dtype)


    def swap_labels(j: torch.Tensor) -> torch.Tensor:
        """``Swap``: left / right labels swapped, positions kept (spec 028, descriptive)."""
        return j[:, list(MIRROR_PERM)]


    def joint_errors(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """``[n, 24]`` Euclidean joint errors after subtracting each pose's root joint: the
        per-joint terms of ``metrics.mpjpe`` (same operations, so ``.mean(1)`` equals it)."""
        p = pred - pred[:, 0:1]
        t = target - target[:, 0:1]
        return torch.linalg.vector_norm(p - t, dim=-1)


    @torch.no_grad()
    def predict_joints(model, head, stats, images_u8: torch.Tensor, batch_size: int) -> torch.Tensor:
        """Root-relative world joints ``[n, 24, 3]`` float64 predicted from ``mu``: the loop of
        ``trainer.pose_head_scores`` (eval mode, ``channels_last`` input, same batches)."""
        model.eval()
        head.eval()
        n = images_u8.shape[0]
        pred = []
        for i in range(0, n, batch_size):
            x = to_float(images_u8[i : i + batch_size]).contiguous(memory_format=CL)
            pred.append(stats.unstandardize(head(model.encode(x))).double())
        return torch.cat(pred).reshape(n, 24, 3)


    def band(value: float, hi: float, lo: float, up: str, down: str) -> str:
        """``up`` if value >= hi, ``down`` if value <= lo, else ``UNCLEAR`` (spec 028 rules)."""
        return up if value >= hi else down if value <= lo else "UNCLEAR"

Group statistics (one function for a whole split and for one view):

    def _group(a: torch.Tensor, b: torch.Tensor, s: torch.Tensor, c: torch.Tensor) -> dict:
        """Spec 028 quantities over a sample group. ``a`` / ``b`` / ``s``: per-sample mean joint
        error [m] vs target / Mir(target) / Swap(target); ``c``: camera-frame errors [m, 24, 3]."""
        m = a.shape[0]
        plain = float(a.mean() * 1000.0)
        mir = float(torch.minimum(a, b).mean() * 1000.0)
        swp = float(torch.minimum(a, s).mean() * 1000.0)
        base = float(torch.linalg.vector_norm(c, dim=-1).mean() * 1000.0)
        rms, oracle, gain = {}, {}, {}
        for k, ax in enumerate(AXES):
            keep = torch.ones(3, dtype=c.dtype)
            keep[k] = 0.0
            rms[ax] = float(c[..., k].pow(2).mean().sqrt() * 1000.0)
            oracle[ax] = float(torch.linalg.vector_norm(c * keep, dim=-1).mean() * 1000.0)
            gain[ax] = base - oracle[ax]
        return {
            "samples": m,
            "plain_mm": plain,
            "sd_mm": float(a.std() * 1000.0) if m > 1 else None,
            "mirror_tolerant_mm": mir,
            "mirror_gain_mm": plain - mir,
            "flip_fraction": float((b < a).double().mean()),
            "swap_tolerant_mm": swp,
            "swap_gain_mm": plain - swp,
            "axis_rms_mm": rms,
            "axis_oracle_mm": oracle,
            "axis_oracle_gain_mm": gain,
            "depth_excess_mm": gain["depth"] - (gain["image_x"] + gain["image_y"]) / 2.0,
        }

Split breakdown:

    def breakdown(
        pred: torch.Tensor, target: torch.Tensor, cam: torch.Tensor, names: list[str],
        yaw_deg: list[float], rot: torch.Tensor,
    ) -> dict:  # fmt: skip
        """Spec 028 breakdown of one split. ``pred`` / ``target``: root-relative world joints
        [n, 24, 3] float64 (m); ``cam``: camera index per sample [n]; ``names`` / ``yaw_deg``:
        the manifest cameras; ``rot``: their world-to-camera rotations [k, 3, 3] float64."""
        n = pred.shape[0]
        e = joint_errors(pred, target)
        a = e.mean(1)
        b = joint_errors(pred, mirror_joints(target)).mean(1)
        s = joint_errors(pred, swap_labels(target)).mean(1)
        d = (pred - pred[:, 0:1]) - (target - target[:, 0:1])
        c = torch.einsum("nab,njb->nja", rot[cam], d)
        out = _group(a, b, s, c)
        out["plain_mm"] = float(mpjpe(pred, target).mean() * 1000.0)  # the trainer's formula
        by_view = {}
        for k, name in enumerate(names):
            idx = (cam == k).nonzero().flatten()
            if idx.numel():
                by_view[name] = _group(a[idx], b[idx], s[idx], c[idx])
        plains = {v: g["plain_mm"] for v, g in by_view.items()}
        axis = [v for v in by_view if yaw_deg[names.index(v)] % 90.0 == 0.0]
        diag = [v for v in by_view if v not in axis]
        mean = lambda vs, key: sum(by_view[v][key] for v in vs) / len(vs)  # noqa: E731
        sds = [g["sd_mm"] for g in by_view.values() if g["sd_mm"] is not None]
        nmin = min(g["samples"] for g in by_view.values())
        mt = mirror_joints(target)
        out |= {
            "poses": None,  # filled by the caller (pose ids are not in the tensors)
            "by_view": by_view,
            "view_spread_mm": max(plains.values()) - min(plains.values()),
            "worst_view": max(plains, key=plains.get),
            "best_view": min(plains, key=plains.get),
            "axis_minus_diagonal_mm": mean(axis, "plain_mm") - mean(diag, "plain_mm")
            if axis and diag else None,
            "mirror_gain_axis_views_mm": mean(axis, "mirror_gain_mm") if axis else None,
            "mirror_gain_diagonal_views_mm": mean(diag, "mirror_gain_mm") if diag else None,
            "a2_noise_mm": RANGE8 * max(sds) / nmin**0.5 if sds else None,
            "by_joint": {nm: float(e[:, j].mean() * 1000.0) for j, nm in enumerate(SMPL24_JOINT_NAMES)},
            "mirror_distance_mm": float(joint_errors(target, mt).mean() * 1000.0),
            "mirror_midpoint_mm": float(joint_errors((target + mt) / 2.0, target).mean() * 1000.0),
        }
        return out

(The noqa lambda may be written as a nested `def`; wrap long lines for ruff.)

Verdicts (spec A0–A3; unrounded values):

    def verdicts(splits: dict) -> dict:
        """Spec 028 A0 over every split with a recorded value; A1-A3 on test when A0 passes."""
        rec = [v for v in splits.values() if v["recorded_mm"] is not None]
        if not rec:
            a0 = "NO_RECORD"
        elif all(v["a0_reproduced"] for v in rec):
            a0 = "REPRODUCED"
        else:
            a0 = "NOT_REPRODUCED"
        out: dict = {"A0": a0}
        te = splits.get("test")
        if te is None or a0 != "REPRODUCED":
            why = "no test split" if te is None else f"A0 {a0}"
            return out | {k: f"NOT_APPLIED ({why})" for k in ("A1", "A2", "A3")}
        return out | {
            "A1": band(te["mirror_gain_mm"], MARGIN_MM, NOISE_MM, "MIRROR_MATERIAL", "MIRROR_MINOR"),
            "A2": band(te["view_spread_mm"], 2 * MARGIN_MM, MARGIN_MM, "VIEW_DEPENDENT", "VIEW_FLAT"),
            "A3": band(te["depth_excess_mm"], MARGIN_MM, NOISE_MM, "DEPTH_MATERIAL", "DEPTH_MINOR"),
            "A2_within_noise": te["a2_noise_mm"] is not None and te["a2_noise_mm"] > MARGIN_MM,
        }


    def recorded_mm(metrics: dict, split: str) -> float | None:
        """The run's stored head error for ``split``: ``splits.<split>.pose_head`` for val / test,
        ``train_fit.pose_head`` for train (spec 026 FR-003); None when not recorded."""
        if split == "train":
            return (metrics.get("train_fit") or {}).get("pose_head", {}).get("mpjpe_mm")
        return metrics.get("splits", {}).get(split, {}).get("pose_head", {}).get("mpjpe_mm")

Loading a finished run:

    def load_scored_run(run_dir: Path) -> tuple:
        """(cfg, metrics, model, head, stats, ckpt) of a finished ``select_weights: final`` run with
        a pose head; ``model`` in eval mode and ``channels_last`` as the trainer scores it. Raises
        ``ConfigError`` otherwise (spec 028 FR-001)."""
        for f in ("config.yaml", "metrics.json", "checkpoint.pt"):
            if not (run_dir / f).is_file():
                raise ConfigError(f"{run_dir}: no {f} (not a finished training run)")
        cfg = load_run_config(run_dir / "config.yaml")
        metrics = json.loads((run_dir / "metrics.json").read_text())
        if cfg.select_weights != "final":
            raise ConfigError(
                f"{run_dir}: select_weights {cfg.select_weights!r}; only 'final' runs are supported "
                "(their checkpoint.pt holds the scored weights)"
            )
        if cfg.pose_weight <= 0 or "pose_head" not in metrics:
            raise ConfigError(f"{run_dir}: the run has no pose head")
        model, ckpt = load_checkpoint(run_dir / "checkpoint.pt")
        if "pose_head" not in ckpt:
            raise ConfigError(f"{run_dir}: checkpoint.pt holds no pose head")
        if ckpt["epoch"] != metrics["selection"]["epoch"]:
            raise ConfigError(
                f"{run_dir}: checkpoint epoch {ckpt['epoch']} != scored epoch "
                f"{metrics['selection']['epoch']}"
            )
        head = PoseHead(**ckpt["pose_head_hparams"])
        head.load_state_dict(ckpt["pose_head"])
        head.eval()
        stats = PoseTargetStats.from_dict(ckpt["pose_stats"])
        return cfg, metrics, model.to(memory_format=CL), head, stats, ckpt

Entry point:

    def run_pose_errors(
        run_dir: str | Path, splits: Iterable[str] = ("test", "train"), run_root: str | Path = "runs",
        run_name: str = "pose-errors", argv: list[str] | None = None,
        log: Callable[[str], None] | None = None,
    ) -> Path:  # fmt: skip
        """Spec 028 analysis of ``run_dir``; returns the new run dir. Raises ``ConfigError`` /
        ``DatasetError`` before creating anything."""

Body, in this order:

1. `t0 = time.monotonic()`; `say(msg)` logs `f"[{elapsed:.0f}s] {msg}"` when `log` is given.
2. `splits = tuple(splits)`: `ConfigError("splits: ...")` if empty, if a name is not in
   `SPLITS_OK`, or if a name repeats.
3. `run_dir = Path(run_dir)`; `cfg, metrics, model, head, stats, ckpt = load_scored_run(run_dir)`.
4. `datasets = {s: PoseImageDataset(cfg.dataset_dir, split=s, split_file=cfg.split_file) for s in
   splits}`; `ds0 = datasets[splits[0]]`. If `ds0.manifest_sha256 !=
   metrics["dataset"]["manifest_sha256"]`: `DatasetError("dataset manifest differs from the run's
   (regenerated since the run?)")`. `conf = ds0.manifest["config"]`: `ConfigError` if
   `conf.get("pose_source") != "procedural"` (message: the lateral axis is world x only with zero
   root orientation) or if `conf.get("camera_jitter")` is truthy (message: per-sample cameras not
   supported). `ConfigError(f"split {s}: no samples")` for an empty split.
5. `cams = ds0.manifest["cameras"]`; `names = [c["name"] for c in cams]`; `yaw = [float(c["yaw_deg"])
   for c in cams]`; `rot = torch.tensor([c["R"] for c in cams], dtype=torch.float64)`.
6. `started = utc_now()`; `out = make_run_dir(run_root, run_name, started)` (re-raise its
   `ValueError` as `ConfigError("run_name: ...")` before any file exists; `FileExistsError`
   propagates). `write_yaml(out / "config.yaml", {"run_dir": str(run_dir), "splits": list(splits),
   "run_root": str(run_root), "run_name": run_name, "checkpoint": "checkpoint.pt", "batch_size":
   cfg.batch_size})`. `info = {"started_utc": started.isoformat(), "argv": list(sys.argv if argv
   is None else argv), "git": git_info(), "environment": environment_summary()}`;
   `write_json_exact(out / "run_info.json", info)`.
7. Source record: `{"run_dir": str(run_dir), "run_name": run_dir.name, "checkpoint_sha256":
   sha256_file(run_dir / "checkpoint.pt"), "epoch": ckpt["epoch"], "epochs": cfg.epochs, "steps":
   metrics["training"]["steps"], "select_weights": cfg.select_weights, "pose_head_hidden":
   list(head.hidden), "git": <run_info.json "git" of the run if the file exists, else None>}`.
8. For each split `s` (in the given order): `a = load_split(datasets[s], cfg.batch_size,
   joints=True)`; `p = predict_joints(model, head, stats, a["image"], cfg.batch_size)`;
   `t = root_relative(a["joints_world"]).double().reshape(a["n"], 24, 3)` (exactly the trainer's);
   `cam = torch.tensor([names.index(parse_sample_id(i)[1]) for i in datasets[s].sample_ids])`;
   `r = breakdown(p, t, cam, names, yaw, rot)`; `r["poses"] = int(a["pose_index"].unique().numel())`;
   `rec = recorded_mm(metrics, s)`; `r |= {"recorded_mm": rec, "a0_reproduced": rec is not None and
   abs(r["plain_mm"] - rec) <= A0_TOL_MM, "a0_exact": rec is not None and round_sig(r["plain_mm"])
   == rec}`; `say(f"{s} ({a['n']}): plain {r['plain_mm']:.4f} mm, recorded {rec}")`; `del a, p, t`.
9. `record = {"pose_errors_version": POSE_ERRORS_VERSION, "complete": True, "source": ...,
   "dataset": {"name": ds0.manifest["dataset_name"], "manifest_sha256": ds0.manifest_sha256,
   "split_file_sha256": sha256_file(Path(cfg.split_file))}, "definitions": {"target":
   POSE_TARGET, "mirror_perm": list(MIRROR_PERM), "lateral_axis": "world x", "axes": list(AXES),
   "axis_views": [v for v, y in zip(names, yaw) if y % 90.0 == 0.0], "margin_mm": MARGIN_MM,
   "noise_unit_mm": NOISE_MM, "a0_tolerance_mm": A0_TOL_MM, "a2_cuts_mm": [2 * MARGIN_MM,
   MARGIN_MM]}, "splits": <the split records>, "verdicts": verdicts(<the split records>)}`
   (verdicts from the unrounded values).
10. Write `pose_errors.json` atomically: `tmp = out / "pose_errors.json.tmp"`;
    `tmp.write_text(dumps_exact(record))`; `os.replace(tmp, out / "pose_errors.json")`. The file
    exists only when the analysis finished (the queue relies on it).
11. `info |= {"finished_utc": utc_now().isoformat(), "wall_s": round(time.monotonic() - t0, 1),
    "peak_rss_mb": peak_rss_mb()}`; `write_json_exact(out / "run_info.json", info)`; return `out`.

No thread setting (the trainer's default, so A0 can be exact), no figure, no RNG use.

### `src/strike_a_pose/eval/cli.py`

After the `fitted-prior` parser:

    e = sub.add_parser(
        "pose-errors", help="break down a finished run's pose-head error (spec 028)"
    )
    e.add_argument("--run-dir", required=True, help="finished training run (select_weights final)")
    e.add_argument("--splits", nargs="+", default=["test", "train"], help="splits to analyse")
    e.add_argument("--run-root", default="runs", help="where the analysis run dir goes")
    e.add_argument("--run-name", default="pose-errors", help="analysis run name prefix")

Dispatch `if a.cmd == "pose-errors": return _pose_errors(a, full_argv)` and:

    def _pose_errors(a: argparse.Namespace, argv: list[str]) -> int:
        from .pose_errors import run_pose_errors  # heavy imports only for real runs

        try:
            run_dir = run_pose_errors(
                a.run_dir, splits=a.splits, run_root=a.run_root, run_name=a.run_name,
                argv=argv, log=lambda m: print(m, flush=True),
            )  # fmt: skip
        except ConfigError as e:
            print(f"config error: {e}", file=sys.stderr)
            return EXIT_CONFIG
        except DatasetError as e:
            print(f"error: {e}", file=sys.stderr)
            return EXIT_DATA
        except FileExistsError as e:
            print(f"error: run directory exists: {e}", file=sys.stderr)
            return EXIT_EXISTS
        print(f"wrote {run_dir}")
        report = json.loads((run_dir / "pose_errors.json").read_text())
        v = report["verdicts"]
        for name, s in report["splits"].items():
            print(f"  {name} ({s['samples']}): plain {s['plain_mm']} mm, recorded {s['recorded_mm']}, "
                  f"mirror gain {s['mirror_gain_mm']}, spread {s['view_spread_mm']}, "
                  f"depth excess {s['depth_excess_mm']}")  # fmt: skip
        print(f"  A0 {v['A0']}; A1 {v['A1']}; A2 {v['A2']}; A3 {v['A3']}")
        return 0

## Config (spec Q2)

`configs/smpl_proc_v3/ae_l128_direct_e30.yaml` = `configs/smpl_proc_v3/ae_l128_direct_ref026.yaml`
with: its two top comment lines replaced by

    # spec 028 arm S30: arm D recipe (as ae_l128_direct_ref026.yaml) at 30 epochs = 24,000 optimizer
    # steps, cosine LR to 0 over the 30 epochs (3x the 10-epoch horizon); seed 0, train fit scored.

the `run_name` line `run_name: ae-l128-direct-e30-smpl_proc_v3`, and the `epochs` line

    epochs: 30                             # spec 028: 3x horizon (30 x 800 = 24000 steps, cosine horizon 24000)

Every other line byte-identical (including all other comment lines, the `early_stop: null` line
and the appended spec 026 block). Inline comments start at column 40 as in the base file.

Steps: 6,400 poses × 8 views = 51,200 images / 64 = 800 per epoch; × 30 = 24,000.

Glob safety: `ae-l128-direct-e30-smpl_proc_v3` followed by `-2026` is not a prefix of any other
run name (`ae-l128-direct-e10-seed{0,1,2}-…`, `…-ref026-…`, `…-poses50-…`, `…-poses25-…`,
`…-head1024x3-…`), nor the reverse; `pose-errors-ref026` and `pose-errors-e30` likewise.

## Queue (`docs/campaign-scripts/sched028_queue.sh`; full text, POSIX `sh`)

    #!/bin/sh
    # Spec 028 schedule and ambiguity (specs/028-schedule-ambiguity/): arm S30 (arm D recipe, seed 0,
    # 30 epochs = 24000 optimizer steps, cosine over the 30 epochs, train fit scored) and the pose-error
    # analysis (strike-a-pose-eval pose-errors; CPU, minutes) of arm R (026) and of S30.
    # Steps: R (trained only if runs/ lost it, ~60 min) -> analysis of R -> S30 (~2.7 h) -> analysis of S30.
    # About 2.9 h with R present: two (at most four) tracked tasks; three after a container rebuild.
    # Run as ONE tracked background task (timeout 2 h); keep the session active; run nothing else meanwhile.
    # Copy to data/sched028_queue.sh; run: sh data/sched028_queue.sh >> data/sched028_queue.log 2>&1
    # Idempotent: finished steps are skipped, unfinished training resumes from checkpoint.pt; a training
    # dir killed before its first checkpoint, or an analysis dir without pose_errors.json, is moved to
    # runs/stale028/ and restarted fresh (not counted as OOM).
    # Terminal lines: the final "DONE" line with the QUEUE prefix (last line), QUEUE_INCOMPLETE, MEMORY_STOP.
    cd /home/user/strike-a-pose
    mkdir -p data
    exec 9> data/smpl_queue.lock
    flock -n 9 || { echo "[$(date -u +%H:%M:%S)] another queue holds the lock; exiting"; exit 0; }
    U="uv run --locked"
    MEM_NEED_MB=8192   # spec 028 Q6: peak RSS of an arm D run 6.05-6.17 GB (026) + 2 GB headroom
    c=configs/smpl_proc_v3
    R=ae-l128-direct-ref026-smpl_proc_v3
    S=ae-l128-direct-e30-smpl_proc_v3
    PER=pose-errors-ref026
    PES=pose-errors-e30
    R_REC=docs/results/026-pose-limit/ae-l128-direct-ref026-smpl_proc_v3-20261220T055754Z
    TRAIN_BASE=d16a744   # training code of the 026 runs (spec 028 FR-003)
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
        # killed before its first checkpoint (e.g. the 2-hour task cap): nothing to resume and not an OOM
        mkdir -p runs/stale028 && mv "$d" runs/stale028/ && log "STALE $d had no checkpoint.pt; moved to runs/stale028/; starting fresh (not counted as OOM)"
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
    errors() {  # $1 training run_name prefix, $2 analysis run_name (spec 028 Q3)
      t=$(latest "$1")
      if [ -z "$t" ] || [ ! -f "$t/metrics.json" ] || [ ! -f "$t/checkpoint.pt" ]; then log "skip $2: no finished $1 with checkpoint.pt"; return 0; fi
      e=$(latest "$2")
      if [ -n "$e" ] && [ -f "$e/pose_errors.json" ]; then return 0; fi
      if [ -n "$e" ]; then
        mkdir -p runs/stale028 && mv "$e" runs/stale028/ && log "STALE $e had no pose_errors.json; moved to runs/stale028/; starting fresh"
      fi
      memcheck "$2"
      log "start $2 on $t"; $U strike-a-pose-eval pose-errors --run-dir "$t" --run-name "$2"; rc=$?
      [ "$rc" = 137 ] && memstop "$2 analysis killed (exit 137)"
      [ "$rc" != 0 ] && log "pose-errors exit $rc for $2"
    }
    # preflight (spec 028 FR-005): every check before any compute
    memcheck "the preflight"
    ps -eo cmd | grep -q "[s]trike-a-pose-train" && { log "QUEUE_INCOMPLETE: a strike-a-pose-train process is already running (one owner per heavy job)"; exit 1; }
    ps -eo cmd | grep -q "[s]trike-a-pose-eval" && { log "QUEUE_INCOMPLETE: a strike-a-pose-eval process is already running (one owner per heavy job)"; exit 1; }
    [ -f data/generated/smpl_proc_v3/manifest.json ] && grep -q '"complete": true' data/generated/smpl_proc_v3/manifest.json && [ -f splits/smpl_proc_v3.json ] || { log "QUEUE_INCOMPLETE: smpl_proc_v3 data incomplete or split missing (finish the regeneration first)"; exit 1; }
    $U python -c "import json,sys;from strike_a_pose.data import manifest_content_sha256 as h;from strike_a_pose.datagen.io import load_manifest as m;s=json.load(open('splits/smpl_proc_v3.json'))['manifest_content_sha256'];sys.exit(0 if h(m('data/generated/smpl_proc_v3'))==s=='$CONTENT_SHA' else 1)" >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: regenerated smpl_proc_v3 manifest content != split pin $CONTENT_SHA"; exit 1; }
    grep -q ANCHOR_OK data/headz022_anchor.ok 2>/dev/null || { log "QUEUE_INCOMPLETE: environment anchor not passed (runbook step 5)"; exit 1; }
    $U python - >/dev/null 2>&1 <<'EOF' || { log "QUEUE_INCOMPLETE: slice 028 configs missing or wrong (block B first)"; exit 1; }
    import sys
    from strike_a_pose.train.config import load_config
    r = load_config("configs/smpl_proc_v3/ae_l128_direct_ref026.yaml")
    s = load_config("configs/smpl_proc_v3/ae_l128_direct_e30.yaml")
    ok = (r.epochs, s.epochs) == (10, 30)
    for a in (r, s):
        ok = ok and a.seed == 0 and a.variational is False and a.pose_weight == 10000.0
        ok = ok and a.select_weights == "final" and a.score_train_pose is True
        ok = ok and a.lr_schedule == "cosine" and a.pose_head_hidden == (256, 256)
        ok = ok and a.train_pose_fraction == 1.0 and a.early_stop is None
    sys.exit(0 if ok else 1)
    EOF
    git diff --quiet HEAD -- src/ uv.lock pyproject.toml || { log "QUEUE_INCOMPLETE: src/ or lock files dirty (commit or stash first)"; exit 1; }
    # spec 028 FR-003: training code and dependencies identical to the 026 runs (R is reused or retrained as recorded)
    git diff --quiet $TRAIN_BASE HEAD -- src/strike_a_pose/train uv.lock pyproject.toml || { log "QUEUE_INCOMPLETE: training code or dependencies changed since $TRAIN_BASE (spec 028 FR-003)"; exit 1; }
    [ -f "$R_REC/metrics.json" ] || { log "QUEUE_INCOMPLETE: reference record $R_REC missing"; exit 1; }
    [ -f assets/smpl/SMPL_NEUTRAL.npz ] || { log "QUEUE_INCOMPLETE: SMPL model file missing"; exit 1; }
    $U strike-a-pose-eval pose-errors --help >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: pose-errors subcommand missing (block B first)"; exit 1; }
    done_one() { d=$(latest $1); [ -n "$d" ] && { [ -f "$d/aborted.json" ] || [ -f "$d/metrics.json" ]; }; }
    done_pe() { t=$(latest $1); [ -n "$t" ] && [ -f "$t/aborted.json" ] && return 0; e=$(latest $2); [ -n "$e" ] && [ -f "$e/pose_errors.json" ]; }
    pending() { done_one $R || return 0; done_pe $R $PER || return 0; done_one $S || return 0; done_pe $S $PES || return 0; return 1; }
    pass=0
    while [ $pass -lt 2 ]; do
    pass=$((pass+1)); log "pass $pass"
    train $c/ae_l128_direct_ref026.yaml $R
    d=$(latest $R); [ -n "$d" ] && [ -f "$d/run_info.json" ] && peak "$d"
    errors $R $PER
    train $c/ae_l128_direct_e30.yaml $S
    d=$(latest $S); [ -n "$d" ] && [ -f "$d/run_info.json" ] && peak "$d"
    errors $S $PES
    pending || break
    done
    pending && { log "QUEUE_INCOMPLETE after $pass passes (see exit lines)"; exit 1; }
    log "QUEUE_DONE"

Notes for the implementer: the heredoc body lines and `EOF` start at column 0 in the real file
(the 4-space indent above is Markdown only). Keep `QUEUE_DONE` exactly once, as `log
"QUEUE_DONE"`, on the last line. With R's 026 run dir still in `runs/`, `train … $R` returns at
once (its `metrics.json` exists) and the analysis of R runs first.

## Time

Measured (026 arm R, same recipe and machine): epochs 2–10 took 293–310 s (800 steps + one
val-loss pass + checkpoint); load, train fit, scoring and baselines outside the epochs ≈ 545 s
(run wall 5,175 s − train wall 4,630 s, with epoch 1 slowed to 1,915 s by 027's tests); peak RSS
6,168 MB. Analysis pre-check: 6,400 test images loaded and scored in 23 s; train (8×) ≈ 3 min.

| Step | Estimate |
|---|---|
| Preflight | ≈ 1 min |
| Analysis of R (test + train) | ≈ 4 min |
| S30: load ≈ 2 min, 30 × ≈ 300–310 s, scoring + train fit ≈ 7 min | ≈ 159–164 min |
| Analysis of S30 | ≈ 4 min |
| Total, R present | ≈ 168–173 min (2 tasks) |
| R retrain after a container rebuild (only then) | + ≈ 60 min (3 tasks) |

Task 1 (R present): preflight, analysis of R, S30 epochs 1 to about 20 (the cap cuts epoch 21 or
22 part-way; up to one partial epoch is lost). Task 2: reload ≈ 2 min, the remaining ≈ 10 epochs,
S30 scoring, analysis of S30 ≈ 65–70 min. Any other job on the 4 cores slows the epochs several
times (026 R epoch 1: 1,915 s) and can add a task; it does not change the numbers.

## Run (block C; lead's run agent only, one owner)

`cp docs/campaign-scripts/sched028_queue.sh data/`, then ONE tracked background Bash command,
`run_in_background: true`, `timeout: 7200000`:

    cd /home/user/strike-a-pose && sh data/sched028_queue.sh >> data/sched028_queue.log 2>&1

Before each launch: `free -m` (available ≥ 8,192 MB), `flock -n data/smpl_queue.lock true`
(exit 0), `git status --short` empty, no `strike-a-pose-train` / `strike-a-pose-eval` process
(`ps -eo pid,lstart,cmd | grep [s]trike-a-pose`). Run nothing else while the queue runs: no
tests, no other job. When a task ends without `QUEUE_DONE` (time cap, or `QUEUE_INCOMPLETE …
after 2 passes`), start the same command again in a new tracked task, at once. A `STALE` line is
expected after a cap hit before a first checkpoint. A `QUEUE_INCOMPLETE: MemAvailable …` line
means another job holds memory: tell the lead and relaunch when it is free. At most four tasks;
on `MEMORY_STOP` or a fourth task without `QUEUE_DONE`, stop and report to the lead.

Container rebuilt (no `runs/`, or no `data/`): runbook steps 2–5 first (branch, SMPL file,
dataset + content hash, anchor), then the same command: the queue retrains R from
`ae_l128_direct_ref026.yaml` before the analysis. Copy the new R record too (Results).

## Results

Copy into `docs/results/028-schedule-ambiguity/` (never `.pt`): per training run (S30, and R only
if it was retrained) `config.yaml history.csv metrics.json recon_val.png run_info.json`; per
analysis run `config.yaml run_info.json pose_errors.json`. Numbers:

    uv run --locked python - <<'EOF'
    import csv, glob, json
    R28 = "docs/results/028-schedule-ambiguity"
    R_REC = "docs/results/026-pose-limit/ae-l128-direct-ref026-smpl_proc_v3-20261220T055754Z"
    M, U, DBAR, R_TEST, R_FIT = 4.2, 2.09, 78.9645, 79.0611, 68.8784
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
                "epochs": m["training"]["epochs"], "steps": m["training"]["steps"],
                "weights": m["selection"]["weights"], "epoch": m["selection"]["epoch"],
                "final_train_pose": float(h[-1]["train_pose"]), "final_lr": float(h[-1]["lr"]),
                "epoch_s": sum(float(r["epoch_s"]) for r in h) / len(h)}
    r = row(R_REC)
    s_dir = one(f"{R28}/ae-l128-direct-e30-smpl_proc_v3-2026*")
    s = row(s_dir)
    print("R", r)
    print("S30", s_dir, s)
    assert r["test"] == R_TEST and r["train_fit"] == R_FIT
    dg = None
    if s is None:
        S = "INCOMPLETE"
        print("S INCOMPLETE")
    else:
        dS, dSR = s["test"] - DBAR, s["test"] - R_TEST
        S = band(-dS, M, U, "HORIZON_HELPS", "HORIZON_DOES_NOT")
        print("S", S, "deltaS vs D mean", dS, "vs R", dSR, "(horizon comparison, not equal budget)")
        gR, gS = R_TEST - R_FIT, s["test"] - s["train_fit"]
        dfit, dg = s["train_fit"] - R_FIT, gS - gR
        d3 = "gap widened" if dg >= M else "gap shrank" if dg <= -M else "gap about the same"
        print("D3 dfit", dfit, "g(R)", gR, "g(S30)", gS, "dg", dg, d3)
    AMB = "INCOMPLETE"
    for key, pat in (("R", "pose-errors-ref026"), ("S30", "pose-errors-e30")):
        d = one(f"{R28}/{pat}-2026*")
        if d is None:
            print(key, "analysis INCOMPLETE")
            continue
        pe = json.load(open(d + "/pose_errors.json"))
        v = pe["verdicts"]
        print(key, d, "source", pe["source"]["run_name"], "epoch", pe["source"]["epoch"], "verdicts", v)
        for sp, x in pe["splits"].items():
            print(" ", sp, x["samples"], "plain", x["plain_mm"], "recorded", x["recorded_mm"],
                  "exact", x["a0_exact"], "mirror gain", x["mirror_gain_mm"], "flip", x["flip_fraction"],
                  "swap gain", x["swap_gain_mm"], "spread", x["view_spread_mm"], "worst", x["worst_view"],
                  "best", x["best_view"], "axis-diag", x["axis_minus_diagonal_mm"],
                  "mirror gain axis/diag", x["mirror_gain_axis_views_mm"], x["mirror_gain_diagonal_views_mm"],
                  "depth excess", x["depth_excess_mm"], "oracle gains", x["axis_oracle_gain_mm"],
                  "axis rms", x["axis_rms_mm"], "a2 noise", x["a2_noise_mm"],
                  "mirror distance", x["mirror_distance_mm"], "midpoint", x["mirror_midpoint_mm"])
            for name, g in x["by_view"].items():
                print("   ", name, g["plain_mm"], g["sd_mm"], g["mirror_gain_mm"], g["flip_fraction"],
                      g["depth_excess_mm"], g["axis_rms_mm"])
            print("    joints", x["by_joint"])
        te = pe["splits"].get("test")
        if te is not None and v["A0"] == "REPRODUCED":
            chk = {"A1": band(te["mirror_gain_mm"], M, U, "MIRROR_MATERIAL", "MIRROR_MINOR"),
                   "A2": band(te["view_spread_mm"], 2 * M, M, "VIEW_DEPENDENT", "VIEW_FLAT"),
                   "A3": band(te["depth_excess_mm"], M, U, "DEPTH_MATERIAL", "DEPTH_MINOR")}
            for k, lab in chk.items():
                if lab != v[k]:
                    print("  DISAGREES (stored value rounded near a cut; the module label governs):", k, lab, v[k])
        if key == "R":
            if pe["source"]["run_name"] != "ae-l128-direct-ref026-smpl_proc_v3-20261220T055754Z":
                rt = te["recorded_mm"]
                print("R identity (R retrained): test", rt, "minus record", rt - R_TEST,
                      "REPRODUCED" if abs(rt - R_TEST) <= 1.0 else "NOT_REPRODUCED: R-based verdicts provisional")
            if v["A0"] != "REPRODUCED":
                AMB = "NOT_APPLIED (read as UNCLEAR)"
            elif v["A1"] == "MIRROR_MATERIAL" or v["A3"] == "DEPTH_MATERIAL":
                AMB = "YES"
            elif v["A1"] == "MIRROR_MINOR" and v["A3"] == "DEPTH_MINOR":
                AMB = "NO"
            else:
                AMB = "UNCLEAR"
    print("AMB", AMB)
    if S == "INCOMPLETE":
        nxt = "INCOMPLETE: relaunch the queue"
    elif S == "UNCLEAR":
        nxt = "UNCLEAR: add S30 seed 1"
    elif S == "HORIZON_HELPS":
        if AMB == "YES":
            nxt = "HELPS + AMB YES: long schedule plus an honest metric"
        elif dg >= M:
            nxt = "HELPS + gap widened: more poses at the long horizon"
        else:
            nxt = "HELPS: longer still (60 epochs)"
    else:
        nxt = "DOES_NOT + AMB YES: ambiguity is the floor" if AMB == "YES" else "DOES_NOT: capacity"
    print("decision row:", nxt)
    EOF

Also confirm: S30 `metrics.json` has `selection.weights` final at epoch 30, `training.steps`
24,000, `train_poses` 6,400, `pose_head.hidden` [256, 256], `train_fit.samples` 51,200; its
history's last `lr` ≈ 0 and its first 10 rows' `lr` differ from R's (different horizon: expected);
`run_info.json` git dirty false at the block-B commit; each `pose_errors.json` has
`complete: true`, source epoch = the run's last epoch, `by_view` with 8 views of 800 test /
6,400 train samples, `definitions.mirror_perm` = spec π. Report mean `epoch_s`, train wall, run
wall and peak RSS for S30, the analysis walls and peak RSS, tasks used and any `STALE` /
`QUEUE_INCOMPLETE` line.

README in the style of `docs/results/026-pose-limit/README.md`: verdict lines (A0, S, A1, A2,
A3 with numbers and any label), the "why this slice" paragraph (departure from the 026 row,
from the spec), main table (D mean, R, S30: epochs, steps, test head, val head, train fit, gap g,
final train_pose, Δ vs D̄), ambiguity table (R test, R train, S30 test, S30 train: plain,
mirror-tolerant, mirror gain, flip fraction, swap gain, view spread, worst / best view, axis
minus diagonal, depth excess, oracle gains), per-view table (R test), per-joint line (largest
five joints), D3 and D4 lines, the decision-table row that fires (copied from the spec), what it
implies for suspects 3–5 (copied), checks, run log, limits (spec list), expectation vs outcome,
**ELI5**. Ledger: S30 goes in a new "30 epochs, arm D" group, not in the 10-epoch table.

## Conflicts

None expected: 026 and 027 are merged at `73698f3` and no other slice is in flight.
`specs/roadmap.md`, `docs/reference/results-ledger.md` and `docs/HANDOFF-2026-12-10.md` change
only in block C, appended in the named places.
