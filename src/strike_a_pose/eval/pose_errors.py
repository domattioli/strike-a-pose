"""Pose-error breakdown of a finished run's pose head (spec 028): by camera view, by joint, a
left-right mirror-tolerant and a label-swap-tolerant error, and a camera-frame axis
decomposition. No training; CPU; reads the run's checkpoint.pt."""

import json
import os
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import torch

from strike_a_pose.data import DatasetError, PoseImageDataset, parse_sample_id
from strike_a_pose.data.split import load_split as read_split_file
from strike_a_pose.data.superset import manifests_compatible
from strike_a_pose.datagen.assets import sha256_file
from strike_a_pose.datagen.skeleton import SMPL24_JOINT_NAMES
from strike_a_pose.models import PoseHead, PoseTargetStats, load_checkpoint
from strike_a_pose.models.pose_head import POSE_TARGET, root_relative
from strike_a_pose.runlog import (
    dumps_exact,
    environment_summary,
    git_info,
    make_run_dir,
    peak_rss_mb,
    round_sig,
    utc_now,
    write_json_exact,
    write_yaml,
)
from strike_a_pose.train.config import load_run_config
from strike_a_pose.train.trainer import CL, load_split, to_float

from .config import ConfigError
from .metrics import mpjpe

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


def breakdown(
    pred: torch.Tensor, target: torch.Tensor, cam: torch.Tensor, names: list[str],
    yaw_deg: list[float], rot: torch.Tensor,
) -> dict:  # fmt: skip
    """Spec 028 breakdown of one split. ``pred`` / ``target``: root-relative world joints
    [n, 24, 3] float64 (m); ``cam``: camera index per sample [n]; ``names`` / ``yaw_deg``:
    the manifest cameras; ``rot``: their world-to-camera rotations [k, 3, 3] float64."""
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

    def mean(vs: list[str], key: str) -> float:
        return sum(by_view[v][key] for v in vs) / len(vs)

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
        if axis and diag
        else None,
        "mirror_gain_axis_views_mm": mean(axis, "mirror_gain_mm") if axis else None,
        "mirror_gain_diagonal_views_mm": mean(diag, "mirror_gain_mm") if diag else None,
        "a2_noise_mm": RANGE8 * max(sds) / nmin**0.5 if sds else None,
        "by_joint": {nm: float(e[:, j].mean() * 1000.0) for j, nm in enumerate(SMPL24_JOINT_NAMES)},
        "mirror_distance_mm": float(joint_errors(target, mt).mean() * 1000.0),
        "mirror_midpoint_mm": float(joint_errors((target + mt) / 2.0, target).mean() * 1000.0),
    }
    return out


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


def run_pose_errors(
    run_dir: str | Path, splits: Iterable[str] = ("test", "train"), run_root: str | Path = "runs",
    run_name: str = "pose-errors", argv: list[str] | None = None,
    log: Callable[[str], None] | None = None, dataset_dir: str | Path | None = None,
    split_file: str | Path | None = None,
) -> Path:  # fmt: skip
    """Spec 028 analysis of ``run_dir``; returns the new run dir. Raises ``ConfigError`` /
    ``DatasetError`` before creating anything.

    With ``dataset_dir`` and ``split_file`` (spec 029 FR-003) the run is scored on that
    dataset's split instead of its own; the dataset must render as the run's
    (``data.superset.manifests_compatible``); a split's ``recorded_mm`` applies only when its
    pose list is identical in both split files."""
    t0 = time.monotonic()

    def say(msg: str) -> None:
        if log is not None:
            log(f"[{time.monotonic() - t0:.0f}s] {msg}")

    splits = tuple(splits)
    if not splits:
        raise ConfigError("splits: none given")
    for s in splits:
        if s not in SPLITS_OK:
            raise ConfigError(f"splits: unknown split {s!r} (expected one of {SPLITS_OK})")
    if len(set(splits)) != len(splits):
        raise ConfigError(f"splits: repeated split in {list(splits)}")
    if (dataset_dir is None) != (split_file is None):
        raise ConfigError("dataset_dir and split_file go together (spec 029)")
    cross = dataset_dir is not None
    run_dir = Path(run_dir)
    cfg, metrics, model, head, stats, ckpt = load_scored_run(run_dir)
    if not cross:
        datasets = {
            s: PoseImageDataset(cfg.dataset_dir, split=s, split_file=cfg.split_file) for s in splits
        }
        ds0 = datasets[splits[0]]
        if ds0.manifest_sha256 != metrics["dataset"]["manifest_sha256"]:
            raise DatasetError(
                "dataset manifest differs from the run's (regenerated since the run?)"
            )
    else:
        run_ds = PoseImageDataset(cfg.dataset_dir)
        if run_ds.manifest_sha256 != metrics["dataset"]["manifest_sha256"]:
            raise DatasetError(
                "dataset manifest differs from the run's (regenerated since the run?)"
            )
        datasets = {
            s: PoseImageDataset(dataset_dir, split=s, split_file=split_file) for s in splits
        }
        ds0 = datasets[splits[0]]
        problems = manifests_compatible(run_ds.manifest, ds0.manifest)
        if problems:
            raise ConfigError(f"{dataset_dir} does not render as the run's dataset: {problems[:3]}")
        own, other = read_split_file(cfg.split_file), read_split_file(split_file)
        same = {s: own["poses"][s] == other["poses"][s] for s in splits}
    conf = ds0.manifest["config"]
    if conf.get("pose_source") != "procedural":
        raise ConfigError(
            "dataset pose_source is not 'procedural': the lateral axis is world x only with zero "
            "root orientation (spec 028)"
        )
    if conf.get("camera_jitter"):
        raise ConfigError("dataset has camera jitter: per-sample cameras are not supported")
    for s in splits:
        if len(datasets[s]) == 0:
            raise ConfigError(f"split {s}: no samples")
    cams = ds0.manifest["cameras"]
    names = [c["name"] for c in cams]
    yaw = [float(c["yaw_deg"]) for c in cams]
    rot = torch.tensor([c["R"] for c in cams], dtype=torch.float64)
    started = utc_now()
    try:
        out = make_run_dir(run_root, run_name, started)
    except ValueError as e:
        raise ConfigError(f"run_name: {e}") from e
    config = {
        "run_dir": str(run_dir),
        "splits": list(splits),
        "run_root": str(run_root),
        "run_name": run_name,
        "checkpoint": "checkpoint.pt",
        "batch_size": cfg.batch_size,
    }
    if cross:
        config |= {"dataset_dir": str(dataset_dir), "split_file": str(split_file)}
    write_yaml(out / "config.yaml", config)
    info = {
        "started_utc": started.isoformat(),
        "argv": list(sys.argv if argv is None else argv),
        "git": git_info(),
        "environment": environment_summary(),
    }
    write_json_exact(out / "run_info.json", info)
    src_info = run_dir / "run_info.json"
    source = {
        "run_dir": str(run_dir),
        "run_name": run_dir.name,
        "checkpoint_sha256": sha256_file(run_dir / "checkpoint.pt"),
        "epoch": ckpt["epoch"],
        "epochs": cfg.epochs,
        "steps": metrics["training"]["steps"],
        "select_weights": cfg.select_weights,
        "pose_head_hidden": list(head.hidden),
        "git": json.loads(src_info.read_text()).get("git") if src_info.is_file() else None,
    }
    records = {}
    for s in splits:
        a = load_split(datasets[s], cfg.batch_size, joints=True)
        p = predict_joints(model, head, stats, a["image"], cfg.batch_size)
        t = root_relative(a["joints_world"]).double().reshape(a["n"], 24, 3)
        cam = torch.tensor([names.index(parse_sample_id(i)[1]) for i in datasets[s].sample_ids])
        r = breakdown(p, t, cam, names, yaw, rot)
        r["poses"] = int(a["pose_index"].unique().numel())
        rec = recorded_mm(metrics, s) if not cross or same[s] else None
        if cross:
            r["same_poses_as_run"] = same[s]
        r |= {
            "recorded_mm": rec,
            "a0_reproduced": rec is not None and abs(r["plain_mm"] - rec) <= A0_TOL_MM,
            "a0_exact": rec is not None and round_sig(r["plain_mm"]) == rec,
        }
        say(f"{s} ({a['n']}): plain {r['plain_mm']:.4f} mm, recorded {rec}")
        records[s] = r
        del a, p, t
    record = {
        "pose_errors_version": POSE_ERRORS_VERSION,
        "complete": True,
        "source": source,
        "dataset": {
            "name": ds0.manifest["dataset_name"],
            "manifest_sha256": ds0.manifest_sha256,
            "split_file_sha256": sha256_file(Path(split_file if cross else cfg.split_file)),
        },
        "definitions": {
            "target": POSE_TARGET,
            "mirror_perm": list(MIRROR_PERM),
            "lateral_axis": "world x",
            "axes": list(AXES),
            "axis_views": [v for v, y in zip(names, yaw, strict=True) if y % 90.0 == 0.0],
            "margin_mm": MARGIN_MM,
            "noise_unit_mm": NOISE_MM,
            "a0_tolerance_mm": A0_TOL_MM,
            "a2_cuts_mm": [2 * MARGIN_MM, MARGIN_MM],
        },
        "splits": records,
        "verdicts": verdicts(records),
    }
    if cross:
        record["cross"] = {
            "run_dataset": run_ds.manifest["dataset_name"],
            "run_manifest_sha256": run_ds.manifest_sha256,
            "run_split_file_sha256": sha256_file(Path(cfg.split_file)),
            "same_poses": same,
        }
    tmp = out / "pose_errors.json.tmp"
    tmp.write_text(dumps_exact(record))
    os.replace(tmp, out / "pose_errors.json")
    info |= {
        "finished_utc": utc_now().isoformat(),
        "wall_s": round(time.monotonic() - t0, 1),
        "peak_rss_mb": peak_rss_mb(),
    }
    write_json_exact(out / "run_info.json", info)
    return out
