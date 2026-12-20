"""Fitted latent prior config (YAML; spec 027 FR-001..FR-007)."""

import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

from strike_a_pose.runlog import RUN_NAME_RE

from .config import ConfigError


@dataclass(frozen=True)
class CheckpointSpec:
    name: str  # matches RUN_NAME_RE; unique
    checkpoint: str  # VAE .pt
    expected_sample_run: str  # committed `strike-a-pose-eval sample` run dir of that checkpoint


@dataclass(frozen=True)
class FittedPriorConfig:
    dataset_dir: str
    split_file: str
    checkpoints: tuple[CheckpointSpec, ...]
    run_name: str = "fitted-prior"
    run_root: str = "runs"
    heldout_split: str = "val"  # "val" | "test" (the fixture has no val poses)
    sampling_seed: int = 0
    em_seed: int = 0
    n_samples: int = 1024
    n_recon: int = 1024
    batch_size: int = 256
    iou_threshold: float = 0.075
    temperatures: tuple[float, ...] = (0.85, 0.7)
    gmm_components: tuple[int, ...] = (10, 50)
    em_max_iter: int = 100
    em_tol: float = 1e-3
    reg_covar: float = 1e-4
    copy_quantile: float = 0.05
    copy_factor: float = 2.0
    threads: int = 2
    mem_limit_mb: float = 8000.0
    min_available_mb: float = 7000.0
    figure_rows: int = 4

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["temperatures"] = list(self.temperatures)
        d["gmm_components"] = list(self.gmm_components)
        d["checkpoints"] = [asdict(c) for c in self.checkpoints]
        return d

    def with_overrides(self, **kw: Any) -> "FittedPriorConfig":
        return config_from_dict(
            {**self.to_dict(), **{k: v for k, v in kw.items() if v is not None}}
        )


_REQUIRED = ("dataset_dir", "split_file", "checkpoints")
_STRS = ("dataset_dir", "split_file", "run_name", "run_root")
_CK_KEYS = {"name", "checkpoint", "expected_sample_run"}


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)


def _checkpoints(v: Any) -> tuple[CheckpointSpec, ...]:
    if not isinstance(v, list | tuple) or not v:
        raise ConfigError("checkpoints: must be a non-empty list")
    out, names = [], set()
    for c in v:
        if isinstance(c, CheckpointSpec):
            c = asdict(c)
        if not isinstance(c, dict) or set(c) != _CK_KEYS:
            raise ConfigError(f"checkpoints: each entry needs exactly the keys {sorted(_CK_KEYS)}")
        if any(not isinstance(c[k], str) or not c[k] for k in _CK_KEYS):
            raise ConfigError("checkpoints: name, checkpoint, expected_sample_run must be strings")
        if not RUN_NAME_RE.match(c["name"]):
            raise ConfigError(f"checkpoints: name must match {RUN_NAME_RE.pattern}")
        if c["name"] in names:
            raise ConfigError(f"checkpoints: duplicate name {c['name']!r}")
        names.add(c["name"])
        out.append(CheckpointSpec(c["name"], c["checkpoint"], c["expected_sample_run"]))
    return tuple(out)


def _list(d: dict, key: str, ok, what: str) -> tuple:
    v = d[key]
    if not isinstance(v, list | tuple) or not v or not all(ok(x) for x in v):
        raise ConfigError(f"{key}: must be a non-empty list of {what}")
    if len(set(v)) != len(v):
        raise ConfigError(f"{key}: must not contain duplicates")
    return tuple(v)


def config_from_dict(data: Any) -> FittedPriorConfig:
    if not isinstance(data, dict):
        raise ConfigError("config: expected a mapping")
    unknown = set(data) - {f.name for f in fields(FittedPriorConfig)}
    if unknown:
        raise ConfigError(f"config: unknown keys {sorted(unknown)}")
    missing = [k for k in _REQUIRED if k not in data]
    if missing:
        raise ConfigError(f"config: missing required keys {missing}")
    d = dict(data)
    for key in _STRS:
        if key in d and (not isinstance(d[key], str) or not d[key]):
            raise ConfigError(f"{key}: must be a non-empty string")
    if "run_name" in d and not RUN_NAME_RE.match(d["run_name"]):
        raise ConfigError(f"run_name: must match {RUN_NAME_RE.pattern}")
    if "heldout_split" in d and d["heldout_split"] not in ("val", "test"):
        raise ConfigError("heldout_split: must be 'val' or 'test'")
    d["checkpoints"] = _checkpoints(d["checkpoints"])
    for key in ("sampling_seed", "em_seed"):
        if key in d and (not _is_int(d[key]) or d[key] < 0):
            raise ConfigError(f"{key}: must be an integer >= 0")
    for key in ("n_samples", "n_recon", "batch_size", "em_max_iter", "threads"):
        if key in d and (not _is_int(d[key]) or d[key] < 1):
            raise ConfigError(f"{key}: must be an integer >= 1")
    if "figure_rows" in d and (not _is_int(d["figure_rows"]) or not 1 <= d["figure_rows"] <= 64):
        raise ConfigError("figure_rows: must be an integer in 1..64")
    if "iou_threshold" in d:
        if not _is_num(d["iou_threshold"]) or not 0 < d["iou_threshold"] < 1:
            raise ConfigError("iou_threshold: must be a number in (0, 1)")
        d["iou_threshold"] = float(d["iou_threshold"])
    if "temperatures" in d:
        d["temperatures"] = tuple(
            float(t)
            for t in _list(
                d, "temperatures", lambda t: _is_num(t) and 0 < t < 1, "numbers in (0, 1)"
            )
        )
    if "gmm_components" in d:
        d["gmm_components"] = _list(
            d, "gmm_components", lambda k: _is_int(k) and k >= 1, "integers >= 1"
        )
    for key in ("em_tol", "reg_covar", "mem_limit_mb"):
        if key in d:
            if not _is_num(d[key]) or d[key] <= 0:
                raise ConfigError(f"{key}: must be a finite number > 0")
            d[key] = float(d[key])
    if "min_available_mb" in d:
        if not _is_num(d["min_available_mb"]) or d["min_available_mb"] < 0:
            raise ConfigError("min_available_mb: must be a finite number >= 0")
        d["min_available_mb"] = float(d["min_available_mb"])
    if "copy_quantile" in d:
        if not _is_num(d["copy_quantile"]) or not 0 < d["copy_quantile"] <= 0.5:
            raise ConfigError("copy_quantile: must be a number in (0, 0.5]")
        d["copy_quantile"] = float(d["copy_quantile"])
    if "copy_factor" in d:
        if not _is_num(d["copy_factor"]) or d["copy_factor"] < 1:
            raise ConfigError("copy_factor: must be a number >= 1")
        d["copy_factor"] = float(d["copy_factor"])
    return FittedPriorConfig(**d)


def load_config(path: str | Path) -> FittedPriorConfig:
    try:
        data = yaml.safe_load(Path(path).read_text())
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"cannot read config {path}: {e}") from e
    return config_from_dict(data)
