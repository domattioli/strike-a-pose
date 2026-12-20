"""Pose-limit keys: head width, train-pose subset, train fit (spec 026 FR-001..FR-004)."""

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from strike_a_pose.data import PoseImageDataset, make_split, parse_sample_id, write_split
from strike_a_pose.data.split import SplitError, train_pose_subset
from strike_a_pose.datagen.io import load_manifest
from strike_a_pose.eval.config import ConfigError
from strike_a_pose.models import PoseHead
from strike_a_pose.runlog import seed_everything
from strike_a_pose.train import trainer
from strike_a_pose.train.cli import main
from strike_a_pose.train.config import (
    LEGACY_VALUES,
    TrainConfig,
    config_from_dict,
    load_config,
)
from strike_a_pose.train.trainer import run_training

ROOT = Path(__file__).parents[1]
CFG = ROOT / "configs" / "ae_fixture.yaml"
FIXTURE = ROOT / "tests" / "fixtures" / "smpl_fixture"
SPLIT = ROOT / "splits" / "smpl_fixture.json"
SMALL = {"channels": [4, 4, 4, 4, 4, 4], "latent_dim": 8}
BASE = {"dataset_dir": "d", "split_file": "s"}


@pytest.fixture(autouse=True)
def _cwd(monkeypatch):
    monkeypatch.chdir(ROOT)  # config paths are repo-relative


@pytest.fixture
def varied(monkeypatch):
    """The fixture's train split is one pose, so no joint varies (no pose target); add a fixed
    per-image offset (seeded per call, so repeats and resumes see the same labels)."""
    real = trainer.load_split

    def noisy(*args, **kw):
        a = real(*args, **kw)
        if "joints_world" in a:
            g = torch.Generator().manual_seed(7)
            a["joints_world"] += 0.05 * torch.randn(a["joints_world"].shape, generator=g)
        return a

    monkeypatch.setattr(trainer, "load_split", noisy)


def _rows(d: Path) -> list[dict]:
    with (d / "history.csv").open() as fh:
        return [{k: v for k, v in r.items() if k != "epoch_s"} for r in csv.DictReader(fh)]


def _metrics(d: Path) -> dict:
    return json.loads((d / "metrics.json").read_text())


def _cfg(tmp_path: Path, root: str, **kw) -> TrainConfig:
    """Fixture images with a val pose (train 1 / val 1 / test 0: the committed fixture split
    has an empty val, hence no best.pt); only val is scored."""
    sp = tmp_path / "val_split.json"
    if not sp.exists():
        write_split(make_split(load_manifest(FIXTURE), 0, (0.5, 0.5, 0.0)), sp)
    return load_config(CFG).with_overrides(
        run_root=str(tmp_path / root), split_file=str(sp), epochs=3,
        eval_splits=["val"], figure_split="val", **SMALL, **kw,
    )  # fmt: skip


def _all_train_split(tmp_path: Path) -> Path:
    """Both fixture poses in train, val and test empty (spec 026 T010)."""
    sp = tmp_path / "all_train.json"
    if not sp.exists():
        write_split(make_split(load_manifest(FIXTURE), 0, (1.0, 0.0, 0.0)), sp)
    return sp


def _all_train_cfg(tmp_path: Path, root: str, **kw) -> TrainConfig:
    return load_config(CFG).with_overrides(
        run_root=str(tmp_path / root), split_file=str(_all_train_split(tmp_path)),
        eval_splits=["val"], figure_split="val", select_weights="final", **SMALL,
        **({"epochs": 2} | kw),
    )  # fmt: skip


def test_defaults_and_legacy():
    c = TrainConfig(**BASE)
    assert c.pose_head_hidden == (256, 256)
    assert c.train_pose_fraction == 1.0
    assert c.score_train_pose is False
    assert c.to_dict()["pose_head_hidden"] == [256, 256]
    assert LEGACY_VALUES["pose_head_hidden"] == [256, 256]
    assert LEGACY_VALUES["train_pose_fraction"] == 1.0
    assert LEGACY_VALUES["score_train_pose"] is False
    got = config_from_dict(BASE | {"pose_weight": 0.03, "pose_head_hidden": [64, 32]})
    assert got.pose_head_hidden == (64, 32)


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"pose_weight": 0.03, "pose_head_hidden": []}, "pose_head_hidden"),
        ({"pose_weight": 0.03, "pose_head_hidden": [0]}, "pose_head_hidden"),
        ({"pose_weight": 0.03, "pose_head_hidden": "256"}, "pose_head_hidden"),
        ({"pose_weight": 0.03, "pose_head_hidden": [256, 1.5]}, "pose_head_hidden"),
        ({"pose_weight": 0.03, "pose_head_hidden": [True]}, "pose_head_hidden"),
        ({"train_pose_fraction": 0}, "train_pose_fraction"),
        ({"train_pose_fraction": -0.1}, "train_pose_fraction"),
        ({"train_pose_fraction": 1.5}, "train_pose_fraction"),
        ({"train_pose_fraction": float("nan")}, "train_pose_fraction"),
        ({"train_pose_fraction": True}, "train_pose_fraction"),
        ({"train_pose_fraction": "half"}, "train_pose_fraction"),
        ({"score_train_pose": "yes"}, "score_train_pose"),
        ({"pose_weight": 0.0, "pose_head_hidden": [512]}, "needs pose_weight > 0"),
        ({"pose_weight": 0.0, "score_train_pose": True}, "needs pose_weight > 0"),
    ],
)
def test_invalid_keys(kw, match):
    with pytest.raises(ConfigError, match=match):
        config_from_dict(BASE | kw)


def test_train_pose_subset():
    poses = list(range(100))[::-1]
    q25 = train_pose_subset(poses, 0.25)
    assert len(q25) == 25
    assert q25 == sorted(q25)
    assert len(set(q25)) == 25
    assert set(q25) <= set(poses)
    assert train_pose_subset(poses, 0.25) == q25
    q50 = train_pose_subset(poses, 0.5)
    assert len(q50) == 50
    assert set(q25) <= set(q50)
    assert train_pose_subset(poses, 1.0) == sorted(poses)
    assert train_pose_subset(poses, 0.25, seed=1) != q25
    assert train_pose_subset([3, 1, 2], 1.0) == [1, 2, 3]
    for bad in (0, 1.5, float("nan")):
        with pytest.raises(SplitError):
            train_pose_subset(poses, bad)
    with pytest.raises(SplitError):
        train_pose_subset([5], 0.4)  # rounds to no pose
    torch_before, np_before = torch.get_rng_state(), np.random.get_state()[1].copy()
    train_pose_subset(poses, 0.25)
    assert torch.equal(torch.get_rng_state(), torch_before)
    assert np.array_equal(np.random.get_state()[1], np_before)


def test_restrict_poses(tmp_path):
    ds = PoseImageDataset(FIXTURE, split="train", split_file=_all_train_split(tmp_path))
    poses = sorted({parse_sample_id(i)[0] for i in ds.sample_ids})
    assert len(poses) == 2
    n = len(ds)
    sub = ds.restrict_poses([poses[1]])
    assert len(sub) == n // 2
    assert all(parse_sample_id(i)[0] == poses[1] for i in sub.sample_ids)
    assert sub.sample_ids == [i for i in ds.sample_ids if parse_sample_id(i)[0] == poses[1]]
    assert torch.equal(sub[0]["image"], ds[ds.sample_ids.index(sub.sample_ids[0])]["image"])
    assert len(ds) == n
    with pytest.raises(ValueError):
        ds.restrict_poses([10_000])


def test_default_head_bit_identical():
    seed_everything(0)
    a = PoseHead(8)
    seed_everything(0)
    b = PoseHead(8, (256, 256))
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    wide = PoseHead(8, (32, 32, 32))
    assert wide.hidden == (32, 32, 32)
    shapes = [tuple(m.weight.shape) for m in wide.net if isinstance(m, torch.nn.Linear)]
    assert shapes == [(32, 8), (32, 32), (32, 32), (72, 32)]


def test_default_keys_run_identical(tmp_path, varied):
    a = run_training(_cfg(tmp_path, "a", pose_weight=0.03))
    b = run_training(
        _cfg(
            tmp_path,
            "b",
            pose_weight=0.03,
            pose_head_hidden=[256, 256],
            train_pose_fraction=1.0,
            score_train_pose=False,
        )  # fmt: skip
    )
    ma, mb = _metrics(a), _metrics(b)
    assert _rows(a) == _rows(b)
    assert ma["splits"] == mb["splits"]
    assert set(ma) == set(mb)
    assert set(ma["training"]) == set(mb["training"])
    assert "train_fit" not in mb
    assert "train_pose_fraction" not in mb["training"]
    assert mb["pose_head"]["hidden"] == [256, 256]


def test_wide_head_run(tmp_path, varied):
    d = run_training(_cfg(tmp_path, "wide", pose_weight=0.03, pose_head_hidden=[16, 16, 16]))
    m = _metrics(d)
    assert m["pose_head"]["hidden"] == [16, 16, 16]
    assert m["pose_head"]["parameters"] == 8 * 16 + 16 + 2 * (16 * 16 + 16) + 16 * 72 + 72
    assert torch.load(d / "checkpoint.pt")["pose_head_hparams"]["hidden"] == [16, 16, 16]
    base = run_training(_cfg(tmp_path, "base", pose_weight=0.03))
    assert _rows(d) != _rows(base)


def test_wide_head_resume_equals_uninterrupted(tmp_path, varied):
    kw = {"pose_weight": 0.03, "pose_head_hidden": [16, 16, 16]}
    full = run_training(_cfg(tmp_path, "full", **kw))
    d = run_training(_cfg(tmp_path, "cut", **kw), stop_after_epoch=1)
    assert main(["--resume", str(d)]) == 0
    assert _rows(d) == _rows(full)
    ha = torch.load(d / "checkpoint.pt")["pose_head"]
    hb = torch.load(full / "checkpoint.pt")["pose_head"]
    assert ha.keys() == hb.keys()
    assert all(torch.equal(ha[k], hb[k]) for k in hb)


def test_train_fit_scored(tmp_path, varied):
    on = run_training(_cfg(tmp_path, "on", pose_weight=0.03, score_train_pose=True))
    off = run_training(_cfg(tmp_path, "off", pose_weight=0.03, score_train_pose=False))
    mon, moff = _metrics(on), _metrics(off)
    assert _rows(on) == _rows(off)
    assert mon["splits"] == moff["splits"]
    fit = mon["train_fit"]
    assert fit["samples"] == mon["training"]["train_samples"]
    assert fit["poses"] == mon["training"]["train_poses"]
    assert math.isfinite(fit["pose_head"]["mpjpe_mm"])
    assert "train_fit" not in moff


def test_subset_run(tmp_path, varied):
    kw = {"pose_weight": 0.03, "score_train_pose": True}
    cfg = _all_train_cfg(tmp_path, "half", train_pose_fraction=0.5, **kw)
    m = _metrics(run_training(cfg))
    t = m["training"]
    assert t["train_poses"] == 1
    assert t["train_samples"] == 8
    assert t["train_pose_fraction"] == 0.5
    assert t["steps"] == 2 * math.ceil(8 / cfg.batch_size)
    assert m["train_fit"]["samples"] == 8
    full = _metrics(run_training(_all_train_cfg(tmp_path, "full", train_pose_fraction=1.0, **kw)))
    assert full["training"]["train_poses"] == 2
    assert full["training"]["train_samples"] == 16


def test_subset_resume_equals_uninterrupted(tmp_path, varied):
    kw = {"pose_weight": 0.03, "score_train_pose": True, "train_pose_fraction": 0.5, "epochs": 3}
    full = run_training(_all_train_cfg(tmp_path, "full", **kw))
    d = run_training(_all_train_cfg(tmp_path, "cut", **kw), stop_after_epoch=1)
    assert main(["--resume", str(d)]) == 0
    assert _rows(d) == _rows(full)


def test_subset_too_small_refused(tmp_path, varied):
    cfg = _all_train_cfg(tmp_path, "tiny", pose_weight=0.03, train_pose_fraction=0.2)
    with pytest.raises(ConfigError, match="train_pose_fraction"):
        run_training(cfg)
    root = tmp_path / "tiny"
    assert not root.exists() or not any(root.iterdir())


def test_pre_026_run_dir_resumes(tmp_path, varied):
    full = run_training(_cfg(tmp_path, "full", pose_weight=0.03))
    d = run_training(_cfg(tmp_path, "cut", pose_weight=0.03), stop_after_epoch=1)
    keys = ("pose_head_hidden", "train_pose_fraction", "score_train_pose")
    c = yaml.safe_load((d / "config.yaml").read_text())
    for k in keys:
        del c[k]
    (d / "config.yaml").write_text(yaml.safe_dump(c))
    ck = torch.load(d / "checkpoint.pt")
    for k in keys:
        del ck["config"][k]
    torch.save(ck, d / "checkpoint.pt")
    assert main(["--resume", str(d)]) == 0
    assert _rows(d) == _rows(full)
