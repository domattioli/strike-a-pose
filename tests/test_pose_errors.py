"""Pose-error breakdown: mirror, views, axes, reproduction, CLI (spec 028 FR-001..FR-003)."""

import csv
import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from strike_a_pose.data import make_split, write_split
from strike_a_pose.datagen.io import load_manifest
from strike_a_pose.datagen.skeleton import SMPL24_JOINT_NAMES
from strike_a_pose.eval import cli, metrics, pose_errors
from strike_a_pose.eval.config import ConfigError
from strike_a_pose.eval.pose_errors import (
    MIRROR_PERM,
    band,
    breakdown,
    joint_errors,
    mirror_joints,
    mirror_perm,
    run_pose_errors,
    swap_labels,
    verdicts,
)
from strike_a_pose.train import cli as train_cli
from strike_a_pose.train import trainer
from strike_a_pose.train.config import load_config
from strike_a_pose.train.trainer import run_training

ROOT = Path(__file__).parents[1]
CFG = ROOT / "configs" / "ae_fixture.yaml"
FIXTURE = ROOT / "tests" / "fixtures" / "smpl_fixture"
SPLIT = ROOT / "splits" / "smpl_fixture.json"
SMALL = {"channels": [4, 4, 4, 4, 4, 4], "latent_dim": 8}
PI = (0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14, 13, 15, 17, 16, 19, 18, 21, 20, 23, 22)


@pytest.fixture(autouse=True)
def _cwd(monkeypatch):
    monkeypatch.chdir(ROOT)  # config paths are repo-relative


@pytest.fixture
def varied(monkeypatch):
    """The fixture's train split is one pose, so no joint varies (no pose target); add a fixed
    per-image offset (seeded per call, so the trainer and the analysis see the same labels)."""
    real = trainer.load_split

    def noisy(*args, **kw):
        a = real(*args, **kw)
        if "joints_world" in a:
            g = torch.Generator().manual_seed(7)
            a["joints_world"] += 0.05 * torch.randn(a["joints_world"].shape, generator=g)
        return a

    monkeypatch.setattr(trainer, "load_split", noisy)
    monkeypatch.setattr(pose_errors, "load_split", noisy)


def _run(tmp_path: Path, root: str = "train", split: Path = SPLIT, **kw) -> Path:
    stop = kw.pop("stop_after_epoch", None)
    over = {
        "epochs": 2, "eval_splits": ["test"], "figure_split": "test",
        "select_weights": "final", "pose_weight": 0.03, "score_train_pose": True,
    } | kw  # fmt: skip
    cfg = load_config(CFG).with_overrides(
        run_root=str(tmp_path / root), split_file=str(split), **SMALL, **over
    )
    return run_training(cfg, stop_after_epoch=stop)


def _manifest_cameras():
    cams = json.loads((FIXTURE / "manifest.json").read_text())["cameras"]
    names = [c["name"] for c in cams]
    yaw = [float(c["yaw_deg"]) for c in cams]
    rot = torch.tensor([c["R"] for c in cams], dtype=torch.float64)
    return names, yaw, rot


def _root_relative_random(n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    t = torch.randn(n, 24, 3, generator=g, dtype=torch.float64) * 0.3
    return t - t[:, 0:1]


def test_mirror_perm():
    assert MIRROR_PERM == PI
    assert all(MIRROR_PERM[MIRROR_PERM[i]] == i for i in range(24))
    for i, p in enumerate(MIRROR_PERM):
        a, b = SMPL24_JOINT_NAMES[i], SMPL24_JOINT_NAMES[p]
        assert a.replace("left_", "side_").replace("right_", "side_") == b.replace(
            "left_", "side_"
        ).replace("right_", "side_")
    unpaired = [
        i for i, n in enumerate(SMPL24_JOINT_NAMES) if not n.startswith(("left_", "right_"))
    ]
    assert len(unpaired) == 6
    assert all(MIRROR_PERM[i] == i for i in unpaired)
    with pytest.raises(ValueError, match="partner"):
        mirror_perm(["pelvis", "left_hip"])


def test_mirror_and_swap():
    j = torch.randn(5, 24, 3, dtype=torch.float64)
    assert torch.equal(mirror_joints(mirror_joints(j)), j)
    m = mirror_joints(j)
    assert torch.equal(m[:, 1, 0], -j[:, 2, 0])
    assert torch.equal(m[:, 1, 1:], j[:, 2, 1:])
    assert torch.equal(swap_labels(j)[:, 1], j[:, 2])
    assert torch.equal(m[:, 15, 0], -j[:, 15, 0])
    assert torch.equal(m[:, 15, 1:], j[:, 15, 1:])


def test_joint_errors_match_mpjpe():
    g = torch.Generator().manual_seed(3)
    p = torch.randn(7, 24, 3, generator=g, dtype=torch.float64)
    t = torch.randn(7, 24, 3, generator=g, dtype=torch.float64) + 2.0
    assert torch.equal(joint_errors(p, t).mean(1), metrics.mpjpe(p, t))


def test_breakdown_perfect_and_mirrored():
    names, yaw, rot = _manifest_cameras()
    t = _root_relative_random(16)
    cam = torch.arange(16) % 8
    r = breakdown(t.clone(), t, cam, names, yaw, rot)
    assert r["plain_mm"] == 0
    assert r["mirror_gain_mm"] == 0
    assert r["flip_fraction"] == 0
    assert all(v["samples"] == 2 for v in r["by_view"].values())
    assert len(r["by_view"]) == 8
    assert r["view_spread_mm"] == 0
    r = breakdown(mirror_joints(t), t, cam, names, yaw, rot)
    assert r["flip_fraction"] == 1
    assert r["mirror_tolerant_mm"] == pytest.approx(0, abs=1e-9)
    assert r["plain_mm"] == pytest.approx(r["mirror_distance_mm"])
    assert r["mirror_gain_mm"] == pytest.approx(r["plain_mm"])


@pytest.mark.parametrize(
    ("rot", "shift"),
    [
        (torch.eye(3, dtype=torch.float64), (0.0, 0.0, 0.012)),
        # 90 degrees about y: world x becomes camera depth (z' = -x)
        (torch.tensor([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=torch.float64), (0.012, 0, 0)),
    ],
)
def test_axis_decomposition(rot, shift):
    t = torch.zeros(1, 24, 3, dtype=torch.float64)
    p = t.clone()
    p[0, 5] = torch.tensor(shift, dtype=torch.float64)
    r = breakdown(p, t, torch.tensor([0]), ["Front_0"], [0.0], rot[None])
    assert r["axis_oracle_mm"]["depth"] == pytest.approx(0)
    assert r["axis_oracle_gain_mm"]["image_x"] == pytest.approx(0)
    assert r["axis_oracle_gain_mm"]["image_y"] == pytest.approx(0)
    assert r["depth_excess_mm"] == pytest.approx(12 / 24)
    assert r["axis_rms_mm"]["depth"] == pytest.approx(12 / 24**0.5)
    assert r["axis_rms_mm"]["image_x"] == pytest.approx(0)


def test_view_groups():
    names, yaw, rot = _manifest_cameras()
    cam = torch.tensor([0, 0, 0, 1, 2, 3, 4, 5, 6, 7])
    shifts = [0.09, 0.10, 0.11, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07]
    t = _root_relative_random(10, seed=1)
    p = t.clone()
    for i, s in enumerate(shifts):
        p[i, 5, 0] += s
    r = breakdown(p, t, cam, names, yaw, rot)
    mm = lambda s: s / 24 * 1000.0  # noqa: E731  (one joint off by s metres, of 24)
    assert r["worst_view"] == names[0]
    assert r["best_view"] == names[1]
    assert r["view_spread_mm"] == pytest.approx(mm(0.10 - 0.01))
    axis = [0.10, 0.02, 0.04, 0.06]  # views at yaw 0 / 90 / 180 / 270
    diag = [0.01, 0.03, 0.05, 0.07]
    assert r["axis_minus_diagonal_mm"] == pytest.approx(mm(sum(axis) / 4 - sum(diag) / 4))
    assert r["by_view"][names[0]]["samples"] == 3
    assert r["by_view"][names[1]]["sd_mm"] is None
    assert r["by_view"][names[0]]["sd_mm"] == pytest.approx(mm(0.01))
    assert r["a2_noise_mm"] == pytest.approx(2.85 * mm(0.01) / 1**0.5)


def _split(rec, ok, gain=0.0, spread=0.0, excess=0.0, noise=None):
    return {
        "recorded_mm": rec, "a0_reproduced": ok, "mirror_gain_mm": gain,
        "view_spread_mm": spread, "depth_excess_mm": excess, "a2_noise_mm": noise,
    }  # fmt: skip


def test_band_and_verdicts():
    for value, label in [(4.2, "U"), (5.0, "U"), (2.09, "D"), (1.0, "D"), (3.0, "UNCLEAR")]:
        assert band(value, 4.2, 2.09, "U", "D") == label
    none = verdicts({"test": _split(None, False), "train": _split(None, False)})
    assert none["A0"] == "NO_RECORD"
    assert none["A1"].startswith("NOT_APPLIED")
    off = verdicts({"test": _split(79.0, True), "train": _split(68.0, False)})
    assert off["A0"] == "NOT_REPRODUCED"
    assert all(off[k].startswith("NOT_APPLIED") for k in ("A1", "A2", "A3"))
    ok = {"train": _split(68.0, True)}

    def at(**kw):
        return verdicts({"test": _split(79.0, True, **kw)} | ok)

    assert at()["A0"] == "REPRODUCED"
    assert at(gain=4.2)["A1"] == "MIRROR_MATERIAL"
    assert at(gain=2.09)["A1"] == "MIRROR_MINOR"
    assert at(gain=3.0)["A1"] == "UNCLEAR"
    assert at(spread=8.4)["A2"] == "VIEW_DEPENDENT"
    assert at(spread=4.2)["A2"] == "VIEW_FLAT"
    assert at(spread=6.0)["A2"] == "UNCLEAR"
    assert at(excess=4.2)["A3"] == "DEPTH_MATERIAL"
    assert at(excess=2.09)["A3"] == "DEPTH_MINOR"
    assert at(noise=4.3)["A2_within_noise"] is True
    assert at(noise=4.2)["A2_within_noise"] is False
    assert at(noise=None)["A2_within_noise"] is False
    no_test = verdicts(ok)
    assert no_test["A0"] == "REPRODUCED"
    assert no_test["A1"] == "NOT_APPLIED (no test split)"


def test_run_reproduces_metrics(tmp_path, varied):
    d = _run(tmp_path)
    out = run_pose_errors(d, run_root=tmp_path / "pe", run_name="pe")
    rec = json.loads((out / "pose_errors.json").read_text())
    m = json.loads((d / "metrics.json").read_text())
    assert rec["complete"] is True
    assert rec["verdicts"]["A0"] == "REPRODUCED"
    recorded = {
        "test": m["splits"]["test"]["pose_head"]["mpjpe_mm"],
        "train": m["train_fit"]["pose_head"]["mpjpe_mm"],
    }
    assert set(rec["splits"]) == {"test", "train"}
    for name, s in rec["splits"].items():
        assert s["recorded_mm"] == recorded[name]
        assert s["a0_exact"] is True
        assert s["samples"] == 8
        assert s["poses"] == 1
        assert len(s["by_view"]) == 8
        assert all(v["samples"] == 1 for v in s["by_view"].values())
        assert list(s["by_joint"]) == sorted(SMPL24_JOINT_NAMES)  # sorted keys on disk
        assert set(s["by_joint"]) == set(SMPL24_JOINT_NAMES)
        assert s["by_joint"]["pelvis"] == 0
    assert rec["source"]["epoch"] == 2
    assert rec["source"]["select_weights"] == "final"
    assert rec["definitions"]["mirror_perm"] == list(MIRROR_PERM)
    assert (out / "config.yaml").is_file()
    assert (out / "run_info.json").is_file()
    assert not (out / "pose_errors.json.tmp").exists()


def _empty(root: Path) -> bool:
    return not root.exists() or not any(root.iterdir())


def test_refusals(tmp_path, varied):
    pe = tmp_path / "pe"
    d = _run(tmp_path)
    no_metrics = tmp_path / "no_metrics"
    shutil.copytree(d, no_metrics)
    (no_metrics / "metrics.json").unlink()
    with pytest.raises(ConfigError, match="metrics.json"):
        run_pose_errors(no_metrics, run_root=pe)
    sp = tmp_path / "val_split.json"
    write_split(make_split(load_manifest(FIXTURE), 0, (0.5, 0.5, 0.0)), sp)
    best = _run(tmp_path, "best", split=sp, select_weights="best_val", eval_splits=["val"],
                figure_split="val")  # fmt: skip
    with pytest.raises(ConfigError, match="select_weights"):
        run_pose_errors(best, run_root=pe)
    nohead = _run(tmp_path, "nohead", pose_weight=0.0, score_train_pose=False)
    with pytest.raises(ConfigError, match="pose head"):
        run_pose_errors(nohead, run_root=pe)
    for bad in (("test", "bogus"), ("test", "test"), (), ("val",)):
        with pytest.raises(ConfigError):
            run_pose_errors(d, splits=bad, run_root=pe)
    assert _empty(pe)


def test_cli_pose_errors(tmp_path, varied, capsys):
    d = _run(tmp_path)
    argv = ["pose-errors", "--run-dir", str(d), "--run-root", str(tmp_path / "pe"),
            "--run-name", "pe"]  # fmt: skip
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert "wrote" in out
    assert "A0 REPRODUCED" in out
    assert cli.main(["pose-errors", "--run-dir", str(tmp_path / "nope")]) == 2


def _rows(d: Path) -> list[dict]:
    with (d / "history.csv").open() as fh:
        return [{k: v for k, v in r.items() if k != "epoch_s"} for r in csv.DictReader(fh)]


def test_long_horizon_resume_equals_uninterrupted(tmp_path, varied):
    full = _run(tmp_path, "full", epochs=6)
    cut = _run(tmp_path, "cut", epochs=6, stop_after_epoch=2)
    assert train_cli.main(["--resume", str(cut)]) == 0
    assert _rows(cut) == _rows(full)
    assert len(_rows(full)) == 6
    a = json.loads((cut / "metrics.json").read_text())
    b = json.loads((full / "metrics.json").read_text())
    assert a["splits"] == b["splits"]
    assert a["train_fit"] == b["train_fit"]
    assert math.isfinite(a["train_fit"]["pose_head"]["mpjpe_mm"])


def test_training_code_untouched_028():
    ok = subprocess.run(["git", "rev-parse", "--verify", "d16a744^{commit}"], capture_output=True)
    if ok.returncode != 0:
        pytest.skip("commit d16a744 not available")
    r = subprocess.run(
        ["git", "diff", "--quiet", "d16a744", "--", "src/strike_a_pose/train/__init__.py",
         "src/strike_a_pose/train/cli.py", "src/strike_a_pose/train/guards.py",
         "src/strike_a_pose/train/objective.py", "uv.lock", "pyproject.toml"],
    )  # fmt: skip  # spec 031: config.py, trainer.py, disk_images.py may change
    assert r.returncode == 0
