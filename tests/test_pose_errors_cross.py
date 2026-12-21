"""Cross-dataset pose-errors: identical copy, other poses, refusals, CLI (spec 029 FR-003)."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import torch
import yaml

from strike_a_pose.data.split import manifest_content_sha256
from strike_a_pose.datagen.io import load_manifest, write_json
from strike_a_pose.eval import cli, pose_errors
from strike_a_pose.eval.config import ConfigError
from strike_a_pose.eval.pose_errors import run_pose_errors
from strike_a_pose.train import trainer
from strike_a_pose.train.config import load_config
from strike_a_pose.train.trainer import run_training

ROOT = Path(__file__).parents[1]
CFG = ROOT / "configs" / "ae_fixture.yaml"
FIXTURE = ROOT / "tests" / "fixtures" / "smpl_fixture"
SPLIT = ROOT / "splits" / "smpl_fixture.json"
SMALL = {"channels": [4, 4, 4, 4, 4, 4], "latent_dim": 8}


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


def _copy(tmp_path: Path, name: str, edit=None, swap: bool = False) -> tuple[Path, Path]:
    """A copy of the fixture dataset (``edit(manifest)`` may change its manifest) and a split
    file for it: the committed fixture split with the content hash recomputed; ``swap`` swaps
    the test and train pose lists (and counts)."""
    dst = tmp_path / name
    shutil.copytree(FIXTURE, dst)
    if edit is not None:
        m = load_manifest(dst)
        edit(m)
        write_json(dst / "manifest.json", m)
    split = json.loads(SPLIT.read_text())
    split["manifest_content_sha256"] = manifest_content_sha256(load_manifest(dst))
    if swap:
        p, c = split["poses"], split["counts"]
        p["test"], p["train"] = p["train"], p["test"]
        c["test"], c["train"] = c["train"], c["test"]
    path = tmp_path / f"{name}.json"
    write_json(path, split)
    return dst, path


def _record(out: Path) -> dict:
    return json.loads((out / "pose_errors.json").read_text())


def test_cross_identical_copy_reproduces(tmp_path, varied):
    d = _run(tmp_path)
    copy, split = _copy(tmp_path, "copy")
    own = _record(run_pose_errors(d, run_root=tmp_path / "pe", run_name="own"))
    out = run_pose_errors(
        d, run_root=tmp_path / "pe", run_name="x", dataset_dir=copy, split_file=split
    )
    rec = _record(out)
    assert rec["verdicts"]["A0"] == "REPRODUCED"
    for name in ("test", "train"):
        s = rec["splits"][name]
        assert s["a0_exact"] is True
        assert s["same_poses_as_run"] is True
        assert s["plain_mm"] == own["splits"][name]["plain_mm"]
    assert rec["cross"]["same_poses"] == {"test": True, "train": True}
    assert rec["cross"]["run_dataset"] == "smpl_fixture"
    cfg = yaml.safe_load((out / "config.yaml").read_text())
    assert cfg["dataset_dir"] == str(copy)
    assert cfg["split_file"] == str(split)
    assert rec["dataset"]["split_file_sha256"] == hashlib.sha256(split.read_bytes()).hexdigest()


def test_cross_other_poses(tmp_path, varied):
    d = _run(tmp_path)
    copy, split = _copy(tmp_path, "swapped", swap=True)
    rec = _record(
        run_pose_errors(
            d, run_root=tmp_path / "pe", run_name="x", dataset_dir=copy, split_file=split
        )
    )
    for name in ("test", "train"):
        assert rec["splits"][name]["recorded_mm"] is None
        assert rec["splits"][name]["same_poses_as_run"] is False
    assert rec["verdicts"]["A0"] == "NO_RECORD"
    assert rec["verdicts"]["A1"].startswith("NOT_APPLIED")


def _nonempty(root: Path) -> bool:
    return root.exists() and any(root.iterdir())


def test_cross_refusals(tmp_path, varied):
    pe = tmp_path / "pe"
    d = _run(tmp_path)
    copy, split = _copy(tmp_path, "copy")
    with pytest.raises(ConfigError):
        run_pose_errors(d, run_root=pe, dataset_dir=copy)
    with pytest.raises(ConfigError):
        run_pose_errors(d, run_root=pe, split_file=split)

    def camera(m):
        m["cameras"][0]["K"][0][0] += 1.0

    def height(m):
        m["config"]["image"]["height"] += 1

    bad, bad_split = _copy(tmp_path, "camera", edit=camera)
    with pytest.raises(ConfigError, match="does not render"):
        run_pose_errors(d, run_root=pe, dataset_dir=bad, split_file=bad_split)
    bad, bad_split = _copy(tmp_path, "height", edit=height)
    with pytest.raises(ConfigError, match="does not render"):
        run_pose_errors(d, run_root=pe, dataset_dir=bad, split_file=bad_split)
    assert not _nonempty(pe)


def test_no_cross_output_unchanged(tmp_path, varied):
    d = _run(tmp_path)
    out = run_pose_errors(d, run_root=tmp_path / "pe", run_name="own")
    cfg = yaml.safe_load((out / "config.yaml").read_text())
    assert set(cfg) == {"run_dir", "splits", "run_root", "run_name", "checkpoint", "batch_size"}
    rec = _record(out)
    assert "cross" not in rec
    assert all("same_poses_as_run" not in s for s in rec["splits"].values())


def test_cli_pose_errors_cross(tmp_path, varied, capsys):
    d = _run(tmp_path)
    copy, split = _copy(tmp_path, "copy")
    argv = ["pose-errors", "--run-dir", str(d), "--run-root", str(tmp_path / "pe"),
            "--run-name", "x"]  # fmt: skip
    assert cli.main([*argv, "--dataset-dir", str(copy), "--split-file", str(split)]) == 0
    out = capsys.readouterr().out
    assert "A0 REPRODUCED" in out
    assert "cross:" in out
    assert cli.main([*argv, "--dataset-dir", str(copy)]) == 2


def test_training_code_untouched_029():
    ok = subprocess.run(["git", "rev-parse", "--verify", "d16a744^{commit}"], capture_output=True)
    if ok.returncode != 0:
        pytest.skip("commit d16a744 not available")
    r = subprocess.run(
        ["git", "diff", "--quiet", "d16a744", "--", "src/strike_a_pose/train/__init__.py",
         "src/strike_a_pose/train/cli.py", "src/strike_a_pose/train/guards.py",
         "src/strike_a_pose/train/objective.py", "uv.lock", "pyproject.toml"],
    )  # fmt: skip  # spec 031: config.py, trainer.py, disk_images.py may change
    assert r.returncode == 0
    ok = subprocess.run(["git", "rev-parse", "--verify", "9c9ece1^{commit}"], capture_output=True)
    if ok.returncode != 0:
        pytest.skip("commit 9c9ece1 not available")
    r = subprocess.run(
        ["git", "diff", "--quiet", "9c9ece1", "--", "src/strike_a_pose/data/split.py",
         "src/strike_a_pose/data/dataset.py", "src/strike_a_pose/data/__init__.py"],
    )  # fmt: skip
    assert r.returncode == 0
