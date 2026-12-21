"""Disk loader for the train images (spec 031 FR-001 to FR-005)."""

import csv
import importlib
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest
import torch
import yaml

from strike_a_pose.data import PoseImageDataset
from strike_a_pose.eval.baselines import image_mean
from strike_a_pose.eval.config import ConfigError
from strike_a_pose.train import trainer
from strike_a_pose.train.config import (
    LEGACY_VALUES,
    TrainConfig,
    config_from_dict,
    load_config,
    load_run_config,
)
from strike_a_pose.train.disk_images import PACKED, DiskImages
from strike_a_pose.train.trainer import load_split, resume_training, run_training

ROOT = Path(__file__).parents[1]
FIX = ROOT / "configs" / "ae_fixture.yaml"
FIXTURE = ROOT / "tests" / "fixtures" / "smpl_fixture"
SPLIT = ROOT / "splits" / "smpl_fixture.json"
HEAD = dict(pose_weight=0.03, score_train_pose=True, select_weights="final")
BASE = "d16a744"


@pytest.fixture(autouse=True)
def _cwd(monkeypatch):
    monkeypatch.chdir(ROOT)  # config paths are repo-relative


def _vary(monkeypatch, module):
    """Noise on the world joints (the fixture train pose has none that varies), as
    ``tests/test_train_grad.py``: the same values for every trainer module patched."""
    real = module.load_split

    def noisy(*args, **kw):
        a = real(*args, **kw)
        if "joints_world" in a:
            g = torch.Generator().manual_seed(7)
            a["joints_world"] += 0.05 * torch.randn(a["joints_world"].shape, generator=g)
        return a

    monkeypatch.setattr(module, "load_split", noisy)


def _cfg(**kw) -> TrainConfig:
    return config_from_dict({**load_config(FIX).to_dict(), **kw})


def _hist(d: Path) -> list[dict]:
    with open(d / "history.csv", newline="") as fh:
        return [{k: v for k, v in r.items() if k != "epoch_s"} for r in csv.DictReader(fh)]


def _weights(d: Path) -> dict:
    ck = torch.load(d / "checkpoint.pt", map_location="cpu", weights_only=True)
    return {k: ck[k] for k in ("model", "pose_head") if k in ck}


def _same_weights(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(
        a[k].keys() == b[k].keys() and all(torch.equal(a[k][n], b[k][n]) for n in a[k]) for k in a
    )


def test_disk_images_roundtrip(tmp_path):
    g = torch.Generator().manual_seed(1)
    x = torch.randint(0, 256, (37, 1, 8, 6), dtype=torch.uint8, generator=g)
    path = tmp_path / PACKED
    d = DiskImages.create(path, tuple(x.shape))
    for i in range(0, 37, 5):
        d[i : i + 5] = x[i : i + 5]
    perm = torch.randperm(37, generator=torch.Generator().manual_seed(0))
    for i in range(0, 37, 4):
        a, b = d[i : i + 4], d[perm[i : i + 4]]
        assert torch.equal(a, x[i : i + 4]) and torch.equal(b, x[perm[i : i + 4]])
        assert a.dtype == b.dtype == torch.uint8 and a.is_contiguous() and b.is_contiguous()
    assert d[5:5].shape[0] == 0
    assert d.shape == x.shape
    assert torch.equal(image_mean(d.reshape(37, -1), 5), image_mean(x.reshape(37, -1), 5))
    d.close()
    d2 = DiskImages(path, tuple(x.shape))
    assert torch.equal(d2[0:37], x)
    d2.close()
    with pytest.raises(ValueError):
        DiskImages(path, (36, 1, 8, 6))
    d3 = DiskImages(path, tuple(x.shape))
    with pytest.raises(IndexError):
        d3[torch.tensor([37])]
    with pytest.raises(TypeError):
        d3[torch.tensor([0.0, 1.0])]
    with pytest.raises(ValueError):
        d3[0:10:2]
    d3.close()
    path.write_bytes(b"\x01" * (37 * 48 + 100))  # an existing longer file
    DiskImages.create(path, tuple(x.shape)).close()
    assert path.stat().st_size == 37 * 48
    assert PACKED == "train_images.u8"


def test_load_split_images_to(tmp_path):
    ds = PoseImageDataset(FIXTURE, split="train", split_file=SPLIT)
    torch.manual_seed(0)
    a = load_split(ds, 4, joints=True)
    s1 = torch.get_rng_state()
    torch.manual_seed(0)
    b = load_split(ds, 4, joints=True, images_to=tmp_path / PACKED)
    s2 = torch.get_rng_state()
    assert torch.equal(s1, s2)  # the same global RNG draws
    assert a.keys() == b.keys()
    for k in a:
        if k != "image":
            assert torch.equal(a[k], b[k]) if isinstance(a[k], torch.Tensor) else a[k] == b[k], k
    assert isinstance(b["image"], DiskImages)
    assert torch.equal(b["image"][0 : a["n"]], a["image"])


def test_config_train_images(tmp_path):
    assert load_config(FIX).train_images == "memory"
    assert _cfg(train_images="disk", context_pca_k=None).train_images == "disk"
    with pytest.raises(ConfigError, match="train_images"):
        _cfg(train_images="ram")
    with pytest.raises(ConfigError, match="train_images"):
        _cfg(train_images="disk", context_pca_k=4)
    assert LEGACY_VALUES["train_images"] == "memory"
    d = load_config(FIX).to_dict()
    d.pop("train_images")
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(d))
    assert load_run_config(p).train_images == "memory"


def test_disk_run_equals_memory_run(tmp_path, monkeypatch):
    _vary(monkeypatch, trainer)
    mem = run_training(_cfg(**HEAD, context_pca_k=None, run_root=str(tmp_path / "m")))
    dsk = run_training(
        _cfg(**HEAD, context_pca_k=None, train_images="disk", run_root=str(tmp_path / "d"))
    )
    assert (mem / "metrics.json").read_bytes() == (dsk / "metrics.json").read_bytes()
    assert _hist(mem) == _hist(dsk)
    assert _same_weights(_weights(mem), _weights(dsk))
    assert not (dsk / PACKED).exists()
    cm, cd = (yaml.safe_load((d / "config.yaml").read_text()) for d in (mem, dsk))
    for c in (cm, cd):
        c.pop("run_root")
    assert (cm.pop("train_images"), cd.pop("train_images")) == ("memory", "disk")
    assert cm == cd


def test_disk_resume_equals_memory_run(tmp_path, monkeypatch):
    _vary(monkeypatch, trainer)
    mem = run_training(_cfg(**HEAD, context_pca_k=None, run_root=str(tmp_path / "m")))
    cfg = _cfg(**HEAD, context_pca_k=None, train_images="disk", run_root=str(tmp_path / "d"))
    d = run_training(cfg, stop_after_epoch=4)
    assert (d / PACKED).exists()  # a stopped session leaves the pack
    resume_training(d)
    assert (mem / "metrics.json").read_bytes() == (d / "metrics.json").read_bytes()
    assert _hist(mem) == _hist(d)
    assert _same_weights(_weights(mem), _weights(d))
    assert not (d / PACKED).exists()
    starts = [s["start_epoch"] for s in _run_info(d)["sessions"]]
    assert starts == [1, 5]


def _run_info(d: Path) -> dict:
    import json

    return json.loads((d / "run_info.json").read_text())


def _git_ok(*args) -> bool:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True).returncode == 0


def _git_out(*args) -> list[str]:
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True)
    return [x for x in r.stdout.splitlines() if x]


@pytest.mark.parametrize("cfgkw", [{}, HEAD], ids=["pca", "head"])
def test_default_path_matches_d16a744(tmp_path, monkeypatch, cfgkw):
    if not _git_ok("cat-file", "-e", BASE):
        pytest.skip(f"{BASE} not available")
    tar = tmp_path / "old.tar"
    subprocess.run(
        ["git", "archive", BASE, "-o", str(tar), "src/strike_a_pose/train"], cwd=ROOT, check=True
    )
    with tarfile.open(tar) as tf:
        tf.extractall(tmp_path / "x", filter="data")
    pkgs = tmp_path / "pkgs"
    pkgs.mkdir()
    shutil.copytree(tmp_path / "x" / "src" / "strike_a_pose" / "train", pkgs / "train_d16a744")
    monkeypatch.syspath_prepend(str(pkgs))
    importlib.invalidate_caches()
    old_trainer = importlib.import_module("train_d16a744.trainer")
    old_config = importlib.import_module("train_d16a744.config")
    _vary(monkeypatch, old_trainer)
    _vary(monkeypatch, trainer)

    new_cfg = _cfg(**cfgkw, run_root=str(tmp_path / "new"))
    assert new_cfg.train_images == "memory"
    old_d = new_cfg.to_dict()
    old_d.pop("train_images")
    old_d["run_root"] = str(tmp_path / "old")
    old = old_trainer.run_training(old_config.config_from_dict(old_d))
    new = run_training(new_cfg)
    assert (old / "metrics.json").read_bytes() == (new / "metrics.json").read_bytes()
    assert _hist(old) == _hist(new)
    assert _same_weights(_weights(old), _weights(new))
    co, cn = (yaml.safe_load((d / "config.yaml").read_text()) for d in (old, new))
    for c in (co, cn):
        c.pop("run_root")
    assert cn.pop("train_images") == "memory"
    assert co == cn


def test_train_code_files_031():
    if not _git_ok("cat-file", "-e", BASE):
        pytest.skip(f"{BASE} not available")
    allowed = {
        "src/strike_a_pose/train/config.py",
        "src/strike_a_pose/train/trainer.py",
        "src/strike_a_pose/train/disk_images.py",
    }
    changed = set(
        _git_out(
            "diff",
            "--name-only",
            BASE,
            "--",
            "src/strike_a_pose/train",
            "uv.lock",
            "pyproject.toml",
        )
    )
    assert changed <= allowed
    new = set(_git_out("ls-files", "src/strike_a_pose/train")) - set(
        _git_out("ls-tree", "-r", "--name-only", BASE, "src/strike_a_pose/train")
    )
    assert new <= {"src/strike_a_pose/train/disk_images.py"}
