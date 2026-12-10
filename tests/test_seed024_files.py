"""Files of slice 024: seed-spread configs, seed-0 rerun, queue (spec 024 FR-001..FR-005)."""

import dataclasses
import json
import re
import subprocess
from pathlib import Path

import pytest

from strike_a_pose.eval.sample_config import load_config as load_sample
from strike_a_pose.train.config import load_config

ROOT = Path(__file__).parents[1]
V3 = "configs/smpl_proc_v3/"
CTRL = V3 + "ae_l128_vae_beta0.1_pose_l0.03_e10.yaml"
CTRL_S = V3 + "sample_l128_vae_beta0.1_pose_l0.03_e10.yaml"
ARMS = [  # (train file, sample file, seed, train run_name, sample run_name)
    (
        "ae_l128_vae_beta0.1_pose_l0.03_e10_seed1.yaml",
        "sample_l128_vae_beta0.1_pose_l0.03_e10_seed1.yaml",
        1,
        "ae-l128-vae-beta0.1-pose-l0.03-e10-seed1-smpl_proc_v3",
        "sample-l128-vae-beta0.1-pose-l0.03-e10-seed1-smpl_proc_v3",
    ),
    (
        "ae_l128_vae_beta0.1_pose_l0.03_e10_seed2.yaml",
        "sample_l128_vae_beta0.1_pose_l0.03_e10_seed2.yaml",
        2,
        "ae-l128-vae-beta0.1-pose-l0.03-e10-seed2-smpl_proc_v3",
        "sample-l128-vae-beta0.1-pose-l0.03-e10-seed2-smpl_proc_v3",
    ),
    (
        "ae_l128_vae_beta0.1_pose_l0.03_e10_c024.yaml",
        "sample_l128_vae_beta0.1_pose_l0.03_e10_c024.yaml",
        0,
        "ae-l128-vae-beta0.1-pose-l0.03-e10-c024-smpl_proc_v3",
        "sample-l128-vae-beta0.1-pose-l0.03-e10-c024-smpl_proc_v3",
    ),
]
SHA = "d3cc3594061d300552d9050f250bbd1c3bdbe5fc113033160d42d0c4a27b88f7"
CTRL_RUN = (
    "docs/results/022-head-on-z/ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T223100Z"
)


@pytest.fixture(autouse=True)
def _cwd(monkeypatch):
    monkeypatch.chdir(ROOT)  # config paths are repo-relative


@pytest.mark.parametrize(("train", "sample", "seed", "run", "srun"), ARMS)
def test_arm_train_config(train, sample, seed, run, srun):
    a = load_config(V3 + train)
    assert a == dataclasses.replace(load_config(CTRL), seed=seed, run_name=run)
    assert (a.beta, a.epochs, a.latent_dim, a.pose_weight) == (0.1, 10, 128, 0.03)
    assert a.variational is True and a.early_stop is None
    assert a.pose_input == "mu" and a.lr_schedule == "cosine"


def test_control_unchanged():
    c = load_config(CTRL)
    assert (c.seed, c.beta) == (0, 0.1)
    assert c.run_name == "ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3"


@pytest.mark.parametrize(("train", "sample", "seed", "run", "srun"), ARMS)
def test_arm_sample_config(train, sample, seed, run, srun):
    a = load_sample(V3 + sample)
    b = load_sample(CTRL_S)
    assert a.run_name == srun
    assert a.checkpoint == f"runs/{run}-YYYYmmddTHHMMSSZ/best.pt"
    assert a.reference_checkpoint is None
    assert (a.n_samples, a.seed, a.recon_split) == (1024, 0, "val")
    assert dataclasses.replace(a, run_name=b.run_name, checkpoint=b.checkpoint) == b


def test_control_record_commit():
    info = json.load(open(CTRL_RUN + "/run_info.json"))
    assert info["git"]["commit"] == "c5d962c56b4cd3b60755ebf6ef6936be88a74632"
    assert info["git"]["dirty"] is False


def test_seed024_queue():
    q = ROOT / "docs/campaign-scripts/seed024_queue.sh"
    assert subprocess.run(["sh", "-n", str(q)]).returncode == 0
    text = q.read_text()
    assert text.count("QUEUE_DONE") == 1
    assert "QUEUE_DONE" in [ln for ln in text.splitlines() if ln.strip()][-1]
    for needle in (
        "data/smpl_queue.lock",
        SHA,
        "data/headz022_anchor.ok",
        CTRL_RUN + "/run_info.json",
        "-- src/ uv.lock pyproject.toml",
        "SEED0_RERUN",
        "assets/smpl/SMPL_NEUTRAL.npz",
    ):
        assert needle in text
    for banned in (
        "--reference-checkpoint",
        "strike-a-pose-eval probe",
        "strike-a-pose-eval round-trip",
    ):
        assert banned not in text
    names = set(re.findall(r"\$c/([\w.]+\.yaml)", text))
    for n in names:
        assert (ROOT / V3 / n).is_file()
    assert names == {f for arm in ARMS for f in arm[:2]}
    order = [
        "train $c/ae_l128_vae_beta0.1_pose_l0.03_e10_seed1",
        "sample $c/sample_l128_vae_beta0.1_pose_l0.03_e10_seed1",
        "train $c/ae_l128_vae_beta0.1_pose_l0.03_e10_seed2",
        "sample $c/sample_l128_vae_beta0.1_pose_l0.03_e10_seed2",
        "train $c/ae_l128_vae_beta0.1_pose_l0.03_e10_c024",
        "sample $c/sample_l128_vae_beta0.1_pose_l0.03_e10_c024",
    ]
    pos = [text.index(o) for o in order]
    assert pos == sorted(pos)
    assert json.load(open("splits/smpl_proc_v3.json"))["manifest_content_sha256"] == SHA
