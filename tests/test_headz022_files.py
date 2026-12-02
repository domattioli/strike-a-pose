"""Lead files of slice 022: configs and queue (spec 022 FR-005, FR-006, FR-008)."""

import dataclasses
import json
import re
import subprocess
from pathlib import Path

import pytest

from strike_a_pose.eval.probe_config import load_config as load_probe
from strike_a_pose.eval.roundtrip_config import load_config as load_roundtrip
from strike_a_pose.eval.sample_config import load_config as load_sample
from strike_a_pose.train.config import load_config

ROOT = Path(__file__).parents[1]
V3 = "configs/smpl_proc_v3/"


@pytest.fixture(autouse=True)
def _cwd(monkeypatch):
    monkeypatch.chdir(ROOT)  # config paths are repo-relative


def test_headz_train_config():
    a = load_config(V3 + "ae_l128_vae_beta0.1_pose_l0.03_headz.yaml")
    b = load_config(V3 + "ae_l128_vae_beta0.1_pose_l0.03.yaml")
    assert a == dataclasses.replace(
        b, run_name="ae-l128-vae-beta0.1-pose-l0.03-headz-smpl_proc_v3", pose_input="z"
    )
    assert (a.seed, a.latent_dim, a.beta, a.pose_weight) == (0, 128, 0.1, 0.03)


def test_headz_sample_config():
    a = load_sample(V3 + "sample_l128_vae_beta0.1_pose_l0.03_headz.yaml")
    b = load_sample(V3 + "sample_l128_vae_beta0.1_pose_l0.03.yaml")
    assert a.reference_checkpoint is None
    assert (a.n_samples, a.seed, a.recon_split) == (1024, 0, "val")
    assert a.run_name == "sample-l128-vae-beta0.1-pose-l0.03-headz-smpl_proc_v3"
    got = dataclasses.replace(
        a,
        run_name=b.run_name,
        checkpoint=b.checkpoint,
        reference_checkpoint=b.reference_checkpoint,
    )
    assert got == b


def test_headz_roundtrip_config():
    a = load_roundtrip(V3 + "roundtrip_l128_vae_beta0.1_pose_l0.03_headz.yaml")
    b = load_roundtrip(V3 + "roundtrip_l128_vae_beta0.1_pose_l0.03.yaml")
    assert a.run_name == "roundtrip-l128-vae-beta0.1-pose-l0.03-headz-smpl_proc_v3"
    assert a.control is True
    got = dataclasses.replace(
        a, run_name=b.run_name, sample_run=b.sample_run, probe_run=b.probe_run
    )
    assert got == b


def test_probe_config_loads():
    load_probe(V3 + "probe.yaml")


def test_headz_queue():
    q = ROOT / "docs/campaign-scripts/headz022_queue.sh"
    assert subprocess.run(["sh", "-n", str(q)]).returncode == 0
    text = q.read_text()
    assert text.count("QUEUE_DONE") == 1
    last = [ln for ln in text.splitlines() if ln.strip()][-1]
    assert "QUEUE_DONE" in last
    sha = "d3cc3594061d300552d9050f250bbd1c3bdbe5fc113033160d42d0c4a27b88f7"
    assert "data/smpl_queue.lock" in text
    assert sha in text
    assert "data/headz022_anchor.ok" in text
    assert "--reference-checkpoint" not in text
    for name in re.findall(r"\$c/([\w.]+\.yaml)", text):
        assert (ROOT / V3 / name).is_file(), name
    pin = json.load(open("splits/smpl_proc_v3.json"))["manifest_content_sha256"]
    assert pin == sha
