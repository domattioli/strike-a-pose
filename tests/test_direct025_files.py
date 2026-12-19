"""Files of slice 025: direct-regression and plain-AE configs, queue (spec 025 FR-001..FR-004)."""

import dataclasses
import json
import re
import subprocess
from pathlib import Path

import pytest

from strike_a_pose.train.config import load_config

ROOT = Path(__file__).parents[1]
V3 = "configs/smpl_proc_v3/"
CTRL = V3 + "ae_l128_vae_beta0.1_pose_l0.03_e10.yaml"
SHA = "d3cc3594061d300552d9050f250bbd1c3bdbe5fc113033160d42d0c4a27b88f7"
CTRL_RUNS = {  # recorded control, seeds 0 / 1 / 2 (spec 025 "Settled context")
    0: "docs/results/022-head-on-z/"
    "ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T223100Z",
    1: "docs/results/024-seed-spread/"
    "ae-l128-vae-beta0.1-pose-l0.03-e10-seed1-smpl_proc_v3-20261210T004320Z",
    2: "docs/results/024-seed-spread/"
    "ae-l128-vae-beta0.1-pose-l0.03-e10-seed2-smpl_proc_v3-20261210T014437Z",
}
CTRL_HEAD = {0: 79.4009, 1: 81.0527, 2: 81.4862}
D_ARMS = [
    (f"ae_l128_direct_e10_seed{s}.yaml", s, f"ae-l128-direct-e10-seed{s}-smpl_proc_v3")
    for s in (0, 1, 2)
]
P_FILE, P_RUN = "ae_l128_pose_l0.03_e10.yaml", "ae-l128-pose-l0.03-e10-smpl_proc_v3"
NEW = {f for f, _, _ in D_ARMS} | {P_FILE}
QUEUE = "docs/campaign-scripts/direct025_queue.sh"
ALLOWED_KEYS = {"run_name", "seed", "variational", "beta", "pose_weight", "select_weights"}


@pytest.fixture(autouse=True)
def _cwd(monkeypatch):
    monkeypatch.chdir(ROOT)  # config paths are repo-relative


@pytest.mark.parametrize(("file", "seed", "run"), D_ARMS)
def test_direct_config(file, seed, run):
    a = load_config(V3 + file)
    expected = dataclasses.replace(
        load_config(CTRL),
        seed=seed,
        run_name=run,
        variational=False,
        beta=0.0,
        pose_weight=10000.0,
        select_weights="final",
    )
    assert a == expected
    assert a.early_stop is None
    assert a.pose_input == "mu"
    assert (a.epochs, a.latent_dim, a.batch_size, a.lr) == (10, 128, 64, 0.001)
    assert a.lr_schedule == "cosine"
    assert a.weight_decay == 0.0


def test_plain_config():
    a = load_config(V3 + P_FILE)
    expected = dataclasses.replace(load_config(CTRL), run_name=P_RUN, variational=False, beta=0.0)
    assert a == expected
    assert a.pose_weight == 0.03
    assert a.seed == 0
    assert a.select_weights == "best_val"


def _key_lines(path):
    lines = [ln for ln in Path(path).read_text().splitlines() if not ln.startswith("#")]
    return [(ln.split(":", 1)[0], ln) for ln in lines if ln.strip()]


@pytest.mark.parametrize("file", sorted(NEW))
def test_configs_differ_only_in_named_lines(file):
    new, ctrl = _key_lines(V3 + file), _key_lines(CTRL)
    assert [k for k, _ in new] == [k for k, _ in ctrl]
    for (key, line), (_, cline) in zip(new, ctrl, strict=True):
        if key not in ALLOWED_KEYS:
            assert line == cline


def test_control_unchanged():
    c = load_config(CTRL)
    assert (c.seed, c.beta) == (0, 0.1)
    assert c.variational is True
    assert c.pose_weight == 0.03
    assert c.run_name == "ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3"


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_control_records(seed):
    d = CTRL_RUNS[seed]
    m = json.load(open(d + "/metrics.json"))
    assert m["splits"]["test"]["pose_head"]["mpjpe_mm"] == CTRL_HEAD[seed]
    assert m["selection"]["epoch"] == 10
    info = json.load(open(d + "/run_info.json"))
    assert info["git"]["dirty"] is False
    if seed == 0:
        assert info["git"]["commit"] == "c5d962c56b4cd3b60755ebf6ef6936be88a74632"


def test_control_mean():
    assert sum(CTRL_HEAD.values()) / 3 == pytest.approx(80.6466, abs=1e-4)


def test_run_name_prefixes_disjoint():
    names = [r for _, _, r in D_ARMS] + [
        P_RUN,
        "ae-l128-pose-l0.03-smpl_proc_v3",
        "ae-l128-pose-l0.03-seed1-smpl_proc_v3",
        "ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3",
    ]
    for a in names:
        for b in names:
            if a != b:
                assert not b.startswith(a + "-2026")


def test_direct025_queue():
    q = ROOT / QUEUE
    assert subprocess.run(["sh", "-n", str(q)]).returncode == 0
    text = q.read_text()
    assert text.count('log "QUEUE_DONE"') == 1
    assert "QUEUE_DONE" in [ln for ln in text.splitlines() if ln.strip()][-1]
    for needle in (
        "data/smpl_queue.lock",
        SHA,
        "data/headz022_anchor.ok",
        "CTRL_RUN=" + CTRL_RUNS[0],
        "$CTRL_RUN/run_info.json",
        "-- src/ uv.lock pyproject.toml",
        "MemAvailable",
        "MEMORY_STOP",
        "QUEUE_INCOMPLETE",
        "assets/smpl/SMPL_NEUTRAL.npz",
        "resume_tried",
        "10000.0",
    ):
        assert needle in text
    for banned in ("strike-a-pose-eval", "--reference-checkpoint", "SEED0_RERUN", "c024"):
        assert banned not in text
    names = set(re.findall(r"\$c/([A-Za-z0-9_.]+\.yaml)", text))
    assert names == NEW
    for n in names:
        assert (ROOT / V3 / n).is_file()
    body = text[text.index("pass=0") :]
    order = [
        "ae_l128_direct_e10_seed0.yaml",
        "ae_l128_direct_e10_seed1.yaml",
        "ae_l128_direct_e10_seed2.yaml",
        P_FILE,
    ]
    pos = [body.index(o) for o in order]
    assert pos == sorted(pos)
