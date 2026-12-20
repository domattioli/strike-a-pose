"""Files of slice 026: pose-limit configs and queue (spec 026 FR-005, FR-006)."""

import dataclasses
import json
import math
import re
import subprocess
from pathlib import Path

import pytest

from strike_a_pose.train.config import load_config

ROOT = Path(__file__).parents[1]
V3 = "configs/smpl_proc_v3/"
D0 = V3 + "ae_l128_direct_e10_seed0.yaml"
SHA = "d3cc3594061d300552d9050f250bbd1c3bdbe5fc113033160d42d0c4a27b88f7"
D_RUNS = {  # recorded arm D, seeds 0 / 1 / 2 (spec 026 rules)
    0: "docs/results/025-direct-regression/ae-l128-direct-e10-seed0-smpl_proc_v3-20261219T231459Z",
    1: "docs/results/025-direct-regression/ae-l128-direct-e10-seed1-smpl_proc_v3-20261220T001250Z",
    2: "docs/results/025-direct-regression/ae-l128-direct-e10-seed2-smpl_proc_v3-20261220T021236Z",
}
D_HEAD = {0: 79.0611, 1: 79.5512, 2: 78.2811}
ARMS = [  # (file, run_name, epochs, fraction, hidden)
    (
        "ae_l128_direct_ref026.yaml",
        "ae-l128-direct-ref026-smpl_proc_v3",
        10,
        1.0,
        (256, 256),
    ),
    (
        "ae_l128_direct_poses50.yaml",
        "ae-l128-direct-poses50-smpl_proc_v3",
        20,
        0.5,
        (256, 256),
    ),
    (
        "ae_l128_direct_head1024x3.yaml",
        "ae-l128-direct-head1024x3-smpl_proc_v3",
        10,
        1.0,
        (1024, 1024, 1024),
    ),
    (
        "ae_l128_direct_poses25.yaml",
        "ae-l128-direct-poses25-smpl_proc_v3",
        40,
        0.25,
        (256, 256),
    ),
]
NEW = {a[0] for a in ARMS}
NEW_KEYS = ["pose_head_hidden", "train_pose_fraction", "score_train_pose"]
QUEUE = "docs/campaign-scripts/limit026_queue.sh"


@pytest.fixture(autouse=True)
def _cwd(monkeypatch):
    monkeypatch.chdir(ROOT)  # config paths are repo-relative


@pytest.mark.parametrize(("file", "run", "epochs", "fraction", "hidden"), ARMS)
def test_arm_config(file, run, epochs, fraction, hidden):
    a = load_config(V3 + file)
    expected = dataclasses.replace(
        load_config(D0),
        run_name=run,
        epochs=epochs,
        train_pose_fraction=fraction,
        pose_head_hidden=hidden,
        score_train_pose=True,
    )
    assert a == expected
    assert a.seed == 0
    assert a.variational is False
    assert a.pose_weight == 10000.0
    assert a.select_weights == "final"
    assert a.early_stop is None
    assert a.lr_schedule == "cosine"


@pytest.mark.parametrize(("file", "run", "epochs", "fraction", "hidden"), ARMS)
def test_equal_steps(file, run, epochs, fraction, hidden):
    with open("splits/smpl_proc_v3.json") as fh:
        n = json.load(fh)["counts"]["train"]["poses"]
    assert math.ceil(round(fraction * n) * 8 / 64) * epochs == 8000


def _key_lines(path):
    lines = [ln for ln in Path(path).read_text().splitlines() if not ln.startswith("#")]
    return [(ln.split(":", 1)[0], ln) for ln in lines if ln.strip()]


@pytest.mark.parametrize(("file", "run", "epochs", "fraction", "hidden"), ARMS)
def test_configs_differ_only_in_named_lines(file, run, epochs, fraction, hidden):
    new, base = _key_lines(V3 + file), _key_lines(D0)
    assert [k for k, _ in new] == [k for k, _ in base] + NEW_KEYS
    base_lines = dict(base)
    free = {"run_name", "epochs"} | set(NEW_KEYS)
    for key, line in new:
        if key not in free:
            assert line == base_lines[key]
    if epochs == 10:
        assert dict(new)["epochs"] == base_lines["epochs"]


def test_base_unchanged():
    c = load_config(D0)
    assert c.seed == 0
    assert c.epochs == 10
    assert c.pose_weight == 10000.0
    assert c.select_weights == "final"
    assert c.run_name == "ae-l128-direct-e10-seed0-smpl_proc_v3"
    assert c.pose_head_hidden == (256, 256)
    assert c.train_pose_fraction == 1.0
    assert c.score_train_pose is False


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_reference_records(seed):
    d = D_RUNS[seed]
    with open(d + "/metrics.json") as fh:
        m = json.load(fh)
    assert m["splits"]["test"]["pose_head"]["mpjpe_mm"] == D_HEAD[seed]
    assert m["selection"]["weights"] == "final"
    assert m["selection"]["epoch"] == 10
    assert m["training"]["steps"] == 8000
    assert m["pose_head"]["hidden"] == [256, 256]
    assert m["pose_head"]["parameters"] == 117320
    with open(d + "/run_info.json") as fh:
        info = json.load(fh)
    assert info["git"]["dirty"] is False
    assert info["git"]["commit"] == "23a33b0f02cfd2addfd13c7a04246c016d04ae27"


def test_reference_mean():
    assert sum(D_HEAD.values()) / 3 == pytest.approx(78.9645, abs=1e-4)


def test_run_name_prefixes_disjoint():
    names = [a[1] for a in ARMS] + [f"ae-l128-direct-e10-seed{s}-smpl_proc_v3" for s in (0, 1, 2)]
    for a in names:
        for b in names:
            if a != b:
                assert not b.startswith(a + "-2026")


def test_limit026_queue():
    q = ROOT / QUEUE
    assert subprocess.run(["sh", "-n", str(q)]).returncode == 0
    text = q.read_text()
    assert text.count('log "QUEUE_DONE"') == 1
    assert "QUEUE_DONE" in [ln for ln in text.splitlines() if ln.strip()][-1]
    for needle in (
        "data/smpl_queue.lock",
        SHA,
        "data/headz022_anchor.ok",
        "REF_RUN=" + D_RUNS[0],
        "MemAvailable",
        "MEM_NEED_MB=8192",
        'memcheck "$2"',
        "MEMORY_STOP",
        "QUEUE_INCOMPLETE",
        "assets/smpl/SMPL_NEUTRAL.npz",
        "resume_tried",
        "checkpoint.pt",
        "runs/stale026",
        "STALE",
        "not counted as OOM",
        "-- uv.lock pyproject.toml",
        "[s]trike-a-pose-train",
        "10000.0",
        "score_train_pose",
    ):
        assert needle in text, needle
    for banned in (
        "strike-a-pose-eval",
        "--reference-checkpoint",
        "CTRL_RUN",
        "143",
        "MEM_LIMIT_MB",
    ):
        assert banned not in text, banned
    names = set(re.findall(r"\$c/([A-Za-z0-9_.]+\.yaml)", text))
    assert names == NEW
    for n in names:
        assert (ROOT / V3 / n).is_file()
    body = text[text.index("pass=0") :]
    pos = [body.index(a[0]) for a in ARMS]  # ref026 < poses50 < head1024x3 < poses25
    assert pos == sorted(pos)
    start = text.index("train() {")
    end = text.index("\n}\n", start)
    fn = text[start:end]
    assert fn.index("runs/stale026") < fn.index('memcheck "$2"') < fn.index("resume_tried")
